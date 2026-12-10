"""Milestone 7 Unit Tests: Thole Polarizable Embedding (`PE-QM/MM`) & Quantum Bridge Superexchange."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from lio_jax.core.basis import load_basis_sets
from lio_jax.core.constants import BOHR
from lio_jax.forces import build_energy_weighted_density, compute_all_forces
from lio_jax.core.config import LioConfig, SystemGeometry
from lio_jax.env.polarizable_mm import (
    build_polarizable_mm,
    compute_polarizable_mm_forces,
    eval_pe_clr_correction,
    eval_polarizable_mm_scf,
    eval_qm_electronic_field,
    _sum_dipole_moments_pe,
    _get_pe_gpu_scan_cache,
    _eval_efield_scan_gpu,
    _sum_dipole_moments_scan_gpu,
    _compute_density_moments_pe,
    _scatter_moments_to_ao_pe,
    solve_induced_dipoles,
)
from lio_jax.scf import run_scf
from lio_jax.properties.superexchange import compute_superexchange_coupling

REPO_ROOT = Path(__file__).resolve().parents[2]
BASIS_FILE = REPO_ROOT / "dat" / "basis" / "basis"


def _make_h2o_geom_and_basis(rmm: np.ndarray | None = None, pc_mm: np.ndarray | None = None):
    iz = np.array([8, 1, 1], dtype=np.int32)
    rqm = np.array(
        [
            [0.0000, 0.0000, 0.0000],
            [1.4304, 0.0000, 1.1072],
            [-1.4304, 0.0000, 1.1072],
        ],
        dtype=np.float64,
    )
    if rmm is None:
        rmm = np.zeros((0, 3), dtype=np.float64)
        pc_mm = np.zeros((0,), dtype=np.float64)
    geom = SystemGeometry(iz=iz, rqm=rqm, rmm=rmm, pc_mm=pc_mm, geom_center=np.mean(rqm, axis=0))
    ao_basis, aux_basis = load_basis_sets(iz, "DZVP", "DZVP Coulomb Fitting")
    return geom, ao_basis, aux_basis


def test_thole_pe_qmmm_scf_and_exact_fd_forces():
    """Verify PE-QM/MM variational Fock, dense-vs-GPU-CG parity, cLR-PE, and exact QM+MM FD forces."""
    rmm = np.array(
        [
            [5.8, 0.4, 0.2],
            [6.9, 1.8, -0.5],
            [-5.2, 2.6, 1.4],
        ],
        dtype=np.float64,
    )
    pc_mm = np.array([-0.50, 0.25, 0.25], dtype=np.float64)
    alphas = np.array([6.0, 3.2, 8.5], dtype=np.float64)
    res_ids = np.array(["WAT1", "WAT1", "HIS2"])

    geom, ao_basis, aux_basis = _make_h2o_geom_and_basis(rmm=rmm, pc_mm=pc_mm)
    cfg = LioConfig(
        natom=3,
        nsol=len(pc_mm),
        charge=0,
        open_shell=False,
        iexch=9,  # PBE
        basis_set="DZVP",
        fitting_set="DZVP Coulomb Fitting",
        told=1e-10,
        etold=1e-10,
        nmax=120,
        energy_all_iterations=True,
        verbose=0,
    )

    pe_dense = build_polarizable_mm(
        ao_basis, geom.iz, geom.rqm, rmm, pc_mm, alphas, residue_ids=res_ids, dense_limit=100
    )
    pe_cg = build_polarizable_mm(
        ao_basis, geom.iz, geom.rqm, rmm, pc_mm, alphas, residue_ids=res_ids, dense_limit=0
    )

    # 1. Run SCF with mutual PE-QM/MM
    res = run_scf(cfg, geom, ao_basis, aux_basis, polarizable_mm=pe_dense)
    assert res.converged
    assert res.e_pol_mm < -1e-4, f"Expected stabilizing negative E_pol, got {res.e_pol_mm}"
    assert res.mm_dipoles is not None and res.mm_dipoles.shape == (3, 3)

    # 2. Dense Cholesky vs Matrix-Free GPU CG parity
    e_elec = eval_qm_electronic_field(pe_dense, res.rho_a)
    e_tot = pe_dense.e_nuc + e_elec + pe_dense.e_mm_stat
    mu_dense = solve_induced_dipoles(pe_dense, e_tot)
    mu_cg = solve_induced_dipoles(pe_cg, e_tot)
    assert np.max(np.abs(mu_dense - mu_cg)) < 1e-9

    # 3. Variational Fock derivative parity: dE_pol/dP_uv == V_pol_uv
    e0, v_pol, mu0 = eval_polarizable_mm_scf(pe_dense, res.rho_a, need_fock=True)
    assert v_pol is not None
    eps_p = 1e-6
    for (i, j) in [(0, 0), (1, 4), (3, 7), (10, 12)]:
        dp = np.zeros_like(res.rho_a)
        dp[i, j] = dp[j, i] = 0.5 if i != j else 1.0
        ep, _, _ = eval_polarizable_mm_scf(pe_dense, res.rho_a + eps_p * dp, need_fock=False)
        em, _, _ = eval_polarizable_mm_scf(pe_dense, res.rho_a - eps_p * dp, need_fock=False)
        fd = (ep - em) / (2.0 * eps_p)
        ana = float(np.sum(dp * v_pol))
        assert abs(fd - ana) < 1e-9, f"Fock deriv mismatch at {(i, j)}: fd={fd}, ana={ana}"

    # 4. Fixed-density exact analytical PE forces vs central FD (BOTH QM atoms and MM atoms!)
    g_qm_ana, g_mm_ana = compute_polarizable_mm_forces(pe_dense, ao_basis, res.rho_a, mu_ind=mu0)
    delta = 1e-4
    # Check QM atom 0 (O) & atom 1 (H)
    for a_idx in [0, 1]:
        for axis in range(3):
            r_p = geom.rqm.copy()
            r_m = geom.rqm.copy()
            r_p[a_idx, axis] += delta
            r_m[a_idx, axis] -= delta
            pe_p = build_polarizable_mm(ao_basis, geom.iz, r_p, rmm, pc_mm, alphas, dense_limit=100)
            pe_m = build_polarizable_mm(ao_basis, geom.iz, r_m, rmm, pc_mm, alphas, dense_limit=100)
            ep, _, _ = eval_polarizable_mm_scf(pe_p, res.rho_a, need_fock=False)
            em, _, _ = eval_polarizable_mm_scf(pe_m, res.rho_a, need_fock=False)
            fd = (ep - em) / (2.0 * delta)
            assert abs(fd - g_qm_ana[a_idx, axis]) < 1e-8, (
                f"QM fixed-P PE grad mismatch at ({a_idx},{axis}): fd={fd}, ana={g_qm_ana[a_idx, axis]}"
            )

    # Check MM site 0 and site 1 (tests QM nuclear + QM electronic + Thole MM-MM dipole & charge forces!)
    for c_idx in [0, 1]:
        for axis in range(3):
            s_p = rmm.copy()
            s_m = rmm.copy()
            s_p[c_idx, axis] += delta
            s_m[c_idx, axis] -= delta
            pe_p = build_polarizable_mm(ao_basis, geom.iz, geom.rqm, s_p, pc_mm, alphas, dense_limit=100)
            pe_m = build_polarizable_mm(ao_basis, geom.iz, geom.rqm, s_m, pc_mm, alphas, dense_limit=100)
            ep, _, _ = eval_polarizable_mm_scf(pe_p, res.rho_a, need_fock=False)
            em, _, _ = eval_polarizable_mm_scf(pe_m, res.rho_a, need_fock=False)
            fd = (ep - em) / (2.0 * delta)
            assert abs(fd - g_mm_ana[c_idx, axis]) < 1e-8, (
                f"MM fixed-P PE grad mismatch at ({c_idx},{axis}): fd={fd}, ana={g_mm_ana[c_idx, axis]}"
            )

    # 5. Full self-consistent SCF total-energy force parity via compute_all_forces (QM & MM!)
    nco = res.nco
    w_mat = build_energy_weighted_density(
        res.eorbs_a, res.mo_a, nco=nco, open_shell=False
    )
    g_qm_tot, g_mm_tot = compute_all_forces(
        ao_basis,
        aux_basis,
        res.coulomb,
        res.xc_cache_final,
        geom.iz,
        geom.rqm,
        res.rho_a,
        res.rho_b,
        w_mat,
        rmm=rmm,
        pc_mm=pc_mm,
        polarizable_mm=pe_dense,
        mm_dipoles=res.mm_dipoles,
        dft_groups_final=res.dft_groups_final,
        exact_xc_grid_grad=True,
    )
    # Check MM atom 0 full SCF FD force (note: pure MM-MM static Coulomb is not in LIO SCF E_tot)
    d_scf = 2e-4
    s_p, s_m = rmm.copy(), rmm.copy()
    s_p[0, 0] += d_scf
    s_m[0, 0] -= d_scf
    g_p = SystemGeometry(iz=geom.iz, rqm=geom.rqm, rmm=s_p, pc_mm=pc_mm, geom_center=geom.geom_center)
    g_m = SystemGeometry(iz=geom.iz, rqm=geom.rqm, rmm=s_m, pc_mm=pc_mm, geom_center=geom.geom_center)
    pe_p = build_polarizable_mm(ao_basis, geom.iz, geom.rqm, s_p, pc_mm, alphas, dense_limit=100)
    pe_m = build_polarizable_mm(ao_basis, geom.iz, geom.rqm, s_m, pc_mm, alphas, dense_limit=100)
    r_p = run_scf(cfg, g_p, ao_basis, aux_basis, polarizable_mm=pe_p)
    r_m = run_scf(cfg, g_m, ao_basis, aux_basis, polarizable_mm=pe_m)
    fd_mm_x = (r_p.total_energy - r_m.total_energy) / (2.0 * d_scf)
    assert abs(fd_mm_x - g_mm_tot[0, 0]) < 1e-5, f"Full SCF MM force mismatch: fd={fd_mm_x}, ana={g_mm_tot[0, 0]}"

    # Check QM atom 1 x-force full SCF FD parity
    rq_p, rq_m = geom.rqm.copy(), geom.rqm.copy()
    rq_p[1, 0] += d_scf
    rq_m[1, 0] -= d_scf
    gp_q = SystemGeometry(iz=geom.iz, rqm=rq_p, rmm=rmm, pc_mm=pc_mm, geom_center=np.mean(rq_p, axis=0))
    gm_q = SystemGeometry(iz=geom.iz, rqm=rq_m, rmm=rmm, pc_mm=pc_mm, geom_center=np.mean(rq_m, axis=0))
    pep_q = build_polarizable_mm(ao_basis, geom.iz, rq_p, rmm, pc_mm, alphas, dense_limit=100)
    pem_q = build_polarizable_mm(ao_basis, geom.iz, rq_m, rmm, pc_mm, alphas, dense_limit=100)
    rp_q = run_scf(cfg, gp_q, ao_basis, aux_basis, polarizable_mm=pep_q)
    rm_q = run_scf(cfg, gm_q, ao_basis, aux_basis, polarizable_mm=pem_q)
    fd_qm_x = (rp_q.total_energy - rm_q.total_energy) / (2.0 * d_scf)
    assert abs(fd_qm_x - g_qm_tot[1, 0]) < 5e-5, f"Full SCF QM force mismatch: fd={fd_qm_x}, ana={g_qm_tot[1, 0]}"

    # 6. State-specific cLR-PE stabilization & per-residue decomposition
    c_homo = res.mo_a[:, nco - 1]
    c_lumo = res.mo_a[:, nco]
    delta_p = np.outer(c_lumo, c_lumo) - np.outer(c_homo, c_homo)
    clr = eval_pe_clr_correction(pe_dense, delta_p)
    assert clr["de_pe_clr_ha"] < -1e-6
    assert abs(sum(clr["residue_energies_ha"].values()) - clr["de_pe_clr_ha"]) < 1e-14
    assert set(clr["residue_energies_ha"].keys()) == {"WAT1", "HIS2"}


def test_pe_gpu_scan_parity_with_cpu_reference():
    """Verify fused GPU `jax.lax.scan` electric-field & dipole-moment kernels match CPU to 1e-12."""
    import jax.numpy as jnp

    rng = np.random.default_rng(7)
    n_mm = 140
    # Place MM sites on a shell at radius 6-10 Bohr around H2O
    dirs = rng.normal(size=(n_mm, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    rmm = dirs * rng.uniform(6.0, 10.0, size=(n_mm, 1))
    alphas = np.full((n_mm,), 6.0, dtype=np.float64)

    geom, ao_basis, aux_basis = _make_h2o_geom_and_basis(rmm=rmm, pc_mm=np.zeros(n_mm))
    cfg = LioConfig(natom=3, nsol=0, charge=0, open_shell=False, iexch=9, basis_set="DZVP", fitting_set="DZVP Coulomb Fitting", verbose=0)
    res_gas = run_scf(
        cfg,
        SystemGeometry(geom.iz, geom.rqm, np.zeros((0, 3)), np.zeros((0,)), geom_center=geom.geom_center),
        ao_basis,
        aux_basis,
    )

    pe = build_polarizable_mm(ao_basis, geom.iz, geom.rqm, rmm, np.zeros(n_mm), alphas)
    q_mult = _compute_density_moments_pe(pe, res_gas.rho_a)
    cache = _get_pe_gpu_scan_cache(pe)

    # Evaluate via GPU scan directly
    e_gpu = np.zeros((n_mm, 3), dtype=np.float64)
    for bk in cache["buckets"]:
        q_pad = np.zeros((bk["n_b_tiles"] * bk["b_blk"], bk["r_dim"]), dtype=np.float64)
        q_pad[: bk["n_sub"]] = q_mult[bk["idx_sub"], : bk["r_dim"]]
        et = _eval_efield_scan_gpu(
            bk["l_ab_max"], bk["pos_blk_j"], bk["exp_blk_j"],
            jnp.asarray(q_pad.reshape((bk["n_b_tiles"], bk["b_blk"], bk["r_dim"]))),
            cache["s_blk_j"],
        )
        e_gpu += np.asarray(et, dtype=np.float64).reshape((-1, 3))[:n_mm]

    # Reference via exact NumPy Hermite (subset first 20 sites to keep test fast)
    pe_sub = build_polarizable_mm(ao_basis, geom.iz, geom.rqm, rmm[:20], np.zeros(20), alphas[:20])
    e_cpu = eval_qm_electronic_field(pe_sub, res_gas.rho_a)
    assert np.max(np.abs(e_gpu[:20] - e_cpu)) < 1e-12

    # Dipole moments GPU scan vs CPU reference
    mu_test = rng.normal(scale=0.1, size=(n_mm, 3))
    mu_test[20:] = 0.0
    mu_pad = np.zeros((cache["n_c_tiles"] * cache["c_blk"], 3), dtype=np.float64)
    mu_pad[:n_mm] = mu_test
    mu_blk = jnp.asarray(mu_pad.reshape((cache["n_c_tiles"], cache["c_blk"], 3)))
    m_gpu = np.zeros((len(pe.p_exp), 35), dtype=np.float64)
    for bk in cache["buckets"]:
        mt = _sum_dipole_moments_scan_gpu(bk["l_ab_max"], bk["pos_blk_j"], bk["exp_blk_j"], cache["s_blk_j"], mu_blk)
        m_gpu[bk["idx_sub"], : bk["r_dim"]] = np.asarray(mt, dtype=np.float64).reshape((-1, bk["r_dim"]))[: bk["n_sub"]]

    m_cpu = _sum_dipole_moments_pe(pe_sub, mu_test[:20])
    for bk in cache["buckets"]:
        assert np.max(np.abs(m_gpu[bk["idx_sub"], : bk["r_dim"]] - m_cpu[bk["idx_sub"], : bk["r_dim"]])) < 1e-12
    v_gpu = _scatter_moments_to_ao_pe(pe, m_gpu)
    v_cpu = _scatter_moments_to_ao_pe(pe_sub, m_cpu)
    assert np.max(np.abs(v_gpu - v_cpu)) < 1e-12


def test_superexchange_bridge_enhancement_and_knockout():
    """Verify exact Löwdin superexchange analytical formula & ab initio D-Bridge-A enhancement."""
    # 1. Analytic 3-site orthogonal Hückel / Larsson check: H_eff = H_DA + V_DB * V_BA / (E - E_B)
    class _DummyBasis:
        func_atom = np.array([0, 1, 2], dtype=np.int32)

    e_d, e_b, e_a = -0.30, -0.10, -0.30
    v_db, v_ba, h_da = 0.020, 0.015, 0.0001
    f_toy = np.array(
        [
            [e_d, v_db, h_da],
            [v_db, e_b, v_ba],
            [h_da, v_ba, e_a],
        ],
        dtype=np.float64,
    )
    s_toy = np.eye(3, dtype=np.float64)
    res_toy = compute_superexchange_coupling(
        f_toy, s_toy, _DummyBasis(), [0], [2], [1], bridge_groups={"BR1": [1]}, e_tun_ha=-0.30  # type: ignore[arg-type]
    )
    expected_br = v_db * v_ba / (e_d - e_b)
    assert abs(res_toy.h_direct_ha - h_da) < 1e-14
    assert abs(res_toy.h_bridge_ha - expected_br) < 1e-14
    assert abs(res_toy.h_eff_ha - (h_da + expected_br)) < 1e-14
    assert abs(res_toy.residue_knockout["BR1"]["h_eff_without_mev"] - res_toy.h_direct_mev) < 1e-12

    # 2. Ab initio DFT: H2(Donor) -- H2O(Bridge) -- H2(Acceptor) at 5.6 A D-A separation
    iz = np.array([1, 1, 8, 1, 1, 1, 1], dtype=np.int32)
    rqm_ang = np.array(
        [
            [-2.80, 0.00, 0.00],  # D: H2
            [-3.54, 0.00, 0.00],
            [0.00, 0.00, 0.00],   # B: H2O bridge
            [0.75, 0.58, 0.00],
            [-0.75, 0.58, 0.00],
            [2.80, 0.00, 0.00],   # A: H2
            [3.54, 0.00, 0.00],
        ],
        dtype=np.float64,
    )
    rqm_bohr = rqm_ang / BOHR
    geom = SystemGeometry(iz=iz, rqm=rqm_bohr, rmm=np.zeros((0, 3)), pc_mm=np.zeros((0,)), geom_center=np.mean(rqm_bohr, axis=0))
    ao_basis, aux_basis = load_basis_sets(iz, "DZVP", "DZVP Coulomb Fitting")
    cfg = LioConfig(natom=7, nsol=0, charge=0, open_shell=False, iexch=9, basis_set="DZVP", fitting_set="DZVP Coulomb Fitting", told=1e-9, verbose=0)
    res = run_scf(cfg, geom, ao_basis, aux_basis)
    assert res.converged

    # Reconstruct exact converged AO Fock matrix F = S C diag(e) C^T S
    sc = res.s_mat @ res.mo_a
    f_ao = (sc * res.eorbs_a[None, :]) @ sc.T

    sx = compute_superexchange_coupling(
        f_ao,
        res.s_mat,
        ao_basis,
        donor_atoms=[0, 1],
        acceptor_atoms=[5, 6],
        bridge_atoms=[2, 3, 4],
        bridge_groups={"H2O_bridge": [2, 3, 4]},
        donor_n_occ=1,
        acceptor_n_occ=1,
    )
    assert abs(sx.h_eff_mev) > 2.0 * abs(sx.h_direct_mev), (
        f"Expected bridge superexchange enhancement: |H_eff|={abs(sx.h_eff_mev):.4f}, |H_dir|={abs(sx.h_direct_mev):.4f}"
    )
    assert sx.enhancement_factor > 2.0
    assert abs(sx.residue_knockout["H2O_bridge"]["h_eff_without_mev"] - sx.h_direct_mev) < 1e-11
    assert sx.residue_knockout["H2O_bridge"]["rate_boost_factor"] > 4.0
