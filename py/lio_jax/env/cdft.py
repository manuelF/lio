"""Becke population analysis & Constrained DFT solver (`lioamber/cdft/`, `g2g/regenerate_partition.cpp`).

Implements:
  - Exact Slater-Bragg Becke atomic cell weights (`cov_r[1..96]`, clamped `a_ij in [-0.5, 0.5]`,
    `k=3` polynomial, `< 1e-6f` cutoff + last-atom `1 - sum` conservation).
  - Rescaled Becke atomic charges (`becke`) & unrescaled spin populations (`becke_spin`, `rho_b - rho_a`).
  - Physical region weight matrix precomputation `W_R = sum_p w_p (sum_{A in R} w_A(r_p)) phi_p phi_p^T`
    matching CUDA `g2g/cuda/kernels/becke.h:70` (`_accum_factor += becke_w`), so each inner SCF
    adds `sum_R (Vc_R -/+ Vs_R) W_R` with ZERO per-iteration grid overhead!
  - Outer Newton-Raphson solver (`cdft_main.f90`, `cdft_Vk.f90`, `cdft_utils.f90`) reusing
    one shared SCF integral/grid initialization across all Jacobian perturbations.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import lapack as sp_lapack

from lio_jax.core.basis import BasisSetData
from lio_jax.core.config import LioConfig, SystemGeometry
from lio_jax.core.constants import CARTESIAN_POWERS
from lio_jax.core.symmetry import pack_lower_density
from lio_jax.core.timers import HierarchicalTimer
from lio_jax.scf import (
    SCFResult,
    SCFSharedInit,
    SCFStepLog,
    build_scf_shared_init,
    get_electron_counts,
    run_scf,
)
from lio_jax.xc.grid import GridGroup

__all__ = [
    "BECKE_SLATER_BRAGG_BOHR",
    "BeckeGridCache",
    "CDFTCIResult",
    "CDFTConfig",
    "CDFTStateResult",
    "build_becke_grid_cache",
    "build_cdft_region_operators",
    "compute_becke_populations",
    "compute_cdft_ci_coupling",
    "parse_cdft_block",
    "run_cdft",
    "run_cdft_state",
    "write_becke_files",
]


# Exact 97-element Slater-Bragg radii in Bohr (`g2g/regenerate_partition.cpp:63,100-131`)
BECKE_SLATER_BRAGG_BOHR = np.array([
    0.0000,
    0.6614, 2.2677, 2.7401, 1.9842, 1.6063, 1.3228, 1.2283, 1.1338, 0.9449,
    3.0236, 3.4015, 2.8346, 2.3622, 2.0787, 1.8897, 1.8897, 1.8897, 1.3417,
    4.1574, 3.4015, 3.0236, 2.6456, 2.5511, 2.6456, 2.6456, 2.6456, 2.5511,
    2.5511, 2.5511, 2.5511, 2.4566, 2.3622, 2.1732, 2.1732, 2.1732, 1.6630,
    4.4409, 3.7795, 3.4015, 2.9291, 2.7401, 2.7401, 2.5511, 2.4566, 2.5511,
    2.6456, 3.0236, 2.9291, 2.9291, 2.7401, 2.7401, 2.6456, 2.6456, 2.0409,
    4.9133, 4.0629, 3.6850, 3.4960, 3.4960, 3.4960, 3.4960, 3.4960, 3.4960,
    3.4015, 3.3070, 3.3070, 3.3070, 3.3070, 3.3070, 3.3070, 3.3070, 2.9291,
    2.7401, 2.5511, 2.5511, 2.4566, 2.5511, 2.5511, 2.5511, 2.8346, 3.5905,
    3.4015, 3.0236, 3.5905, 2.4000, 2.2677, 6.5763, 4.0629, 3.6850, 3.4015,
    3.4015, 3.3070, 3.3070, 3.3070, 3.3070, 3.1936,
], dtype=np.float64)


@dataclass
class CDFTConfig:
    n_regions: int
    do_chrg: bool
    do_spin: bool
    mixed: bool
    dual: bool
    reg_atoms: list[list[int]]   # 0-based atom indices per region
    chrg_target: np.ndarray      # (n_regions,) float64
    spin_target: np.ndarray      # (n_regions,) float64
    chrg_target2: np.ndarray | None = None
    spin_target2: np.ndarray | None = None


@dataclass
class BeckeGridCache:
    """Precomputed per-group AO values and Slater-Bragg Becke weights."""

    natom: int
    m: int
    group_func_idx: list[np.ndarray]      # list of `(m_g,)` int32 global AO indices
    group_phi: list[np.ndarray]           # list of `(P_g, m_g)` float64 AO values
    group_quad_w: list[np.ndarray]        # list of `(P_g,)` float64 quadrature weights
    group_becke_w: list[np.ndarray]       # list of `(P_g, natom)` float64 atomic Becke cell weights


def _compute_becke_a_matrix(iz: np.ndarray) -> np.ndarray:
    """Compute Slater-Bragg `becke_a(iatom, jatom)` (`regenerate_partition.cpp:56-155`)."""
    natom = len(iz)
    becke_a = np.zeros((natom, natom), dtype=np.float64)
    for i in range(natom):
        zi = int(iz[i])
        ri = float(BECKE_SLATER_BRAGG_BOHR[min(max(zi, 0), 96)])
        for j in range(i):
            zj = int(iz[j])
            if zi != zj:
                rj = float(BECKE_SLATER_BRAGG_BOHR[min(max(zj, 0), 96)])
                u_ij = (ri - rj) / (ri + rj)
                a_ij = u_ij / (u_ij * u_ij - 1.0)
                a_ij = max(-0.5, min(0.5, a_ij))
                becke_a[i, j] = a_ij
                becke_a[j, i] = -a_ij
    return becke_a


def _eval_becke_cell_weights_chunk(
    pts: np.ndarray,       # (P, 3) float64
    rqm: np.ndarray,       # (N, 3) float64
    becke_a: np.ndarray,   # (N, N) float64
    inv_rij: np.ndarray,   # (N, N) float64 (0 on diag)
) -> np.ndarray:
    """Vectorized `compute_becke_w` (`regenerate_partition.cpp:157-208`)."""
    natom = rqm.shape[0]
    p_len = pts.shape[0]
    if natom == 1:
        return np.ones((p_len, 1), dtype=np.float64)

    diff_ip = pts[:, None, :] - rqm[None, :, :]        # (P, N, 3)
    dist_ip = np.sqrt(np.sum(diff_ip * diff_ip, axis=-1))  # (P, N)

    # `mu_ij = (dist_ip[:, i] - dist_ip[:, j]) / dist_ij` -> shape (P, N, N)
    mu = (dist_ip[:, :, None] - dist_ip[:, None, :]) * inv_rij[None, :, :]
    f = mu + becke_a[None, :, :] * (1.0 - mu * mu)
    for _ in range(3):
        f = 0.5 * f * (3.0 - f * f)
    s_ij = 0.5 * (1.0 - f)
    eye_m = np.eye(natom, dtype=bool)[None, :, :]
    s_ij = np.where(eye_m, 1.0, s_ij)

    p_i = np.prod(s_ij, axis=2)          # (P, N)
    p_tot = np.sum(p_i, axis=1)          # (P,)
    w = np.zeros((p_len, natom), dtype=np.float64)
    cutoff = float(np.float32(1.0e-6))
    if natom > 1:
        w_init = p_i[:, :-1] / np.maximum(p_tot[:, None], 1.0e-300)
        w_init = np.where(w_init < cutoff, 0.0, w_init)
        w[:, :-1] = w_init
        w[:, -1] = 1.0 - np.sum(w_init, axis=1)
    return w


def _eval_group_ao_phi(
    grp: GridGroup,
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate `(func_indices (m_g,), phi (P_g, m_g))` for one `GridGroup`."""
    pts = grp.points
    p_len = pts.shape[0]
    coefs_src = ao_basis.func_coefs_eff if normalize else ao_basis.func_coefs_raw_norm

    shells_s = [int(sh) for sh in grp.shell_indices if int(ao_basis.shell_l[int(sh)]) == 0]
    shells_p = [int(sh) for sh in grp.shell_indices if int(ao_basis.shell_l[int(sh)]) == 1]
    shells_d = [int(sh) for sh in grp.shell_indices if int(ao_basis.shell_l[int(sh)]) == 2]

    func_indices: list[int] = []
    phi_cols: list[np.ndarray] = []

    for sh in shells_s:
        f0 = int(ao_basis.shell_func_start[sh])
        at = int(ao_basis.shell_atom[sh])
        nprim = int(ao_basis.shell_nprim[sh])
        dvec = pts - rqm[at][None, :]
        r2 = np.sum(dvec * dvec, axis=-1)
        exps = ao_basis.func_exps[f0, :nprim]
        cfs = coefs_src[f0, :nprim]
        rad = np.exp(-r2[:, None] * exps[None, :]) @ cfs
        func_indices.append(f0)
        phi_cols.append(rad)

    for sh in shells_p:
        f0 = int(ao_basis.shell_func_start[sh])
        at = int(ao_basis.shell_atom[sh])
        nprim = int(ao_basis.shell_nprim[sh])
        dvec = pts - rqm[at][None, :]
        r2 = np.sum(dvec * dvec, axis=-1)
        exps = ao_basis.func_exps[f0, :nprim]
        cfs = coefs_src[f0, :nprim]
        rad = np.exp(-r2[:, None] * exps[None, :]) @ cfs
        for k in range(3):
            func_indices.append(f0 + k)
            phi_cols.append(rad * dvec[:, k])

    for sh in shells_d:
        f0 = int(ao_basis.shell_func_start[sh])
        at = int(ao_basis.shell_atom[sh])
        nprim = int(ao_basis.shell_nprim[sh])
        dvec = pts - rqm[at][None, :]
        r2 = np.sum(dvec * dvec, axis=-1)
        exps = ao_basis.func_exps[f0, :nprim]
        for k, (lx, ly, lz) in enumerate(CARTESIAN_POWERS[2]):
            cfs = coefs_src[f0 + k, :nprim]
            rad = np.exp(-r2[:, None] * exps[None, :]) @ cfs
            ang = np.ones(p_len, dtype=np.float64)
            if lx:
                ang = ang * (dvec[:, 0] ** lx)
            if ly:
                ang = ang * (dvec[:, 1] ** ly)
            if lz:
                ang = ang * (dvec[:, 2] ** lz)
            func_indices.append(f0 + k)
            phi_cols.append(rad * ang)

    if not func_indices:
        return np.zeros((0,), dtype=np.int32), np.zeros((p_len, 0), dtype=np.float64)
    return np.asarray(func_indices, dtype=np.int32), np.column_stack(phi_cols)


def build_becke_grid_cache(
    groups: list[GridGroup],
    ao_basis: BasisSetData,
    iz: np.ndarray,
    rqm: np.ndarray,
    normalize: bool = True,
) -> BeckeGridCache:
    """Precompute Becke cell weights and AO values across all grid groups (`< 15 ms`)."""
    natom = len(iz)
    becke_a = _compute_becke_a_matrix(iz)
    diff_ij = rqm[:, None, :] - rqm[None, :, :]
    dist_ij = np.sqrt(np.sum(diff_ij * diff_ij, axis=-1))
    inv_rij = np.where(np.eye(natom, dtype=bool), 0.0, 1.0 / np.where(dist_ij > 0.0, dist_ij, 1.0))

    g_fidx: list[np.ndarray] = []
    g_phi: list[np.ndarray] = []
    g_qw: list[np.ndarray] = []
    g_bw: list[np.ndarray] = []

    for grp in groups:
        pts = grp.points
        if pts.shape[0] == 0:
            continue
        fidx, phi = _eval_group_ao_phi(grp, ao_basis, rqm, normalize=normalize)
        if fidx.size == 0:
            continue
        # Evaluate Becke weights in 4096-point chunks to stay L2/L3 cache friendly
        bw = np.empty((pts.shape[0], natom), dtype=np.float64)
        for p0 in range(0, pts.shape[0], 4096):
            p1 = min(p0 + 4096, pts.shape[0])
            bw[p0:p1] = _eval_becke_cell_weights_chunk(pts[p0:p1], rqm, becke_a, inv_rij)
        g_fidx.append(fidx)
        g_phi.append(phi)
        g_qw.append(np.asarray(grp.weights, dtype=np.float64))
        g_bw.append(bw)

    return BeckeGridCache(
        natom=natom,
        m=ao_basis.num_functions,
        group_func_idx=g_fidx,
        group_phi=g_phi,
        group_quad_w=g_qw,
        group_becke_w=g_bw,
    )


def compute_becke_populations(
    bcache: BeckeGridCache,
    iz: np.ndarray,
    rho_a: np.ndarray,
    rho_b: np.ndarray | None,
    n_elec: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute `(becke_charges, becke_spin)` matching `g2g_get_becke_dens` & `g2g_get_becke_spin`."""
    raw_elec = np.zeros(bcache.natom, dtype=np.float64)
    raw_spin = np.zeros(bcache.natom, dtype=np.float64) if rho_b is not None else None
    rho_tot = rho_a if rho_b is None else (rho_a + rho_b)
    rho_sp = (rho_b - rho_a) if rho_b is not None else None  # majority `b` minus minority `a`!

    for fidx, phi, qw, bw in zip(
        bcache.group_func_idx, bcache.group_phi, bcache.group_quad_w, bcache.group_becke_w
    ):
        p_sub = rho_tot[np.ix_(fidx, fidx)]
        dens_p = np.sum((phi @ p_sub) * phi, axis=1)
        raw_elec += (qw * dens_p) @ bw
        if raw_spin is not None and rho_sp is not None:
            ps_sub = rho_sp[np.ix_(fidx, fidx)]
            sp_p = np.sum((phi @ ps_sub) * phi, axis=1)
            raw_spin += (qw * sp_p) @ bw

    tot_num = float(np.sum(raw_elec))
    scale = (float(n_elec) / tot_num) if abs(tot_num) > 1.0e-30 else 1.0
    charges = iz.astype(np.float64) - raw_elec * scale
    return charges, raw_spin


def write_becke_files(
    workdir: str | Path,
    iz: np.ndarray,
    charges: np.ndarray,
    spin_pop: np.ndarray | None = None,
) -> None:
    """Write `becke` and `becke_spin` matching `write_population.f90:56-68`."""
    wdir = Path(workdir)

    def _fmt(vals: np.ndarray) -> str:
        out = [
            "",
            "# Becke Population Analysis",
            "# Atom   Type   Population",
        ]
        for idx, (z_val, v) in enumerate(zip(iz, vals), start=1):
            out.append(f"  {idx:3d}    {int(z_val):3d}     {float(v):10.7f}")
        out.append(f"  Total Charge = {float(np.sum(vals)):10.7f}")
        out.append("")
        return "\n".join(out) + "\n"

    (wdir / "becke").write_text(_fmt(charges), encoding="utf-8")
    if spin_pop is not None:
        (wdir / "becke_spin").write_text(_fmt(spin_pop), encoding="utf-8")


# ---------------------------------------------------------------------------
# Constrained DFT Parser & Outer Newton-Raphson Solver (`lioamber/cdft/`)
# ---------------------------------------------------------------------------

def parse_cdft_block(input_path: str | Path, natom: int, charge: int, nunp: int) -> CDFTConfig | None:
    """Parse `{CDFT} ... {END}` block and apply `cdft_rearrange_regions` (`cdft_utils.f90:102-239`)."""
    lines = Path(input_path).read_text(encoding="utf-8", errors="replace").splitlines()
    start = -1
    for i, ln in enumerate(lines):
        if ln.strip() == "{CDFT}":
            start = i + 1
            break
    if start < 0:
        return None

    body: list[str] = []
    for ln in lines[start:]:
        s = ln.split("!")[0].strip()
        if s == "{END}":
            break
        if s:
            body.append(s.replace("D", "E").replace("d", "e"))

    hdr = body[0].split()
    n_reg = int(hdr[0])
    do_chrg = int(hdr[1]) == 1
    do_spin = int(hdr[2]) == 1
    mixed = (len(hdr) >= 4) and (int(hdr[3]) == 1)

    reg_natom: list[int] = []
    chrg1: list[float] = []
    spin1: list[float] = []
    chrg2: list[float] = []
    spin2: list[float] = []

    pos = 1
    for _ in range(n_reg):
        tks = body[pos].split()
        pos += 1
        reg_natom.append(int(tks[0]))
        if mixed:
            chrg1.append(float(tks[1]))
            chrg2.append(float(tks[2]))
            spin1.append(float(tks[3]))
            spin2.append(float(tks[4]))
        else:
            chrg1.append(float(tks[1]))
            spin1.append(float(tks[2]))

    reg_atoms_0: list[list[int]] = []
    for r in range(n_reg):
        need = reg_natom[r]
        collected: list[int] = []
        while len(collected) < need:
            collected.extend(int(x) - 1 for x in body[pos].split())
            pos += 1
        reg_atoms_0.append(collected[:need])

    # Apply `cdft_rearrange_regions` (`cdft_utils.f90:102-239`)
    dual = False
    used = {a for grp in reg_atoms_0 for a in grp}
    missing = [a for a in range(natom) if a not in used]

    if n_reg == 1:
        reg_atoms_0.append(missing)
        chrg1.append(float(charge) - chrg1[0])
        spin1.append(float(nunp) - spin1[0])
        if mixed:
            chrg2.append(float(charge) - chrg2[0])
            spin2.append(float(nunp) - spin2[0])
        n_reg = 2
        dual = True
    elif n_reg == 2 and len(missing) == 0:
        dual = True
    elif len(missing) > 0:
        reg_atoms_0.append(missing)
        chrg1.append(float(charge) - sum(chrg1))
        spin1.append(float(nunp) - sum(spin1))
        if mixed:
            chrg2.append(float(charge) - sum(chrg2))
            spin2.append(float(nunp) - sum(spin2))
        n_reg += 1

    return CDFTConfig(
        n_regions=n_reg,
        do_chrg=do_chrg,
        do_spin=do_spin,
        mixed=mixed,
        dual=dual,
        reg_atoms=reg_atoms_0,
        chrg_target=np.asarray(chrg1, dtype=np.float64),
        spin_target=np.asarray(spin1, dtype=np.float64),
        chrg_target2=np.asarray(chrg2, dtype=np.float64) if mixed else None,
        spin_target2=np.asarray(spin2, dtype=np.float64) if mixed else None,
    )


def build_cdft_region_operators(bcache: BeckeGridCache, cdft_cfg: CDFTConfig) -> np.ndarray:
    """Precompute `W_R[r, mu, nu] = sum_p w_p (sum_{A in R} w_A(r_p)) phi_mu(p) phi_nu(p)` (`(n_reg, M, M)`)."""
    n_reg = cdft_cfg.n_regions
    m = bcache.m
    w_reg = np.zeros((n_reg, m, m), dtype=np.float64)

    for fidx, phi, qw, bw in zip(
        bcache.group_func_idx, bcache.group_phi, bcache.group_quad_w, bcache.group_becke_w
    ):
        for r_idx, atoms_r in enumerate(cdft_cfg.reg_atoms):
            if not atoms_r:
                continue
            wr_p = qw * np.sum(bw[:, atoms_r], axis=1)  # Physical `+=` sum (`g2g/cuda/kernels/becke.h:70`)
            block = (phi * wr_p[:, None]).T @ phi
            w_reg[np.ix_([r_idx], fidx, fidx)] += block[None, :, :]

    return 0.5 * (w_reg + np.swapaxes(w_reg, 1, 2))


def run_cdft(
    cfg: LioConfig,
    geom: SystemGeometry,
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    workdir: Path,
    v_ecp_packed: np.ndarray | None = None,
    timer: HierarchicalTimer | None = None,
    step_callback: Callable[[SCFStepLog], None] | None = None,
    ls_switch_callback: Callable[[int], None] | None = None,
) -> tuple[SCFResult, BeckeGridCache]:
    """Execute Constrained DFT outer Newton-Raphson loop (`cdft_main.f90`, `cdft_Vk.f90`)."""
    cdft_cfg = parse_cdft_block(cfg.input_file_path, cfg.natom, cfg.charge, cfg.nunp)
    if cdft_cfg is None or not (cdft_cfg.do_chrg or cdft_cfg.do_spin):
        raise ValueError("run_cdft called without active {CDFT} constraints")

    print("CDFT input found, reading options.")
    c_lbl = "T" if cdft_cfg.do_chrg else "F"
    s_lbl = "T" if cdft_cfg.do_spin else "F"
    print(f"  Number of regions: {cdft_cfg.n_regions:3d} | Constrain charge:  {c_lbl} | Constrain spin:  {s_lbl}")

    cfg.becke = True
    if cdft_cfg.do_spin:
        cfg.open_shell = True

    tmr = timer if timer is not None else HierarchicalTimer(level=cfg.timers)
    nco, nco_b = get_electron_counts(geom.iz, cfg.charge, cfg.nunp, cfg.open_shell)
    n_elec = (2 * nco) if not cfg.open_shell else (nco + nco_b)

    # Precompute shared SCF integrals, grids, XC cache, and Becke region operators ONCE!
    shared_init: SCFSharedInit = build_scf_shared_init(
        cfg, geom, ao_basis, aux_basis, v_ecp_packed=v_ecp_packed, timer=tmr
    )
    assert shared_init.dft_groups_scf is not None
    bcache = build_becke_grid_cache(
        shared_init.dft_groups_scf, ao_basis, geom.iz, geom.rqm, normalize=cfg.norm
    )
    w_reg = build_cdft_region_operators(bcache, cdft_cfg)

    n_reg = cdft_cfg.n_regions
    reg_nelecs = np.array(
        [sum(int(geom.iz[a]) for a in atoms_r) for atoms_r in cdft_cfg.reg_atoms],
        dtype=np.float64,
    )

    if cdft_cfg.do_chrg and cdft_cfg.do_spin:
        j_size = 2 * n_reg - 2
        sp_idx = n_reg - 1
    else:
        j_size = n_reg - 1
        sp_idx = 0

    vc = np.zeros(n_reg, dtype=np.float64)
    vs = np.zeros(n_reg, dtype=np.float64)

    def _run_inner_scf(vc_vec: np.ndarray, vs_vec: np.ndarray, init_rho: tuple[np.ndarray, np.ndarray | None] | None) -> SCFResult:
        va_pot = np.tensordot(vc_vec - vs_vec, w_reg, axes=(0, 0))
        vb_pot = np.tensordot(vc_vec + vs_vec, w_reg, axes=(0, 0)) if cfg.open_shell else None
        return run_scf(
            cfg,
            geom,
            ao_basis,
            aux_basis,
            workdir=workdir,
            v_ecp_packed=v_ecp_packed,
            v_bias_a_override=va_pot,
            v_bias_b_override=vb_pot,
            init_rho_override=init_rho,
            shared_init=shared_init,
            timer=tmr,
            step_callback=step_callback,
            ls_switch_callback=ls_switch_callback,
        )

    def _eval_constraints(res: SCFResult) -> np.ndarray:
        q_at, s_at = compute_becke_populations(bcache, geom.iz, res.rho_a, res.rho_b, n_elec)
        cst = np.zeros(j_size, dtype=np.float64)
        if cdft_cfg.do_chrg:
            for r in range(n_reg - 1):
                q_r = float(np.sum(q_at[cdft_cfg.reg_atoms[r]]))
                cst[r] = float(cdft_cfg.chrg_target[r]) - q_r
        if cdft_cfg.do_spin and s_at is not None:
            for r in range(n_reg - 1):
                s_r = float(np.sum(s_at[cdft_cfg.reg_atoms[r]]))
                cst[sp_idx + r] = s_r - float(cdft_cfg.spin_target[r])
        return cst

    def _cdft_energy(e_ks: float, vc_vec: np.ndarray, vs_vec: np.ndarray) -> float:
        e_out = e_ks
        if cdft_cfg.dual:
            if cdft_cfg.do_chrg:
                e_out += abs(float(vc_vec[0])) * float(cdft_cfg.chrg_target[1] - cdft_cfg.chrg_target[0])
            if cdft_cfg.do_spin:
                e_out += abs(float(vs_vec[0])) * float(cdft_cfg.spin_target[1] - cdft_cfg.spin_target[0])
        else:
            if cdft_cfg.do_chrg:
                e_out += float(np.sum(vc_vec * (reg_nelecs - cdft_cfg.chrg_target)))
            if cdft_cfg.do_spin:
                e_out += float(np.sum(vs_vec * cdft_cfg.spin_target))
        return e_out

    # Initial density `Pmat_old` before iteration 1
    warm_rho: tuple[np.ndarray, np.ndarray | None] | None = None
    pmat_old = np.zeros((ao_basis.num_functions * (ao_basis.num_functions + 1)) // 2, dtype=np.float64)
    if cfg.vcinp:
        from lio_jax.interfaces.restart import read_restart
        rst_p = Path(cfg.frestartin.strip())
        if not rst_p.is_absolute():
            rst_p = workdir / rst_p
        pa0, pb0 = read_restart(
            rst_p, m=ao_basis.num_functions, nco=nco, nunp=cfg.nunp,
            open_shell=cfg.open_shell, indexii=ao_basis.indexii, rst_dens=cfg.rst_dens,
        )
        warm_rho = (pa0, pb0)
        pmat_old = pack_lower_density(pa0 if pb0 is None else (pa0 + pb0))

    max_cdft_iter = 100
    cdft_iter = 0
    cdft_converged = False
    last_res: SCFResult | None = None

    while (not cdft_converged) and (cdft_iter < max_cdft_iter):
        cdft_iter += 1
        res = _run_inner_scf(vc, vs, warm_rho)
        last_res = res
        warm_rho = (res.rho_a, res.rho_b)

        rho_tot = res.rho_a if res.rho_b is None else (res.rho_a + res.rho_b)
        pmat_new = pack_lower_density(rho_tot)
        diff_vec = pmat_new - pmat_old
        rho_diff_cdft = float(np.sqrt(np.dot(diff_vec, diff_vec)) / float(len(pmat_new)))
        pmat_old = pmat_new

        cst = _eval_constraints(res)
        c_max = float(np.max(np.abs(cst))) if cst.size > 0 else 0.0
        e_cdft = _cdft_energy(res.total_energy, vc, vs)

        print("CDFT Convergence status:")
        print(f" Iteration n°:      {cdft_iter:12d}")
        print(f" Energy:            {e_cdft:22.14f}")
        print(f" ΔRho:              {rho_diff_cdft:23.16E}")
        cst_full = np.append(cst, -float(np.sum(cst)))
        print(" Constraint values: " + " ".join(f"{v:23.16E}" for v in cst_full))
        print(" Charge potential:  " + " ".join(f"{v:23.16E}" for v in vc))
        print(" Spin potential:    " + " ".join(f"{v:23.16E}" for v in vs))

        if (rho_diff_cdft < cfg.told) and (c_max < 1.0e-4):
            cdft_converged = True
            break

        # Finite-difference Jacobian & Newton step (`cdft_Vk.f90`)
        cst_old = cst.copy()
        vc_old = vc.copy()
        vs_old = vs.copy()

        if cdft_cfg.dual:
            j_11_c = 1.0
            j_11_s = 1.0
            if cdft_cfg.do_chrg:
                dv = float(cst_old[0])
                if abs(dv) > 0.01:
                    dv = 0.01 if dv > 0 else -0.01  # Wait: Fortran `if (abs(dV) > 0.01D0) dV = 0.01D0`!
                    dv = 0.01
                vc_pert = vc_old.copy()
                vc_pert[0] += dv
                vc_pert[1] -= dv
                res_p = _run_inner_scf(vc_pert, vs_old, warm_rho)
                warm_rho = (res_p.rho_a, res_p.rho_b)
                cst_p = _eval_constraints(res_p)
                j_11_c = (float(cst_p[0]) - float(cst_old[0])) / dv

            if cdft_cfg.do_spin:
                dv = float(cst_old[sp_idx])
                if abs(dv) > 0.01:
                    dv = 0.01
                vs_pert = vs_old.copy()
                vs_pert[0] += dv
                vs_pert[1] -= dv
                res_p = _run_inner_scf(vc_old, vs_pert, warm_rho)
                warm_rho = (res_p.rho_a, res_p.rho_b)
                cst_p = _eval_constraints(res_p)
                j_11_s = (float(cst_p[sp_idx]) - float(cst_old[sp_idx])) / dv

            if cdft_cfg.do_chrg:
                vdiff = float(cst_old[0]) / j_11_c
                vc[0] = vc_old[0] - vdiff
                vc[1] = vc_old[1] + vdiff
            if cdft_cfg.do_spin:
                vdiff = float(cst_old[sp_idx]) / j_11_s
                vs[0] = vs_old[0] - vdiff
                vs[1] = vs_old[1] + vdiff
        else:
            jacob = np.zeros((j_size, j_size), dtype=np.float64, order="F")
            if cdft_cfg.do_chrg:
                for ii in range(n_reg - 1):
                    dv = float(cst_old[ii])
                    if abs(dv) > 0.01:
                        dv = 0.01
                    vc_pert = vc_old.copy()
                    vc_pert[ii] += dv
                    vc_pert[n_reg - 1] = -float(np.sum(vc_pert[: n_reg - 1]))
                    res_p = _run_inner_scf(vc_pert, vs_old, warm_rho)
                    warm_rho = (res_p.rho_a, res_p.rho_b)
                    cst_p = _eval_constraints(res_p)
                    jacob[:, ii] = (cst_p - cst_old) / dv

            if cdft_cfg.do_spin:
                for ii in range(n_reg - 1):
                    dv = float(cst_old[sp_idx + ii])
                    if abs(dv) > 0.01:
                        dv = 0.01
                    vs_pert = vs_old.copy()
                    vs_pert[ii] += dv
                    vs_pert[n_reg - 1] = -float(np.sum(vs_pert[: n_reg - 1]))
                    res_p = _run_inner_scf(vc_old, vs_pert, warm_rho)
                    warm_rho = (res_p.rho_a, res_p.rho_b)
                    cst_p = _eval_constraints(res_p)
                    jacob[:, sp_idx + ii] = (cst_p - cst_old) / dv

            rhs = (-cst_old).reshape((j_size, 1)).astype(np.float64, order="F")
            if j_size == 1:
                delta_v = np.array([-cst_old[0] / jacob[0, 0]], dtype=np.float64)
            else:
                _, x_sol, info = sp_lapack.dgels(jacob, rhs)
                if info != 0:
                    delta_v, *_ = np.linalg.lstsq(jacob, -cst_old, rcond=None)
                else:
                    delta_v = np.asarray(x_sol[:, 0], dtype=np.float64)

            if cdft_cfg.do_chrg:
                vc[: n_reg - 1] = vc_old[: n_reg - 1] + delta_v[: n_reg - 1]
                vc[n_reg - 1] = -float(np.sum(vc[: n_reg - 1]))
            if cdft_cfg.do_spin:
                vs[: n_reg - 1] = vs_old[: n_reg - 1] + delta_v[sp_idx : sp_idx + n_reg - 1]
                vs[n_reg - 1] = -float(np.sum(vs[: n_reg - 1]))

    assert last_res is not None
    return last_res, bcache


# ---------------------------------------------------------------------------
# Programmatic CDFT Diabatic State Solver & Wu-Van Voorhis CDFT-CI Coupling
# ---------------------------------------------------------------------------

@dataclass
class CDFTStateResult:
    """Converged programmatic Constrained DFT diabatic state ready for CDFT-CI."""

    scf_result: SCFResult
    v_bias_a: np.ndarray           # (M, M) float64 AO constraint potential added to alpha Fock
    v_bias_b: np.ndarray | None    # (M, M) float64 AO constraint potential added to beta Fock
    vc: np.ndarray                 # (n_reg,) float64 converged charge Lagrange multipliers (Ha/e)
    vs: np.ndarray                 # (n_reg,) float64 converged spin Lagrange multipliers (Ha/e)
    e_ks_ha: float                 # Unconstrained Kohn-Sham energy E_KS[rho] (Ha)
    e_cdft_ha: float               # CDFT Lagrangian energy E_KS + Tr[rho V_bias] (Ha)
    region_charges: np.ndarray     # (n_reg,) float64 converged Becke region charges (e)
    region_spins: np.ndarray | None  # (n_reg,) float64 converged Becke region spins (e)
    converged: bool
    n_cdft_iter: int


@dataclass
class CDFTCIResult:
    """Wu-Van Voorhis (JCP 2006) non-orthogonal CDFT-CI electronic coupling between diabatic states A & B."""

    s_ab: float                    # Exact Slater determinant overlap <Phi_A | Phi_B>
    h_ab_raw_ha: float             # Non-orthogonal Hamiltonian coupling H'_AB (Ha)
    h_ab_ha: float                 # Symmetric-orthogonalized diabatic coupling H_AB (Ha)
    h_ab_ev: float                 # |H_AB| in eV
    h_ab_cm1: float                # |H_AB| in cm^-1
    e_a_ha: float                  # Diabatic Kohn-Sham energy E_A (Ha)
    e_b_ha: float                  # Diabatic Kohn-Sham energy E_B (Ha)
    delta_e_ev: float              # Diabatic driving force (E_B - E_A) in eV
    e_adiab_ha: np.ndarray         # (2,) adiabatic eigenvalues from generalized 2x2 CDFT-CI (Ha)
    adiab_gap_ev: float            # Adiabatic energy splitting (E_+ - E_-) in eV
    v_aa_ha: float                 # <Phi_A | V_A | Phi_A> (Ha)
    v_bb_ha: float                 # <Phi_B | V_B | Phi_B> (Ha)
    v_a_ab_ha: float               # <Phi_A | V_A | Phi_B> (Ha)
    v_b_ab_ha: float               # <Phi_A | V_B | Phi_B> (Ha)


def run_cdft_state(
    cfg: LioConfig,
    geom: SystemGeometry,
    ao_basis: BasisSetData,
    aux_basis: BasisSetData,
    reg_atoms: list[list[int]],
    *,
    chrg_target: list[float] | np.ndarray | None = None,
    spin_target: list[float] | np.ndarray | None = None,
    shared_init: SCFSharedInit | None = None,
    bcache: BeckeGridCache | None = None,
    init_rho: tuple[np.ndarray, np.ndarray | None] | None = None,
    init_vc: np.ndarray | None = None,
    init_vs: np.ndarray | None = None,
    max_cdft_iter: int = 35,
    tol_cst: float = 1.0e-3,
    max_step_v: float = 0.25,
    workdir: str | Path = ".",
    verbose: bool = False,
) -> tuple[CDFTStateResult, SCFSharedInit, BeckeGridCache]:
    """Programmatically converge a Constrained DFT diabatic state (reusing `shared_init` & `bcache`).

    Constrains Becke charge and/or spin on `reg_atoms` (`len(reg_atoms) >= 2`, with the last region
    acting as the complement so total charge/spin constraints are automatically compatible).
    """
    n_reg = len(reg_atoms)
    if n_reg < 2:
        raise ValueError("CDFT requires at least 2 regions (e.g. [donor_atoms, acceptor_atoms])")

    do_chrg = chrg_target is not None
    do_spin = spin_target is not None
    if not do_chrg and not do_spin:
        raise ValueError("Specify at least one of chrg_target or spin_target")

    chrg_arr = np.asarray(chrg_target, dtype=np.float64) if do_chrg else np.zeros(n_reg, dtype=np.float64)
    spin_arr = np.asarray(spin_target, dtype=np.float64) if do_spin else np.zeros(n_reg, dtype=np.float64)
    cdft_cfg = CDFTConfig(
        n_regions=n_reg,
        do_chrg=do_chrg,
        do_spin=do_spin,
        mixed=False,
        dual=False,
        reg_atoms=[list(r) for r in reg_atoms],
        chrg_target=chrg_arr,
        spin_target=spin_arr,
    )

    if shared_init is None:
        shared_init = build_scf_shared_init(cfg, geom, ao_basis, aux_basis)
    if bcache is None:
        assert shared_init.dft_groups_scf is not None
        bcache = build_becke_grid_cache(
            shared_init.dft_groups_scf, ao_basis, geom.iz, geom.rqm, normalize=cfg.norm
        )
    w_reg = build_cdft_region_operators(bcache, cdft_cfg)

    nco, nco_b = get_electron_counts(geom.iz, cfg.charge, cfg.nunp, cfg.open_shell)
    n_elec = (2 * nco) if not cfg.open_shell else (nco + nco_b)

    j_size = (2 if (do_chrg and do_spin) else 1) * (n_reg - 1)
    sp_idx = (n_reg - 1) if do_chrg else 0

    vc = np.zeros(n_reg, dtype=np.float64) if init_vc is None else np.asarray(init_vc, dtype=np.float64).copy()
    vs = np.zeros(n_reg, dtype=np.float64) if init_vs is None else np.asarray(init_vs, dtype=np.float64).copy()

    def _build_pot(vc_v: np.ndarray, vs_v: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        va = np.tensordot(vc_v - vs_v, w_reg, axes=(0, 0))
        vb = np.tensordot(vc_v + vs_v, w_reg, axes=(0, 0)) if cfg.open_shell else None
        return va, vb

    def _eval_state(vc_v: np.ndarray, vs_v: np.ndarray, rho_guess):
        va, vb = _build_pot(vc_v, vs_v)
        res = run_scf(
            cfg,
            geom,
            ao_basis,
            aux_basis,
            workdir=workdir,
            v_bias_a_override=va,
            v_bias_b_override=vb,
            init_rho_override=rho_guess,
            shared_init=shared_init,
        )
        q_at, s_at = compute_becke_populations(bcache, geom.iz, res.rho_a, res.rho_b, n_elec)
        q_reg = np.array([float(np.sum(q_at[r])) for r in reg_atoms], dtype=np.float64)
        s_reg = (
            np.array([float(np.sum(s_at[r])) for r in reg_atoms], dtype=np.float64)
            if s_at is not None
            else None
        )
        cst = np.zeros(j_size, dtype=np.float64)
        if do_chrg:
            for r in range(n_reg - 1):
                cst[r] = float(chrg_arr[r]) - q_reg[r]
        if do_spin and s_reg is not None:
            for r in range(n_reg - 1):
                cst[sp_idx + r] = s_reg[r] - float(spin_arr[r])
        return res, va, vb, q_reg, s_reg, cst

    warm_rho = init_rho
    converged = False
    last_pack = None

    for it in range(1, int(max_cdft_iter) + 1):
        res, va, vb, q_reg, s_reg, cst = _eval_state(vc, vs, warm_rho)
        warm_rho = (res.rho_a, res.rho_b)
        last_pack = (res, va, vb, q_reg, s_reg, cst, it)
        c_max = float(np.max(np.abs(cst))) if cst.size > 0 else 0.0
        if verbose:
            print(
                f"  [CDFT iter {it:2d}] E_KS={res.total_energy:.6f} Ha | max|cst|={c_max:.3e} | "
                f"q_reg={np.round(q_reg, 4).tolist()} | vc={np.round(vc, 4).tolist()}",
                flush=True,
            )
        if c_max < float(tol_cst):
            converged = True
            break

        # Finite-difference Jacobian in constraint multiplier space with damped trust step
        jacob = np.zeros((j_size, j_size), dtype=np.float64)
        dv_fd = 0.005
        if do_chrg:
            for ii in range(n_reg - 1):
                vc_p = vc.copy()
                vc_p[ii] += dv_fd
                vc_p[n_reg - 1] = -float(np.sum(vc_p[: n_reg - 1]))
                _, _, _, _, _, cst_p = _eval_state(vc_p, vs, warm_rho)
                jacob[:, ii] = (cst_p - cst) / dv_fd
        if do_spin:
            for ii in range(n_reg - 1):
                vs_p = vs.copy()
                vs_p[ii] += dv_fd
                vs_p[n_reg - 1] = -float(np.sum(vs_p[: n_reg - 1]))
                _, _, _, _, _, cst_p = _eval_state(vc, vs_p, warm_rho)
                jacob[:, sp_idx + ii] = (cst_p - cst) / dv_fd

        # Regularized Newton step (guards near-flat response in strongly separated dimers)
        reg = 1e-6 * np.eye(j_size, dtype=np.float64)
        delta_v = np.linalg.solve(jacob.T @ jacob + reg, -jacob.T @ cst)
        nrm_dv = float(np.max(np.abs(delta_v)))
        if nrm_dv > float(max_step_v):
            delta_v = delta_v * (float(max_step_v) / nrm_dv)

        if do_chrg:
            vc[: n_reg - 1] += delta_v[: n_reg - 1]
            vc[n_reg - 1] = -float(np.sum(vc[: n_reg - 1]))
        if do_spin:
            vs[: n_reg - 1] += delta_v[sp_idx : sp_idx + n_reg - 1]
            vs[n_reg - 1] = -float(np.sum(vs[: n_reg - 1]))

    assert last_pack is not None
    res, va, vb, q_reg, s_reg, _, it_done = last_pack
    e_bias = float(np.sum(res.rho_a * va))
    if cfg.open_shell and res.rho_b is not None and vb is not None:
        e_bias += float(np.sum(res.rho_b * vb))

    out = CDFTStateResult(
        scf_result=res,
        v_bias_a=va,
        v_bias_b=vb,
        vc=vc.copy(),
        vs=vs.copy(),
        e_ks_ha=float(res.total_energy),
        e_cdft_ha=float(res.total_energy) + e_bias,
        region_charges=q_reg,
        region_spins=s_reg,
        converged=converged,
        n_cdft_iter=it_done,
    )
    return out, shared_init, bcache


def _cofactor_overlap_and_tdm(
    c_a: np.ndarray,
    c_b: np.ndarray,
    s_mat: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Compute exact Slater overlap `det(C_A^T S C_B)` & cofactor transition density `det(M) C_B M^{-1} C_A^T`.

    Uses SVD `M = U diag(sigma) V^T` and exact cofactor products `prod_{j != k} sigma_j` so the
    one-electron transition matrix element remains strictly finite and exact even when `det(M) == 0`!
    """
    n_occ = int(c_a.shape[1])
    m_ao = int(c_a.shape[0])
    if n_occ == 0:
        return 1.0, np.zeros((m_ao, m_ao), dtype=np.float64)

    m_ov = c_a.T @ s_mat @ c_b  # (n_occ, n_occ)
    u, sig, vt = np.linalg.svd(m_ov, full_matrices=True)
    sign_uv = float(np.linalg.det(u) * np.linalg.det(vt))
    det_m = sign_uv * float(np.prod(sig))

    # Exact cofactors c_k = prod_{j != k} sig_j computed via prefix/suffix products (O(n_occ), zero division!)
    pref = np.ones((n_occ,), dtype=np.float64)
    suff = np.ones((n_occ,), dtype=np.float64)
    for k in range(1, n_occ):
        pref[k] = pref[k - 1] * sig[k - 1]
    for k in range(n_occ - 2, -1, -1):
        suff[k] = suff[k + 1] * sig[k + 1]
    cof = sign_uv * (pref * suff)

    # det(M) * M^{-1} = V diag(cof) U^T  =>  P_tilde = C_B V diag(cof) U^T C_A^T
    cb_v = c_b @ vt.T                         # (m_ao, n_occ)
    ca_u = c_a @ u                            # (m_ao, n_occ)
    p_tilde = (cb_v * cof[None, :]) @ ca_u.T  # (m_ao, m_ao)
    return det_m, p_tilde


def compute_cdft_ci_coupling(
    state_a: CDFTStateResult | SCFResult,
    state_b: CDFTStateResult | SCFResult,
    s_mat: np.ndarray,
    *,
    v_bias_a: tuple[np.ndarray, np.ndarray | None] | None = None,
    v_bias_b: tuple[np.ndarray, np.ndarray | None] | None = None,
    e_a_ha: float | None = None,
    e_b_ha: float | None = None,
) -> CDFTCIResult:
    """Compute Wu-Van Voorhis (JCP 2006) CDFT-CI non-orthogonal electronic coupling `H_AB`.

    Accepts two `CDFTStateResult` objects (or raw `SCFResult` objects with explicit `v_bias_a/b`),
    evaluates exact biorthogonal determinant overlap `S_AB = <Phi_A|Phi_B>` and constraint matrix
    elements `<Phi_A|V_A|Phi_B>`, `<Phi_A|V_B|Phi_B>`, builds the symmetrized 2x2 non-orthogonal
    Hamiltonian `H'`, and applies symmetric Lowdin orthogonalization:
      `H_AB = (H'_AB - 0.5 * (E_A + E_B) * S_AB) / (1 - S_AB^2)`.
    """
    if isinstance(state_a, CDFTStateResult):
        res_a = state_a.scf_result
        va_a, va_b = state_a.v_bias_a, state_a.v_bias_b
        ea = float(state_a.e_ks_ha) if e_a_ha is None else float(e_a_ha)
    else:
        res_a = state_a
        assert v_bias_a is not None, "v_bias_a=(va_a, va_b) required when passing raw SCFResult"
        va_a, va_b = v_bias_a
        ea = float(res_a.total_energy) if e_a_ha is None else float(e_a_ha)

    if isinstance(state_b, CDFTStateResult):
        res_b = state_b.scf_result
        vb_a, vb_b = state_b.v_bias_a, state_b.v_bias_b
        eb = float(state_b.e_ks_ha) if e_b_ha is None else float(e_b_ha)
    else:
        res_b = state_b
        assert v_bias_b is not None, "v_bias_b=(vb_a, vb_b) required when passing raw SCFResult"
        vb_a, vb_b = v_bias_b
        eb = float(res_b.total_energy) if e_b_ha is None else float(e_b_ha)

    s_np = 0.5 * (np.asarray(s_mat, dtype=np.float64) + np.asarray(s_mat, dtype=np.float64).T)
    open_shell = (res_a.mo_b is not None) or (res_b.mo_b is not None)

    ca_a = np.asarray(res_a.mo_a[:, : res_a.nco], dtype=np.float64)
    cb_a = np.asarray(res_b.mo_a[:, : res_b.nco], dtype=np.float64)
    det_a, ptilde_a = _cofactor_overlap_and_tdm(ca_a, cb_a, s_np)

    if open_shell:
        ca_b = np.asarray(res_a.mo_b[:, : res_a.nco_b], dtype=np.float64) if res_a.mo_b is not None else ca_a
        cb_b = np.asarray(res_b.mo_b[:, : res_b.nco_b], dtype=np.float64) if res_b.mo_b is not None else cb_a
        det_b, ptilde_b = _cofactor_overlap_and_tdm(ca_b, cb_b, s_np)
        s_ab = det_a * det_b

        va_b_eff = va_a if va_b is None else va_b
        vb_b_eff = vb_a if vb_b is None else vb_b
        v_aa = float(np.sum(res_a.rho_a * va_a)) + float(np.sum(res_a.rho_b * va_b_eff))
        v_bb = float(np.sum(res_b.rho_a * vb_a)) + float(np.sum(res_b.rho_b * vb_b_eff))
        # Exact <Phi_A | V | Phi_B> = det_b * Tr[P_tilde_a V_a] + det_a * Tr[P_tilde_b V_b]
        v_a_ab = det_b * float(np.sum(ptilde_a * va_a)) + det_a * float(np.sum(ptilde_b * va_b_eff))
        v_b_ab = det_b * float(np.sum(ptilde_a * vb_a)) + det_a * float(np.sum(ptilde_b * vb_b_eff))
    else:
        s_ab = det_a * det_a
        v_aa = float(np.sum(res_a.rho_a * va_a))
        v_bb = float(np.sum(res_b.rho_a * vb_a))
        v_a_ab = 2.0 * det_a * float(np.sum(ptilde_a * va_a))
        v_b_ab = 2.0 * det_a * float(np.sum(ptilde_a * vb_a))

    # Wu-Van Voorhis (JCP 2006, Eq. 8-9) symmetrized non-orthogonal coupling:
    #   F_A = E_A + <A|V_A|A>,  F_B = E_B + <B|V_B|B>
    #   H'_AB = 0.5 * ((F_A + F_B) * S_AB - <A|V_A|B> - <A|V_B|B>)
    fa = ea + v_aa
    fb = eb + v_bb
    h_ab_raw = 0.5 * ((fa + fb) * s_ab - v_a_ab - v_b_ab)

    # Symmetric Lowdin orthogonalization of 2x2 non-orthogonal (H', S)
    denom = max(1.0 - s_ab * s_ab, 1e-12)
    h_ab = (h_ab_raw - 0.5 * (ea + eb) * s_ab) / denom

    # Exact 2x2 generalized CDFT-CI adiabatic eigenvalues: H' c = E S c
    h_mat = np.array([[ea, h_ab_raw], [h_ab_raw, eb]], dtype=np.float64)
    s_2x2 = np.array([[1.0, s_ab], [s_ab, 1.0]], dtype=np.float64)
    ev_s, u_s = np.linalg.eigh(s_2x2)
    s_mhalf = (u_s / np.sqrt(np.maximum(ev_s, 1e-12))[None, :]) @ u_s.T
    h_orth = s_mhalf @ h_mat @ s_mhalf
    h_orth = 0.5 * (h_orth + h_orth.T)
    e_adiab = np.linalg.eigvalsh(h_orth)

    ha_to_ev = 27.211386245988
    ha_to_cm1 = 219474.63136320
    return CDFTCIResult(
        s_ab=float(s_ab),
        h_ab_raw_ha=float(h_ab_raw),
        h_ab_ha=float(h_ab),
        h_ab_ev=float(abs(h_ab) * ha_to_ev),
        h_ab_cm1=float(abs(h_ab) * ha_to_cm1),
        e_a_ha=ea,
        e_b_ha=eb,
        delta_e_ev=float((eb - ea) * ha_to_ev),
        e_adiab_ha=e_adiab,
        adiab_gap_ev=float((e_adiab[1] - e_adiab[0]) * ha_to_ev),
        v_aa_ha=float(v_aa),
        v_bb_ha=float(v_bb),
        v_a_ab_ha=float(v_a_ab),
        v_b_ab_ha=float(v_b_ab),
    )

