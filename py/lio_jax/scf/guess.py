"""Initial SCF density guesses (core Hamiltonian, atomic SAD, and restart loading)."""

from __future__ import annotations

from functools import partial
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.core.basis import BasisSetData, build_cart_to_sph_matrix
from lio_jax.core.config import LioConfig, SystemGeometry
from lio_jax.core.constants import ANG_DEG, BOHR, PI
from lio_jax.core.linalg import diag_symmetric_cpu
from lio_jax.core.runtime import BoundedCache
from lio_jax.core.symmetry import unpack_lower_operator
from lio_jax.env.dftu import build_broken_symmetry_zeeman_bias
from lio_jax.integrals.one_electron import compute_one_electron_integrals
from lio_jax.interfaces.restart import read_restart_with_mos
from lio_jax.scf.diag import build_orthogonalizer_cpu
from lio_jax.scf.types import GPU_EIGH_M_CROSSOVER
from lio_jax.xc.grid import RM2T_ANGSTROM
from lio_jax.xc.lebedev import build_lebedev_grid

__all__ = [
    "build_initial_density",
    "build_sad_initial_density",
    "initial_guess_gpu_f32",
]


_ATOMIC_EEC_SPD: dict[int, tuple[float, float, float]] = {
    1: (1.0, 0.0, 0.0), 2: (2.0, 0.0, 0.0),
    3: (3.0, 0.0, 0.0), 4: (4.0, 0.0, 0.0), 5: (4.0, 1.0, 0.0),
    6: (4.0, 2.0, 0.0), 7: (4.0, 3.0, 0.0), 8: (4.0, 4.0, 0.0),
    9: (4.0, 5.0, 0.0), 10: (4.0, 6.0, 0.0),
    11: (5.0, 6.0, 0.0), 12: (6.0, 6.0, 0.0), 13: (6.0, 7.0, 0.0),
    14: (6.0, 8.0, 0.0), 15: (6.0, 9.0, 0.0), 16: (6.0, 10.0, 0.0),
    17: (6.0, 11.0, 0.0), 18: (6.0, 12.0, 0.0),
    19: (7.0, 12.0, 0.0), 20: (8.0, 12.0, 0.0),
    21: (8.0, 12.0, 1.0), 22: (8.0, 12.0, 2.0), 23: (8.0, 12.0, 3.0),
    24: (7.0, 12.0, 5.0), 25: (8.0, 12.0, 5.0), 26: (8.0, 12.0, 6.0),
    27: (8.0, 12.0, 7.0), 28: (8.0, 12.0, 8.0), 29: (7.0, 12.0, 10.0),
    30: (8.0, 12.0, 10.0),
}


@partial(jax.jit, static_argnames=("n_occ_max",))
def initial_guess_gpu_f32(
    f_guess: jax.Array,
    x_mat: jax.Array,
    n_occ_max: int,
) -> jax.Array:
    """Fast FP32 GPU Extended-Huckel/core initial guess (only occupied MOs transformed)."""
    x32 = x_mat.astype(jnp.float32)
    f32 = f_guess.astype(jnp.float32)
    f_on = jnp.matmul(
        x32.T,
        jnp.matmul(f32, x32, precision=jax.lax.Precision.HIGHEST),
        precision=jax.lax.Precision.HIGHEST,
    )
    f_sym = jnp.float32(0.5) * (f_on + f_on.T)
    _, c_on = jnp.linalg.eigh(f_sym)
    c_occ = c_on[:, :n_occ_max]
    c_ao = jnp.matmul(x32, c_occ, precision=jax.lax.Precision.HIGHEST)
    signs = jnp.where(c_ao[0, :] < 0.0, jnp.float32(-1.0), jnp.float32(1.0))
    return (c_ao * signs[None, :]).astype(jnp.float64)


_ShellSig = tuple[int, int, tuple[float, ...], tuple[float, ...]]
_AtomBasisSig = tuple[_ShellSig, ...]
_SadCacheKey = tuple[int, bool, bool, _AtomBasisSig]
_SAD_ATOM_CACHE: BoundedCache[_SadCacheKey, np.ndarray] = BoundedCache(maxsize=128)
_SAD_ANG_GRID: tuple[np.ndarray, np.ndarray] | None = None


def _vwn5_vc_np(rho: np.ndarray) -> np.ndarray:
    """Unpolarized VWN5 LDA correlation potential `v_c(rho)` for 1-atom spherical SAD."""
    rs = (3.0 / (4.0 * PI * rho)) ** (1.0 / 3.0)
    x = np.sqrt(rs)
    a_c, x0, b_c, c_c = 0.0310907, -0.10498, 3.72744, 12.9352
    q_c = math.sqrt(4.0 * c_c - b_c * b_c)
    x_poly = x * x + b_c * x + c_c
    x0_poly = x0 * x0 + b_c * x0 + c_c
    atan_t = np.arctan(q_c / (2.0 * x + b_c))
    ec = a_c * (
        np.log(x * x / x_poly)
        + (2.0 * b_c / q_c) * atan_t
        - (b_c * x0 / x0_poly) * (np.log((x - x0) ** 2 / x_poly) + (2.0 * (b_c + 2.0 * x0) / q_c) * atan_t)
    )
    dec_dx = a_c * (
        2.0 / x
        - (2.0 * x + b_c) / x_poly
        - (4.0 * b_c) / ((2.0 * x + b_c) ** 2 + q_c * q_c)
        - (b_c * x0 / x0_poly)
        * (
            2.0 / (x - x0)
            - (2.0 * x + b_c) / x_poly
            - 4.0 * (b_c + 2.0 * x0) / ((2.0 * x + b_c) ** 2 + q_c * q_c)
        )
    )
    return ec - (x / 6.0) * dec_dx


def _sad_build_occ(eps: np.ndarray, nel: float, temp: float = 0.0) -> np.ndarray:
    """Spherical degeneracy-averaged Aufbau (or smooth Fermi-Dirac) occupations for 1-atom SAD."""
    n_orb = len(eps)
    if temp > 0.0:
        lo = float(eps[0]) - 20.0 * temp
        hi = float(eps[-1]) + 20.0 * temp
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            occ = 2.0 / (1.0 + np.exp(np.clip((eps - mid) / temp, -60.0, 60.0)))
            if float(np.sum(occ)) > nel:
                hi = mid
            else:
                lo = mid
        mid = 0.5 * (lo + hi)
        return 2.0 / (1.0 + np.exp(np.clip((eps - mid) / temp, -60.0, 60.0)))

    occ = np.zeros(n_orb, dtype=np.float64)
    rem = float(nel)
    idx = 0
    while idx < n_orb and rem > 1.0e-12:
        j = idx + 1
        while j < n_orb and abs(float(eps[j]) - float(eps[idx])) < 1.0e-3:
            j += 1
        deg = j - idx
        cap = 2.0 * deg
        if rem >= cap:
            occ[idx:j] = 2.0
            rem -= cap
        else:
            occ[idx:j] = rem / deg
            rem = 0.0
        idx = j
    return occ


def _extract_single_atom_basis(ao_basis: BasisSetData, atom_idx: int) -> tuple[BasisSetData, np.ndarray, _AtomBasisSig]:
    """Slice a single atom's basis shells out of `ao_basis` for cached spherical SAD."""
    sh_idx = np.where(ao_basis.shell_atom == atom_idx)[0]
    n_sh = len(sh_idx)
    f_idx_parts: list[np.ndarray] = []
    sh_fstart = np.empty(n_sh, dtype=np.int32)
    cur = 0
    sig_shells: list[_ShellSig] = []
    for loc_s, s_raw in enumerate(sh_idx):
        s = int(s_raw)
        sh_fstart[loc_s] = cur
        lv = int(ao_basis.shell_l[s])
        n_pr = int(ao_basis.shell_nprim[s])
        deg = ANG_DEG[lv]
        fs = int(ao_basis.shell_func_start[s])
        f_idx_parts.append(np.arange(fs, fs + deg, dtype=np.int32))
        cur += deg
        sig_shells.append(
            (
                lv,
                n_pr,
                tuple(round(float(v), 12) for v in ao_basis.shell_exps[s, :n_pr]),
                tuple(round(float(v), 12) for v in ao_basis.shell_coefs[s, :n_pr]),
            )
        )

    f_idx = np.concatenate(f_idx_parts) if f_idx_parts else np.empty(0, dtype=np.int32)
    m_at = len(f_idx)
    sh_l = ao_basis.shell_l[sh_idx].copy()
    sh_np = ao_basis.shell_nprim[sh_idx].copy()
    max_p = int(sh_np.max()) if n_sh > 0 else 1
    sh_exps = ao_basis.shell_exps[sh_idx, :max_p].copy()
    sh_coefs = ao_basis.shell_coefs[sh_idx, :max_p].copy()
    ns = int(np.sum(sh_l == 0))
    n_p = int(np.sum(sh_l == 1)) * 3
    n_d = int(np.sum(sh_l == 2)) * 6
    n_f = int(np.sum(sh_l == 3)) * 10
    func_sh = (
        np.repeat(np.arange(n_sh, dtype=np.int32), [ANG_DEG[int(lv)] for lv in sh_l])
        if n_sh > 0
        else np.empty(0, dtype=np.int32)
    )
    ao_at = BasisSetData(
        num_functions=m_at,
        num_shells=n_sh,
        nshell_by_l=(ns, n_p, n_d),
        shell_atom=np.zeros(n_sh, dtype=np.int32),
        shell_l=sh_l,
        shell_nprim=sh_np,
        shell_func_start=sh_fstart,
        shell_exps=sh_exps,
        shell_coefs=sh_coefs,
        func_atom=np.zeros(m_at, dtype=np.int32),
        func_shell=func_sh,
        func_l=ao_basis.func_l[f_idx].copy(),
        func_powers=ao_basis.func_powers[f_idx].copy(),
        func_axial_scale=ao_basis.func_axial_scale[f_idx].copy(),
        func_nprim=ao_basis.func_nprim[f_idx].copy(),
        func_exps=ao_basis.func_exps[f_idx, :max_p].copy(),
        func_coefs_raw_norm=ao_basis.func_coefs_raw_norm[f_idx, :max_p].copy(),
        func_coefs_eff=ao_basis.func_coefs_eff[f_idx, :max_p].copy(),
        indexii=np.arange(m_at, dtype=np.int32),
        atmin=np.array([float(ao_basis.atmin[atom_idx])], dtype=np.float64),
        atom_ns=np.array([ns], dtype=np.int32),
        atom_np=np.array([n_p], dtype=np.int32),
        atom_nd=np.array([n_d], dtype=np.int32),
        atom_nf=np.array([n_f], dtype=np.int32),
        nf_funcs=n_f,
        max_l=int(sh_l.max()) if n_sh > 0 else 0,
    )
    return ao_at, f_idx, tuple(sig_shells)


def _solve_atomic_sad_density(
    z: int,
    ao_at: BasisSetData,
    *,
    normalize: bool,
    spherical: bool,
    cache_key: _SadCacheKey,
) -> np.ndarray:
    """Cached spherical-averaged 1-atom LDA-VWN5 KS-DFT density matrix `(m_at, m_at)`."""
    cached = _SAD_ATOM_CACHE.get(cache_key)
    if cached is not None:
        return cached

    global _SAD_ANG_GRID
    if _SAD_ANG_GRID is None:
        e_a, w_a = build_lebedev_grid(50)
        _SAD_ANG_GRID = (e_a, w_a / (4.0 * PI))
    e_ang, w_norm = _SAD_ANG_GRID

    m_at = ao_at.num_functions
    if m_at == 0 or z <= 0:
        return np.zeros((m_at, m_at), dtype=np.float64)

    s_at, h_pk, _ = compute_one_electron_integrals(
        ao_at,
        np.array([z], dtype=np.int32),
        np.zeros((1, 3), dtype=np.float64),
        normalize=normalize,
    )
    h_at = unpack_lower_operator(h_pk, m_at)
    t_c2s = build_cart_to_sph_matrix(ao_at, normalize=normalize) if spherical else None
    x_at, _ = build_orthogonalizer_cpu(s_at, use_lowdin=True, t_c2s=t_c2s, s_eval_cut=1.0e-7)

    n_r = 64
    q_rad = np.arange(1, n_r + 1, dtype=np.float64) / (n_r + 1.0)
    rm = (RM2T_ANGSTROM[z] if z < len(RM2T_ANGSTROM) else 1.5) / BOHR
    r_k = rm * (q_rad / (1.0 - q_rad)) ** 2
    dr_dq = 2.0 * rm * q_rad / ((1.0 - q_rad) ** 3)
    w_r = 4.0 * PI * (r_k ** 2) * dr_dq / (n_r + 1.0)

    y_ang = (
        (e_ang[:, 0:1] ** ao_at.func_powers[None, :, 0])
        * (e_ang[:, 1:2] ** ao_at.func_powers[None, :, 1])
        * (e_ang[:, 2:3] ** ao_at.func_powers[None, :, 2])
    )
    ang_mat = (y_ang * w_norm[:, None]).T @ y_ang

    rad_mat = np.zeros((n_r, m_at), dtype=np.float64)
    r2 = r_k * r_k
    coefs_src = ao_at.func_coefs_eff if normalize else ao_at.func_coefs_raw_norm
    for i in range(m_at):
        np_i = int(ao_at.func_nprim[i])
        rad_mat[:, i] = (r_k ** int(ao_at.func_l[i])) * np.sum(
            coefs_src[i, :np_i][None, :] * np.exp(-r2[:, None] * ao_at.func_exps[i, :np_i][None, :]),
            axis=1,
        )

    ev0, c0 = diag_symmetric_cpu(x_at.T @ h_at @ x_at)
    ca0 = x_at @ c0
    p_at = (ca0 * _sad_build_occ(ev0, float(z))[None, :]) @ ca0.T

    f_hist: list[np.ndarray] = []
    e_hist: list[np.ndarray] = []
    temp = 0.02 if z >= 21 else 0.0
    for it in range(1, 51):
        rho = np.maximum(np.einsum("km,mn,kn->k", rad_mat, p_at * ang_mat, rad_mat), 1.0e-30)
        dq = w_r * rho
        q_in = np.cumsum(dq) - 0.5 * dq
        dq_r = dq / r_k
        u_out = np.cumsum(dq_r[::-1])[::-1] - 0.5 * dq_r
        v_eff = (q_in / r_k + u_out) - ((3.0 / PI) ** (1.0 / 3.0)) * (rho ** (1.0 / 3.0)) + _vwn5_vc_np(rho)
        f_at = h_at + ang_mat * (rad_mat.T @ ((w_r * v_eff)[:, None] * rad_mat))
        f_on = x_at.T @ f_at @ x_at
        if it >= 2:
            p_on = x_at.T @ (s_at @ p_at @ s_at) @ x_at
            err = f_on @ p_on - p_on @ f_on
            f_hist.append(f_on)
            e_hist.append(err.ravel())
            if len(f_hist) > 6:
                f_hist.pop(0)
                e_hist.pop(0)
            nd = len(f_hist)
            if nd >= 2:
                b_mat = np.full((nd + 1, nd + 1), -1.0, dtype=np.float64)
                b_mat[nd, nd] = 0.0
                e_stk = np.stack(e_hist, axis=0)
                b_mat[:nd, :nd] = e_stk @ e_stk.T
                rhs = np.zeros(nd + 1, dtype=np.float64)
                rhs[nd] = -1.0
                try:
                    w_d = np.linalg.solve(b_mat, rhs)[:nd]
                    f_on = sum(w_d[k] * f_hist[k] for k in range(nd))
                except np.linalg.LinAlgError:
                    pass
        ev, c_on = diag_symmetric_cpu(f_on)
        c_ao = x_at @ c_on
        occ = _sad_build_occ(ev, float(z), temp=temp)
        p_new = (c_ao * occ[None, :]) @ c_ao.T
        diff = float(np.max(np.abs(p_new - p_at)))
        p_at = (0.5 * p_at + 0.5 * p_new) if it <= 3 else p_new
        if diff < 1.0e-7:
            break

    p_at = 0.5 * (p_at + p_at.T)
    _SAD_ATOM_CACHE[cache_key] = p_at
    return p_at


def build_sad_initial_density(
    cfg: LioConfig,
    geom: SystemGeometry,
    ao_basis: BasisSetData,
    nco: int,
    nco_b: int,
) -> tuple[np.ndarray, np.ndarray | None, None, None]:
    """Assemble block-diagonal Superposition of Atomic Densities (SAD) guess in `O(N_atom * m_at^2)`."""
    m = ao_basis.num_functions
    natom = len(geom.iz)
    p_sad = np.zeros((m, m), dtype=np.float64)
    z_sum = 0.0
    for at_idx in range(natom):
        z = int(geom.iz[at_idx])
        if z <= 0:
            continue
        ao_at, f_idx, sig_shells = _extract_single_atom_basis(ao_basis, at_idx)
        if len(f_idx) == 0:
            continue
        cache_key = (z, bool(cfg.norm), bool(cfg.spherical), sig_shells)
        p_at = _solve_atomic_sad_density(
            z, ao_at, normalize=cfg.norm, spherical=cfg.spherical, cache_key=cache_key
        )
        p_sad[np.ix_(f_idx, f_idx)] = p_at
        z_sum += float(z)

    if z_sum <= 0.0:
        if not cfg.open_shell:
            return p_sad, None, None, None
        return p_sad, p_sad.copy(), None, None

    if not cfg.open_shell:
        scale = (2.0 * float(nco)) / z_sum
        return (p_sad * scale if abs(scale - 1.0) > 1.0e-12 else p_sad), None, None, None
    return p_sad * (float(nco) / z_sum), p_sad * (float(nco_b) / z_sum), None, None


def build_initial_density(
    cfg: LioConfig,
    geom: SystemGeometry,
    ao_basis: BasisSetData,
    h_tot_packed: np.ndarray,
    s_mat: np.ndarray,
    x_mat_np: np.ndarray,
    x_mat_j: jax.Array | None,
    nco: int,
    nco_b: int,
    workdir: Path,
    *,
    has_ecp: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Construct initial AO density `(rho_a, rho_b)` and occupied MOs `(mo_occ_a, mo_occ_b)`."""
    m = ao_basis.num_functions
    if cfg.vcinp:
        rst_path = Path(cfg.frestartin.strip())
        if not rst_path.is_absolute():
            rst_path = workdir / rst_path
        pa, pb, ca, cb = read_restart_with_mos(
            rst_path,
            m=m,
            nco=nco,
            nunp=cfg.nunp,
            open_shell=cfg.open_shell,
            indexii=ao_basis.indexii,
            rst_dens=cfg.rst_dens,
        )
        return pa, pb, ca, cb

    h_mat = unpack_lower_operator(h_tot_packed, m)

    # Broken-Symmetry UKS local Lowdin Zeeman seeding (iter 0 only -> unconstrained SCF thereafter)
    if cfg.open_shell and cfg.bs_spin_atoms:
        bs_seed = build_broken_symmetry_zeeman_bias(
            ao_basis,
            s_mat,
            cfg.bs_spin_atoms,
            strength_ha=cfg.bs_seed_strength_ha,
            prefer_l=cfg.hubbard_l,
        )
        if bs_seed is not None:
            va_seed, vb_seed = bs_seed
            # Extended-Huckel (Wolffberg-Helmholtz) base Hamiltonian gives proper valence d-shell ordering
            h_diag = np.diag(h_mat)
            f_base = 0.5 * 1.75 * s_mat * (h_diag[:, None] + h_diag[None, :])
            f_base[np.diag_indices(m)] = h_diag
            fa_on = x_mat_np.T @ ((f_base + va_seed) @ x_mat_np)
            fb_on = x_mat_np.T @ ((f_base + vb_seed) @ x_mat_np)
            _, ca_on = diag_symmetric_cpu(fa_on)
            _, cb_on = diag_symmetric_cpu(fb_on)
            ca_ao = x_mat_np @ ca_on
            cb_ao = x_mat_np @ cb_on
            ca_ao *= np.where(ca_ao[0, :] < 0.0, -1.0, 1.0)[None, :]
            cb_ao *= np.where(cb_ao[0, :] < 0.0, -1.0, 1.0)[None, :]
            ca_raw = ca_ao[:, :nco]
            cb_raw = cb_ao[:, :nco_b]
            p_a = (ca_raw @ ca_raw.T) if nco > 0 else np.zeros((m, m), dtype=np.float64)
            p_b = (cb_raw @ cb_raw.T) if nco_b > 0 else np.zeros((m, m), dtype=np.float64)
            return p_a, p_b, (ca_raw if nco > 0 else None), (cb_raw if nco_b > 0 else None)

    if cfg.initial_guess == 1:
        natom = len(geom.iz)
        rem_s = np.array([_ATOMIC_EEC_SPD.get(int(z), (float(z), 0.0, 0.0))[0] for z in geom.iz], dtype=np.float64)
        rem_p = np.array([_ATOMIC_EEC_SPD.get(int(z), (float(z), 0.0, 0.0))[1] for z in geom.iz], dtype=np.float64)
        rem_d = np.array([_ATOMIC_EEC_SPD.get(int(z), (float(z), 0.0, 0.0))[2] for z in geom.iz], dtype=np.float64)

        ns0, np0, nd0 = ao_basis.nshell_by_l
        diag = np.zeros(m, dtype=np.float64)

        for i in range(ns0):
            at = int(ao_basis.func_atom[i])
            if rem_s[at] >= 2.0:
                diag[i] = 2.0
                rem_s[at] -= 2.0
            elif rem_s[at] > 0.0:
                diag[i] = 1.0
                rem_s[at] = 0.0

        for i in range(ns0, ns0 + np0, 3):
            at = int(ao_basis.func_atom[i])
            if rem_p[at] >= 6.0:
                diag[i : i + 3] = 2.0
                rem_p[at] -= 6.0
            elif rem_p[at] > 0.0:
                diag[i : i + 3] = rem_p[at] / 3.0
                rem_p[at] = 0.0

        for i in range(ns0 + np0, ns0 + np0 + nd0, 6):
            at = int(ao_basis.func_atom[i])
            if rem_d[at] >= 10.0:
                diag[i : i + 6] = 5.0 / 3.0
                rem_d[at] -= 10.0
            elif rem_d[at] > 0.0:
                diag[i : i + 6] = rem_d[at] / 6.0
                rem_d[at] = 0.0

        z_sum = float(np.sum(geom.iz[:natom]))
        if not cfg.open_shell:
            return np.diag(diag * (2.0 * nco / z_sum)), None, None, None
        return (
            np.diag(diag * (float(nco) / z_sum)),
            np.diag(diag * (float(nco_b) / z_sum)),
            None,
            None,
        )

    if cfg.initial_guess == 0 and (not has_ecp) and len(geom.iz) > 1 and not (cfg.open_shell and nco == nco_b):
        return build_sad_initial_density(cfg, geom, ao_basis, nco, nco_b)

    if cfg.initial_guess == 2:
        h_diag = np.diag(h_mat)
        f_guess = 0.5 * 1.75 * s_mat * (h_diag[:, None] + h_diag[None, :])
        f_guess[np.diag_indices(m)] = h_diag
    else:
        f_guess = h_mat

    if m < GPU_EIGH_M_CROSSOVER:
        f_on_np = x_mat_np.T @ (f_guess @ x_mat_np)
        _, c_on_np = diag_symmetric_cpu(f_on_np)
        c_ao_np = x_mat_np @ c_on_np
        signs = np.where(c_ao_np[0, :] < 0.0, -1.0, 1.0)
        c_ao_np = c_ao_np * signs[None, :]
    else:
        assert x_mat_j is not None
        n_occ_max = max(nco, nco_b) if cfg.open_shell else nco
        if n_occ_max > 0:
            c_ao_occ_j = initial_guess_gpu_f32(jnp.asarray(f_guess, dtype=jnp.float32), x_mat_j, n_occ_max)
            if not cfg.open_shell:
                p_tot_j = (
                    jnp.float32(2.0)
                    * jnp.matmul(
                        c_ao_occ_j.astype(jnp.float32),
                        c_ao_occ_j.astype(jnp.float32).T,
                        precision=jax.lax.Precision.HIGHEST,
                    )
                ).astype(jnp.float64)
                return np.asarray(p_tot_j, dtype=np.float64), None, math.sqrt(2.0) * np.asarray(c_ao_occ_j, dtype=np.float64), None
            ca_j = c_ao_occ_j[:, :nco].astype(jnp.float32)
            cb_j = c_ao_occ_j[:, :nco_b].astype(jnp.float32)
            pa_np = np.asarray(jnp.matmul(ca_j, ca_j.T, precision=jax.lax.Precision.HIGHEST), dtype=np.float64) if nco > 0 else np.zeros((m, m), dtype=np.float64)
            pb_np = np.asarray(jnp.matmul(cb_j, cb_j.T, precision=jax.lax.Precision.HIGHEST), dtype=np.float64) if nco_b > 0 else np.zeros((m, m), dtype=np.float64)
            return pa_np, pb_np, (np.asarray(c_ao_occ_j[:, :nco], dtype=np.float64) if nco > 0 else None), (np.asarray(c_ao_occ_j[:, :nco_b], dtype=np.float64) if nco_b > 0 else None)
        c_ao_np = np.zeros((m, 0), dtype=np.float64)

    if not cfg.open_shell:
        ca_raw = c_ao_np[:, :nco]
        p_tot = 2.0 * (ca_raw @ ca_raw.T) if nco > 0 else np.zeros((m, m), dtype=np.float64)
        ca_occ = (math.sqrt(2.0) * ca_raw) if nco > 0 else None
        return p_tot, None, ca_occ, None
    ca_raw = c_ao_np[:, :nco]
    cb_raw = c_ao_np[:, :nco_b]
    p_a = (ca_raw @ ca_raw.T) if nco > 0 else np.zeros((m, m), dtype=np.float64)
    p_b = (cb_raw @ cb_raw.T) if nco_b > 0 else np.zeros((m, m), dtype=np.float64)
    return p_a, p_b, (ca_raw if nco > 0 else None), (cb_raw if nco_b > 0 else None)
