"""Grimme DFT-D3(0) dispersion energy and analytical JAX gradients (`lioamber/dftd3/`).

Matches LIO's exact zero-damping PBE parameterization (`dftd3.f90`, `dftd3_2.f90`,
`dftd3_3.f90`, `dftd3_c6c8.f90`, `dftd3_read_params.f90`):
  - Two-body `E^(2)` (`s6 = 1.0`, `sr6 = 1.217`, `s8 = 0.722`) + three-body
    Axilrod-Teller-Muto `E^(3)` (`E_disp = -e2 + e3`).
  - Exact `param_c6.f90` (`32,385` reference pairs) and `param_r0.f90` (`4,465` R0 pairs)
    loaded and cached once per process from `$LIOHOME/lioamber/dftd3/`.
  - Analytical `jax.value_and_grad` nuclear gradient `+dE_disp/dR` (`O(N^3)` single-pass
    reverse-mode differentiation including `dC6/dCN`, replacing Fortran's `O(N^4)`
    `6*N_atoms` finite-difference loop).
"""

from __future__ import annotations

import os
from pathlib import Path
import re

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "compute_dftd3",
]


# Exact 94-element rescaled covalent radii in Bohr (`dftd3_read_params.f90:115-134`)
_RCOV_94 = np.array([
    0.80628308, 1.15903197, 3.02356173, 2.36845659, 1.94011865,
    1.88972601, 1.78894056, 1.58736983, 1.61256616, 1.68815527,
    3.52748848, 3.14954334, 2.84718717, 2.62041997, 2.77159820,
    2.57002732, 2.49443835, 2.41884923, 4.43455700, 3.88023730,
    3.35111422, 3.07395437, 3.04875805, 2.77159820, 2.69600923,
    2.62041997, 2.51963467, 2.49443835, 2.54483100, 2.74640188,
    2.82199085, 2.74640188, 2.89757982, 2.77159820, 2.87238349,
    2.94797246, 4.76210950, 4.20778980, 3.70386304, 3.50229216,
    3.32591790, 3.12434702, 2.89757982, 2.84718717, 2.84718717,
    2.72120556, 2.89757982, 3.09915070, 3.22513231, 3.17473967,
    3.17473967, 3.09915070, 3.32591790, 3.30072128, 5.26603625,
    4.43455700, 4.08180818, 3.70386304, 3.98102289, 3.95582657,
    3.93062995, 3.90543362, 3.80464833, 3.82984466, 3.80464833,
    3.77945201, 3.75425569, 3.75425569, 3.72905937, 3.85504098,
    3.67866672, 3.45189952, 3.30072128, 3.09915070, 2.97316878,
    2.92277614, 2.79679452, 2.82199085, 2.84718717, 3.32591790,
    3.27552496, 3.27552496, 3.42670319, 3.30072128, 3.47709584,
    3.57788113, 5.06446567, 4.56053862, 4.20778980, 3.98102289,
    3.82984466, 3.85504098, 3.88023730, 3.90543362,
], dtype=np.float64)

# Exact 94-element sqrt(Q_A) multipole ratios (`dftd3_read_params.f90:155-174`)
_R2R4_94 = np.array([
     2.00734898,  1.56637132,  5.01986934,  3.85379032,  3.64446594,
     3.10492822,  2.71175247,  2.59361680,  2.38825250,  2.21522516,
     6.58585536,  5.46295967,  5.65216669,  4.88284902,  4.29727576,
     4.04108902,  3.72932356,  3.44677275,  7.97762753,  7.07623947,
     6.60844053,  6.28791364,  6.07728703,  5.54643096,  5.80491167,
     5.58415602,  5.41374528,  5.28497229,  5.22592821,  5.09817141,
     6.12149689,  5.54083734,  5.06696878,  4.87005108,  4.59089647,
     4.31176304,  9.55461698,  8.67396077,  7.97210197,  7.43439917,
     6.58711862,  6.19536215,  6.01517290,  5.81623410,  5.65710424,
     5.52640661,  5.44263305,  5.58285373,  7.02081898,  6.46815523,
     5.98089120,  5.81686657,  5.53321815,  5.25477007, 11.02204549,
    10.15679528,  9.35167836,  9.06926079,  8.97241155,  8.90092807,
     8.85984840,  8.81736827,  8.79317710,  7.89969626,  8.80588454,
     8.42439218,  8.54289262,  8.47583370,  8.45090888,  8.47339339,
     7.83525634,  8.20702843,  7.70559063,  7.32755997,  7.03887381,
     6.68978720,  6.05450052,  5.88752022,  5.70661499,  5.78450695,
     7.79780729,  7.26443867,  6.78151984,  6.67883169,  6.39024318,
     6.09527958, 11.79156076, 11.10997644,  9.51377795,  8.67197068,
     8.77140725,  8.65402716,  8.53923501,  8.85024712,
], dtype=np.float64)

_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[dDeE][+-]?\d+)?")
_CACHED_TABLES: tuple[np.ndarray, np.ndarray] | None = None


def _find_dftd3_dir() -> Path:
    env_home = os.environ.get("LIOHOME")
    if env_home:
        cand = Path(env_home) / "lioamber" / "dftd3"
        if cand.is_dir():
            return cand
    repo_root = Path(__file__).resolve().parents[3]
    return repo_root / "lioamber" / "dftd3"


def _load_dftd3_tables() -> tuple[np.ndarray, np.ndarray]:
    """Parse and cache `(c6_table (94,94,5,5,3), r0_table (94,94))` from `lioamber/dftd3/`."""
    global _CACHED_TABLES
    if _CACHED_TABLES is not None:
        return _CACHED_TABLES

    d3_dir = _find_dftd3_dir()

    # 1. Parse `param_r0.f90` (`r0ab(1:4465)` inside `(/ ... /)`)
    r0_txt = (d3_dir / "param_r0.f90").read_text(encoding="utf-8")
    r0_clean = "\n".join(ln.split("!")[0] for ln in r0_txt.splitlines() if "r0ab" not in ln.split("=")[0])
    # Extract all array initializer bodies `(/ ... /)`
    arr_bodies = re.findall(r"\(/([\s\S]*?)/\)", r0_txt)
    r0_tokens: list[float] = []
    for body in arr_bodies:
        body_nc = "\n".join(ln.split("!")[0].replace("&", " ") for ln in body.splitlines())
        r0_tokens.extend(float(t.replace("D", "E").replace("d", "e")) for t in _FLOAT_RE.findall(body_nc))
    if len(r0_tokens) != 4465:
        raise RuntimeError(f"Expected 4465 r0ab entries in param_r0.f90, got {len(r0_tokens)}")

    r0_table = np.zeros((94, 94), dtype=np.float64)
    k = 0
    for iatom in range(94):
        for jatom in range(iatom + 1):
            val = r0_tokens[k] * 1.8897259493
            r0_table[iatom, jatom] = val
            r0_table[jatom, iatom] = val
            k += 1

    # 2. Parse `param_c6.f90` (`pars(1:161925)` in `(/ ... /)` blocks)
    c6_txt = (d3_dir / "param_c6.f90").read_text(encoding="utf-8")
    c6_bodies = re.findall(r"\(/([\s\S]*?)/\)", c6_txt)
    pars_list: list[float] = []
    for body in c6_bodies:
        body_nc = "\n".join(ln.split("!")[0].replace("&", " ").replace(",", " ") for ln in body.splitlines())
        pars_list.extend(
            np.fromstring(body_nc.replace("D", "E").replace("d", "e"), sep=" ", dtype=np.float64).tolist()
        )
    pars = np.asarray(pars_list, dtype=np.float64)
    if pars.size != 161925:
        raise RuntimeError(f"Expected 161925 pars entries in param_c6.f90, got {pars.size}")

    rows = pars.reshape((32385, 5))
    c6_vals = rows[:, 0]
    ia_raw = rows[:, 1].astype(np.int32)
    ja_raw = rows[:, 2].astype(np.int32)
    cni = (ia_raw // 100)       # 0..4
    cnj = (ja_raw // 100)       # 0..4
    za = (ia_raw % 100) - 1     # 0..93
    zb = (ja_raw % 100) - 1     # 0..93

    c6_table = np.zeros((94, 94, 5, 5, 3), dtype=np.float64)
    c6_table[za, zb, cni, cnj, 0] = c6_vals
    c6_table[za, zb, cni, cnj, 1] = rows[:, 3]
    c6_table[za, zb, cni, cnj, 2] = rows[:, 4]

    c6_table[zb, za, cnj, cni, 0] = c6_vals
    c6_table[zb, za, cnj, cni, 1] = rows[:, 4]
    c6_table[zb, za, cnj, cni, 2] = rows[:, 3]

    _CACHED_TABLES = (c6_table, r0_table)
    return _CACHED_TABLES


@jax.jit
def _dftd3_energy_kernel(
    rqm: jax.Array,       # (N, 3) float64
    r_cov: jax.Array,     # (N,) float64
    c8_coef: jax.Array,   # (N,) float64
    r0_ab: jax.Array,     # (N, N) float64
    c6_cn: jax.Array,     # (N, N, 5, 5, 3) float64
    iu: jax.Array,        # (P,) int32 i < j
    ju: jax.Array,        # (P,) int32
    it3: jax.Array,       # (T,) int32 i < j < k
    jt3: jax.Array,       # (T,) int32
    kt3: jax.Array,       # (T,) int32
) -> jax.Array:
    n = rqm.shape[0]
    diff = rqm[:, None, :] - rqm[None, :, :]
    dist2 = jnp.sum(diff * diff, axis=-1)
    eye_mask = jnp.eye(n, dtype=bool)
    dists = jnp.sqrt(jnp.where(eye_mask, 1.0, dist2))

    # Coordination numbers (`dftd3_c6c8.f90:60-79`)
    rc_sum = r_cov[:, None] + r_cov[None, :]
    cn_terms = 1.0 / (1.0 + jnp.exp(-16.0 * (rc_sum / dists - 1.0)))
    cn_terms = jnp.where(eye_mask, 0.0, cn_terms)
    atom_cn = jnp.sum(cn_terms, axis=1)

    # C6 and C8 Gaussian interpolation (`dftd3_c6c8.f90:18-56`)
    c6_ref = c6_cn[:, :, :, :, 0]
    cn_ref_i = c6_cn[:, :, :, :, 1]
    cn_ref_j = c6_cn[:, :, :, :, 2]
    valid = c6_ref > 0.0

    d_cni = atom_cn[:, None, None, None] - cn_ref_i
    d_cnj = atom_cn[None, :, None, None] - cn_ref_j
    lij_sq = d_cni * d_cni + d_cnj * d_cnj
    weights = jnp.where(valid, jnp.exp(-4.0 * lij_sq), 0.0)
    w_sum = jnp.sum(weights, axis=(2, 3))
    z_sum = jnp.sum(weights * c6_ref, axis=(2, 3))

    # Nearest-gridpoint fallback when `w_sum <= 1e-99`
    lij_masked = jnp.where(valid, lij_sq, 1.0e99)
    flat_min_idx = jnp.argmin(lij_masked.reshape((n, n, 25)), axis=-1)
    c6_flat = c6_ref.reshape((n, n, 25))
    c6_fallback = jnp.take_along_axis(c6_flat, flat_min_idx[:, :, None], axis=-1)[:, :, 0]

    c6_ab = jnp.where(w_sum > 1.0e-99, z_sum / jnp.maximum(w_sum, 1.0e-300), c6_fallback)
    c8_ab = 3.0 * c6_ab * (c8_coef[:, None] * c8_coef[None, :])

    # Two-body PBE dispersion (`s6 = 1.0, sr6 = 1.217, s8 = 0.722`)
    e_2 = jnp.asarray(0.0, dtype=jnp.float64)
    if iu.shape[0] > 0:
        d_ij = dists[iu, ju]
        r0_ij = r0_ab[iu, ju]
        c6_ij = c6_ab[iu, ju]
        c8_ij = c8_ab[iu, ju]

        f6 = 1.0 / (1.0 + 6.0 * ((1.217 * r0_ij / d_ij) ** 14))
        e_c6 = jnp.sum(1.0 * f6 * c6_ij / (d_ij ** 6))

        f8 = 1.0 + 6.0 * ((r0_ij / d_ij) ** 16)
        e_c8 = jnp.sum(0.722 * c8_ij / (f8 * (d_ij ** 8)))
        e_2 = e_c6 + e_c8

    # Three-body Axilrod-Teller-Muto dispersion (`dftd3_3.f90:2-39`)
    e_3 = jnp.asarray(0.0, dtype=jnp.float64)
    if it3.shape[0] > 0:
        d1 = dists[it3, jt3]
        d2 = dists[it3, kt3]
        d3 = dists[jt3, kt3]
        dist3 = d1 * d2 * d3

        r0_prod = r0_ab[it3, jt3] * r0_ab[it3, kt3] * r0_ab[jt3, kt3]
        ratio = r0_prod / dist3
        fd3 = 1.0 + 6.0 * (((4.0 / 3.0) * jnp.cbrt(ratio)) ** 16)
        c9 = jnp.sqrt(jnp.maximum(c6_ab[it3, jt3] * c6_ab[it3, kt3] * c6_ab[jt3, kt3], 0.0))
        coef = c9 / fd3

        dsq1 = d1 * d1
        dsq2 = d2 * d2
        dsq3 = d3 * d3
        td1 = dsq1 + dsq2 - dsq3
        td2 = dsq1 + dsq3 - dsq2
        td3 = dsq2 + dsq3 - dsq1
        ang = (1.0 + 0.375 * td1 * td2 * td3 / (dist3 * dist3)) / (dist3 * dist3 * dist3)
        e_3 = jnp.sum(coef * ang)

    return -e_2 + e_3


_dftd3_val_and_grad = jax.jit(jax.value_and_grad(_dftd3_energy_kernel, argnums=0))


def compute_dftd3(
    iz_orig: np.ndarray,
    rqm: np.ndarray,
    need_grad: bool = False,
) -> tuple[float, np.ndarray | None]:
    """Compute `(e_dftd3, grad_dftd3)` in Hartree and Hartree/Bohr (`+dE/dR`)."""
    n_atoms = len(iz_orig)
    if n_atoms < 2:
        return 0.0, (np.zeros_like(rqm) if need_grad else None)

    c6_table, r0_table = _load_dftd3_tables()
    z_idx = np.asarray(iz_orig, dtype=np.int32) - 1

    r_cov = np.where(z_idx >= 0, _RCOV_94[np.clip(z_idx, 0, 93)], 0.0)
    c8_coef = np.where(z_idx >= 0, _R2R4_94[np.clip(z_idx, 0, 93)], 0.0)

    valid_mask = (z_idx[:, None] >= 0) & (z_idx[None, :] >= 0)
    z_clip = np.clip(z_idx, 0, 93)
    r0_ab = np.where(valid_mask, r0_table[np.ix_(z_clip, z_clip)], 0.0)
    np.fill_diagonal(r0_ab, 0.0)
    c6_cn = np.where(valid_mask[:, :, None, None, None], c6_table[np.ix_(z_clip, z_clip)], 0.0)

    iu_np, ju_np = np.triu_indices(n_atoms, k=1)
    if n_atoms >= 3:
        grid_i, grid_j, grid_k = np.meshgrid(
            np.arange(n_atoms, dtype=np.int32),
            np.arange(n_atoms, dtype=np.int32),
            np.arange(n_atoms, dtype=np.int32),
            indexing="ij",
        )
        tmask = (grid_i < grid_j) & (grid_j < grid_k)
        it3_np, jt3_np, kt3_np = grid_i[tmask], grid_j[tmask], grid_k[tmask]
    else:
        it3_np = jt3_np = kt3_np = np.zeros((0,), dtype=np.int32)

    args_j = (
        jnp.asarray(rqm, dtype=jnp.float64),
        jnp.asarray(r_cov, dtype=jnp.float64),
        jnp.asarray(c8_coef, dtype=jnp.float64),
        jnp.asarray(r0_ab, dtype=jnp.float64),
        jnp.asarray(c6_cn, dtype=jnp.float64),
        jnp.asarray(iu_np, dtype=jnp.int32),
        jnp.asarray(ju_np, dtype=jnp.int32),
        jnp.asarray(it3_np, dtype=jnp.int32),
        jnp.asarray(jt3_np, dtype=jnp.int32),
        jnp.asarray(kt3_np, dtype=jnp.int32),
    )

    if not need_grad:
        e_val = _dftd3_energy_kernel(*args_j)
        return float(e_val), None

    e_val, g_val = _dftd3_val_and_grad(*args_j)
    return float(e_val), np.asarray(g_val, dtype=np.float64)
