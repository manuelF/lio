"""Movie density/geometry frame writer (`movieprint.f90`) and `.cube` generator (`cubegen.f90`)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.core.basis import BasisSetData
from lio_jax.core.constants import ANG_DEG, Z_TO_SYMBOL
from lio_jax.core.symmetry import unpack_lower_density

__all__ = [
    "MovieWriter",
    "write_density_cube",
]


@dataclass
class MovieWriter:
    """Stateful trajectory movie writer matching `lioamber/fileio/movieprint.f90`."""

    workdir: Path
    movie_nfreq: int = 0
    movie_name0: str = "liomovie"
    movie_count: int = 0

    def maybe_write(
        self,
        nstep: int,
        iz: np.ndarray,
        rqm_bohr: np.ndarray,
        rho_tot_ao: np.ndarray,
    ) -> None:
        """Write `<movie_name0>_nuXXXX.out` and `<movie_name0>_elXXXX.out` when `nstep % movie_nfreq == 0`."""
        if self.movie_nfreq <= 0 or (nstep % self.movie_nfreq) != 0:
            return

        frame = self.movie_count
        self.movie_count += 1
        nu_path = self.workdir / f"{self.movie_name0}_nu{frame:04d}.out"
        el_path = self.workdir / f"{self.movie_name0}_el{frame:04d}.out"

        # 1. Nuclear file (`movieaux.f90:2-18`: UPPERCASE symbol, recentered BOHR coords!)
        natom = len(iz)
        nu_lines = [f"  {natom:6d}", ""]
        for k in range(natom):
            sym = Z_TO_SYMBOL.get(int(iz[k]), "X").upper()
            nu_lines.append(
                f" {sym:<2s} {rqm_bohr[k, 0]:12.6f} {rqm_bohr[k, 1]:12.6f} {rqm_bohr[k, 2]:12.6f}"
            )
        nu_path.write_text("\n".join(nu_lines) + "\n", encoding="utf-8")

        # 2. Electronic density file (`restart_commons.f90:152-166`: M*M lines of `re  im`)
        rho_c = np.asarray(rho_tot_ao, dtype=np.complex128)
        flat = rho_c.reshape(-1)
        el_lines = [f"{v.real:14.7E}  {v.imag:14.7E}" for v in flat]
        el_path.write_text("\n".join(el_lines) + "\n", encoding="utf-8")


@jax.jit
def _eval_cube_chunk_gpu(
    pts: jax.Array,           # (P, 3)
    p_true: jax.Array,        # (M, M) true symmetric AO density
    s_ctr: jax.Array, s_exp: jax.Array, s_cof: jax.Array, s_mask: jax.Array,
    p_ctr: jax.Array, p_exp: jax.Array, p_cof: jax.Array, p_mask: jax.Array,
    d_ctr: jax.Array, d_exp: jax.Array, d_cof: jax.Array, d_mask: jax.Array,
) -> jax.Array:
    """Evaluate electron density `rho(p)` on `P` voxel points matching `cubegen.f90:986-1089`."""
    p_len = pts.shape[0]
    phi_parts = []

    def _radial_cut10(ctr: jax.Array, exps: jax.Array, cofs: jax.Array, valid_prim: jax.Array):
        v = pts[:, None, :] - ctr[None, :, :]
        d2 = jnp.sum(v * v, axis=-1)
        expon = d2[:, :, None] * exps[None, :, :]
        keep = valid_prim[None, :, :] & (expon < 10.0)
        safe_e = jnp.minimum(expon, 50.0)
        t = jnp.sum(jnp.where(keep, cofs[None, :, :] * jnp.exp(-safe_e), 0.0), axis=-1)
        return v, t

    if s_ctr.shape[0] > 0:
        _, ts = _radial_cut10(s_ctr, s_exp, s_cof, s_mask)
        phi_parts.append(ts)

    if p_ctr.shape[0] > 0:
        vp, tp = _radial_cut10(p_ctr, p_exp, p_cof, p_mask)
        phi_p = (vp * tp[:, :, None]).reshape(p_len, p_ctr.shape[0] * 3)
        phi_parts.append(phi_p)

    if d_ctr.shape[0] > 0:
        vd, td = _radial_cut10(d_ctr, d_exp, d_cof, d_mask)
        vx, vy, vz = vd[..., 0], vd[..., 1], vd[..., 2]
        # Note `cubegen.f90:1055-1062` does NOT apply 1/sqrt(3) to axial d in `evaluate_basis`
        phi_d = jnp.stack(
            [td * vx * vx, td * vx * vy, td * vy * vy, td * vx * vz, td * vy * vz, td * vz * vz],
            axis=-1,
        ).reshape(p_len, d_ctr.shape[0] * 6)
        phi_parts.append(phi_d)

    phi = jnp.concatenate(phi_parts, axis=-1) if phi_parts else jnp.zeros((p_len, 0), dtype=jnp.float64)
    v0 = jnp.matmul(phi, p_true, precision=jax.lax.Precision.HIGHEST)
    return jnp.sum(phi * v0, axis=-1)


def write_density_cube(
    path: str | Path,
    ao_basis: BasisSetData,
    iz: np.ndarray,
    rqm_bohr: np.ndarray,
    p_packed: np.ndarray,
    cube_res: int = 40,
) -> None:
    """Generate Gaussian `.cube` electron density file matching `cubegen.f90:79-278`."""
    natom = len(iz)
    m = ao_basis.num_functions
    p_true = unpack_lower_density(p_packed, m)

    # Per-element minimum primitive exponent (`cubegen.f90:110-132`)
    elem_min_exp: dict[int, float] = {}
    for sh_idx in range(ao_basis.num_shells):
        at = int(ao_basis.shell_atom[sh_idx])
        z_val = int(iz[at])
        nprim = int(ao_basis.shell_nprim[sh_idx])
        min_a = float(np.min(ao_basis.shell_exps[sh_idx, :nprim]))
        if z_val not in elem_min_exp or min_a < elem_min_exp[z_val]:
            elem_min_exp[z_val] = min_a

    rmax_at = np.array([2.0 * math.sqrt(1.0 / elem_min_exp[int(z)]) for z in iz], dtype=np.float64)
    origin = np.min(rqm_bohr - rmax_at[:, None], axis=0)
    upper = np.max(rqm_bohr + rmax_at[:, None], axis=0)
    span = upper - origin
    vox_dim = float(np.max(span)) / float(max(1, cube_res))
    nvox = np.maximum(1, np.ceil(span / vox_dim).astype(np.int32))
    nx, ny, nz = int(nvox[0]), int(nvox[1]), int(nvox[2])

    sh_centers = rqm_bohr[ao_basis.shell_atom]

    def _pack_l(lv: int):
        idx = np.where(ao_basis.shell_l == lv)[0]
        k_max = ao_basis.shell_exps.shape[1]
        if len(idx) == 0:
            return (
                jnp.zeros((0, 3), dtype=jnp.float64),
                jnp.zeros((0, k_max), dtype=jnp.float64),
                jnp.zeros((0, k_max), dtype=jnp.float64),
                jnp.zeros((0, k_max), dtype=bool),
            )
        nprims = ao_basis.shell_nprim[idx]
        mask = np.arange(k_max)[None, :] < nprims[:, None]
        return (
            jnp.asarray(sh_centers[idx], dtype=jnp.float64),
            jnp.asarray(ao_basis.shell_exps[idx], dtype=jnp.float64),
            jnp.asarray(ao_basis.shell_coefs[idx], dtype=jnp.float64),
            jnp.asarray(mask, dtype=bool),
        )

    s_args = _pack_l(0)
    p_args = _pack_l(1)
    d_args = _pack_l(2)
    p_true_j = jnp.asarray(p_true, dtype=jnp.float64)

    xs = origin[0] + np.arange(nx, dtype=np.float64) * vox_dim
    ys = origin[1] + np.arange(ny, dtype=np.float64) * vox_dim
    zs = origin[2] + np.arange(nz, dtype=np.float64) * vox_dim
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    all_voxels = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    n_tot = len(all_voxels)

    chunk = 16384
    dens_vals = np.empty(n_tot, dtype=np.float64)
    for start in range(0, n_tot, chunk):
        end = min(start + chunk, n_tot)
        cur = end - start
        if cur < chunk:
            pts_pad = np.pad(all_voxels[start:end], ((0, chunk - cur), (0, 0)), mode="edge")
            out_blk = np.asarray(_eval_cube_chunk_gpu(jnp.asarray(pts_pad), p_true_j, *s_args, *p_args, *d_args))
            dens_vals[start:end] = out_blk[:cur]
        else:
            dens_vals[start:end] = np.asarray(
                _eval_cube_chunk_gpu(jnp.asarray(all_voxels[start:end]), p_true_j, *s_args, *p_args, *d_args)
            )

    lines = [
        " LIO CUBE FILE",
        " CUBE FORMAT FILE FOR ELECTRON DENSITY",
        f"{natom:5d}{origin[0]:12.6f}{origin[1]:12.6f}{origin[2]:12.6f}",
        f"{nx:5d}{vox_dim:12.6f}{0.0:12.6f}{0.0:12.6f}",
        f"{ny:5d}{0.0:12.6f}{vox_dim:12.6f}{0.0:12.6f}",
        f"{nz:5d}{0.0:12.6f}{0.0:12.6f}{vox_dim:12.6f}",
    ]
    for k in range(natom):
        lines.append(
            f"{int(iz[k]):5d}{0.0:12.6f}{rqm_bohr[k, 0]:12.6f}{rqm_bohr[k, 1]:12.6f}{rqm_bohr[k, 2]:12.6f}"
        )

    for r0 in range(0, n_tot, 6):
        row_vals = dens_vals[r0 : min(r0 + 6, n_tot)]
        lines.append("".join(f"{v:13.5E}" for v in row_vals))

    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
