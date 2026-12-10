"""One-electron Cartesian Gaussian integrals (S, T, V_nuc, V_mm, dipole) and CUDA pair builders.

Implements McMurchie-Davidson overlap, kinetic energy, nuclear attraction,
QM/MM point-charge potential (with optional FMM near/far splitting), electric
dipole moment matrices, and flat CUDA screened AO/auxiliary shell-pair builders.
"""

from __future__ import annotations

from typing import NotRequired, TypedDict

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.backends import cuda_ffi
from lio_jax.core.basis import BasisSetData
from lio_jax.core.constants import ANG_DEG, CARTESIAN_POWERS, PI, PI32
from lio_jax.core.symmetry import pack_lower_operator
from lio_jax.core.timers import HierarchicalTimer
import lio_jax.integrals.fmm_mm as fmm_mm
from lio_jax.integrals.hermite import (
    TUV_INDEX_L4,
    hermite_e_1d_np,
    hermite_r_3d_np,
)
from lio_jax.integrals.point_charges import (
    sum_point_charges_hermite_batched as _sum_point_charges_hermite_batched,
)
from lio_jax.integrals.shell_pairs import (
    comp_axial_scales as _comp_axial_scales,
)
from lio_jax.integrals.shell_pairs import (
    expand_shell_pair_primitives as _expand_shell_pair_primitives,
)
from lio_jax.integrals.shell_pairs import (
    scatter_shell_blocks_to_matrix as _scatter_shell_blocks_to_matrix,
)
from lio_jax.integrals.shell_pairs import (
    shell_prims_by_l as _shell_prims_by_l,
)

__all__ = [
    "build_aux_shell_blocks_cuda",
    "build_screened_ao_pairs_cuda",
    "compute_dipole_integrals",
    "compute_nuclear_repulsion",
    "compute_one_electron_integrals",
]


def compute_nuclear_repulsion(
    iz: np.ndarray,
    rqm: np.ndarray,
    rmm: np.ndarray | None = None,
    pc_mm: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute QM nuclear-nuclear and QM-MM nuclear repulsion energies.

    Args:
        iz: QM atomic numbers ``(natom,)`` (``int32``).
        rqm: QM Cartesian coordinates ``(natom, 3)`` in Bohr (``float64``).
        rmm: Optional MM point-charge coordinates ``(nsol, 3)`` in Bohr.
        pc_mm: Optional MM partial charges ``(nsol,)`` in elementary charge ``e``.

    Returns:
        Tuple ``(e_nuc, e_ns)`` in Hartree (``float``).
    """
    natom = len(iz)
    if natom <= 1:
        enuc = 0.0
    else:
        diff = rqm[:, None, :] - rqm[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        iu, ju = np.triu_indices(natom, k=1)
        enuc = float(np.sum((iz[iu].astype(np.float64) * iz[ju].astype(np.float64)) / dist[iu, ju]))

    ens = 0.0
    if rmm is not None and pc_mm is not None and len(pc_mm) > 0:
        mm_chunk = 4096
        for m0 in range(0, len(pc_mm), mm_chunk):
            m1 = min(m0 + mm_chunk, len(pc_mm))
            diff_mm = rqm[:, None, :] - rmm[None, m0:m1, :]
            dist_mm = np.linalg.norm(diff_mm, axis=-1)
            ens += float(np.sum((iz[:, None].astype(np.float64) * pc_mm[None, m0:m1]) / dist_mm))

    return enuc, ens


class _OneElectronBatch(TypedDict):
    """Per-angular-momentum-pair batch of Hermite expansion tables for V_nuc / V_mm."""

    n: int
    keep: NotRequired[np.ndarray]
    l_a: int
    l_b: int
    deg_a: int
    deg_b: int
    same_l: bool
    num_sp: int
    sp_k: np.ndarray
    ex: dict[tuple[int, int, int], np.ndarray]
    ey: dict[tuple[int, int, int], np.ndarray]
    ez: dict[tuple[int, int, int], np.ndarray]
    pref_v: np.ndarray
    scales_a: tuple[float, ...]
    scales_b: tuple[float, ...]
    fa_starts: np.ndarray
    fb_starts: np.ndarray


def compute_one_electron_integrals(
    ao_basis: BasisSetData,
    iz: np.ndarray,
    rqm: np.ndarray,
    rmm: np.ndarray | None = None,
    pc_mm: np.ndarray | None = None,
    rmax: float = 16.0,
    normalize: bool = True,
    timer: HierarchicalTimer | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute AO overlap ``S`` and packed lower-triangle 1e core Hamiltonians.

    Uses native CUDA ``LioEval1eF64`` (with L=8 FMM far-field splitting for
    large MM environments) when ``M >= 128`` and ``max_l <= 2``, falling back
    to vectorized CPU/GPU McMurchie-Davidson Hermite evaluation otherwise.

    Args:
        ao_basis: Contracted Cartesian AO basis metadata (``M`` functions).
        iz: QM atomic numbers ``(natom,)``.
        rqm: QM Cartesian coordinates ``(natom, 3)`` in Bohr.
        rmm: Optional MM coordinates ``(nsol, 3)`` in Bohr.
        pc_mm: Optional MM partial charges ``(nsol,)`` in elementary charge ``e``.
        rmax: Gaussian pair exponential screening threshold ``mu * d^2 < rmax``.
        normalize: Apply LIO Cartesian axial normalization (``1/sqrt(3)`` for ``d_xy``).
        timer: Optional hierarchical profiler.

    Returns:
        Tuple ``(s_mat, h_gas_packed, h_tot_packed)`` in atomic units (Hartree):
          - ``s_mat``: Symmetric overlap ``(M, M)``, ``float64``.
          - ``h_gas_packed``: Packed lower-triangle ``T + V_nuc`` ``(MM,)``, ``float64``.
          - ``h_tot_packed``: Packed lower-triangle ``T + V_nuc + V_mm`` ``(MM,)``, ``float64``.
            Packing follows ``core.symmetry.pack_lower_operator`` (no 2x factor).
    """
    if timer is not None:
        timer.start("1-e Fock")
    m = ao_basis.num_functions
    has_mm = rmm is not None and pc_mm is not None and len(pc_mm) > 0
    if m >= 128 and ao_basis.max_l <= 2:
        if cuda_ffi.cuda_ffi_available():
            mm = (m * (m + 1)) // 2
            # rmax=45.0 matches k_frc_ao_st_vnuc (exp(-45) ~ 2.9e-20 < FP64 eps)
            # so 1e energy and nuclear gradient pair screening stay variationally consistent.
            ao_pairs = build_screened_ao_pairs_cuda(ao_basis, rqm, rmax=45.0)
            rqm_j = jnp.asarray(np.ascontiguousarray(rqm, dtype=np.float64), dtype=jnp.float64)
            iz_j = jnp.asarray(np.ascontiguousarray(iz, dtype=np.float64), dtype=jnp.float64)
            fmm_part = None
            if has_mm:
                assert rmm is not None and pc_mm is not None
                fmm_part = fmm_mm.build_mm_fmm_partition(
                    rqm, rmm, pc_mm, ao_pairs[0], ao_pairs[1], ao_pairs[7], ao_pairs[8],
                    atmin=ao_basis.atmin,
                )
                if fmm_part is not None:
                    rmm_j = jnp.asarray(fmm_part.rmm_near, dtype=jnp.float64)
                    qmm_j = jnp.asarray(fmm_part.qmm_near, dtype=jnp.float64)
                else:
                    rmm_j = jnp.asarray(np.ascontiguousarray(rmm, dtype=np.float64), dtype=jnp.float64)
                    qmm_j = jnp.asarray(np.ascontiguousarray(pc_mm, dtype=np.float64), dtype=jnp.float64)
            else:
                rmm_j = jnp.zeros((0, 3), dtype=jnp.float64)
                qmm_j = jnp.zeros((0,), dtype=jnp.float64)
            s_j, hg_j, ht_j = cuda_ffi.eval_1e_cuda(
                rqm_j, iz_j, rmm_j, qmm_j, *ao_pairs, m_funcs=m, mm=mm, normalize=normalize, rmax=rmax
            )
            if fmm_part is not None:
                ht_far_j = cuda_ffi.eval_vmm_fmm_far_cuda(
                    rqm_j,
                    jnp.asarray(fmm_part.rmm_far, dtype=jnp.float64),
                    jnp.asarray(fmm_part.qmm_far, dtype=jnp.float64),
                    fmm_part.cell_centers_j,
                    fmm_part.grid_to_cell_j,
                    *ao_pairs,
                    m_funcs=m,
                    mm=mm,
                    normalize=normalize,
                    rmax=rmax,
                    qmin=fmm_part.qmin,
                    inv_h=fmm_part.inv_h,
                    grid_shape=fmm_part.grid_shape,
                )
                ht_j = ht_j + ht_far_j
            s_np, hg_np, ht_np = (np.asarray(x, dtype=np.float64) for x in jax.device_get((s_j, hg_j, ht_j)))
            if timer is not None:
                timer.pause("1-e Fock")
            return s_np, hg_np, ht_np

    s_mat = np.zeros((m, m), dtype=np.float64)
    h_gas = np.zeros((m, m), dtype=np.float64)
    v_mm_mat = np.zeros((m, m), dtype=np.float64)

    z_f64 = iz.astype(np.float64)
    grps = _shell_prims_by_l(ao_basis, rqm)

    nuc_batches: list[_OneElectronBatch] = []
    nuc_pos_parts: list[np.ndarray] = []
    nuc_exp_parts: list[np.ndarray] = []
    mm_batches: list[_OneElectronBatch] = []
    mm_pos_parts: list[np.ndarray] = []
    mm_exp_parts: list[np.ndarray] = []

    def _sum_charges_hi_np(l_ab: int, pos_p: np.ndarray, exp_p: np.ndarray, r_chg: np.ndarray, q_chg: np.ndarray) -> dict[tuple[int, int, int], np.ndarray]:
        tuv_hi = tuple(
            (t, u, tot - t - u) for tot in range(l_ab + 1) for t in range(tot + 1) for u in range(tot - t + 1)
        )
        out_r = {k: np.zeros(len(exp_p), dtype=np.float64) for k in tuv_hi}
        for c0 in range(0, len(q_chg), 128):
            c1 = min(c0 + 128, len(q_chg))
            rx = pos_p[:, None, 0] - r_chg[None, c0:c1, 0]
            ry = pos_p[:, None, 1] - r_chg[None, c0:c1, 1]
            rz = pos_p[:, None, 2] - r_chg[None, c0:c1, 2]
            r_tab = hermite_r_3d_np(l_ab, exp_p[:, None], rx, ry, rz)
            qc = -q_chg[c0:c1]
            for k in tuv_hi:
                out_r[k] += r_tab[k] @ qc
        return out_r

    for l_a in range(ao_basis.max_l + 1):
        for l_b in range(l_a + 1):
            ga, gb = grps[l_a], grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(ga, gb, same_l)
            num_sp = len(sh_a)
            if len(pa_idx) == 0:
                continue

            ra_all = ga["prim_pos"][pa_idx]
            rb_all = gb["prim_pos"][pb_idx]
            al_all = ga["prim_exp"][pa_idx]
            be_all = gb["prim_exp"][pb_idx]
            p_all = al_all + be_all
            inv_p_all = 1.0 / p_all
            mu_d2_all = (al_all * be_all * inv_p_all) * np.sum((ra_all - rb_all) ** 2, axis=-1)
            keep_45 = np.where(mu_d2_all < 45.0)[0]
            num_prims = len(keep_45)
            if num_prims == 0:
                continue

            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            ra = ra_all[keep_45]
            rb = rb_all[keep_45]
            al = al_all[keep_45]
            be = be_all[keep_45]
            ca = ga["prim_coef"][pa_idx[keep_45]]
            cb = gb["prim_coef"][pb_idx[keep_45]]
            sp_k = sp_id[keep_45]

            p = p_all[keep_45]
            inv_p = inv_p_all[keep_45]
            inv_2p = 0.5 * inv_p
            mu_d2 = mu_d2_all[keep_45]
            kab = np.exp(-mu_d2)
            p_pos = (al[:, None] * ra + be[:, None] * rb) * inv_p[:, None]

            ex = hermite_e_1d_np(l_a, l_b + 2, p_pos[:, 0] - ra[:, 0], p_pos[:, 0] - rb[:, 0], inv_2p)
            ey = hermite_e_1d_np(l_a, l_b + 2, p_pos[:, 1] - ra[:, 1], p_pos[:, 1] - rb[:, 1], inv_2p)
            ez = hermite_e_1d_np(l_a, l_b + 2, p_pos[:, 2] - ra[:, 2], p_pos[:, 2] - rb[:, 2], inv_2p)

            pref_st = ca * cb * kab * (PI32 / (p * np.sqrt(p)))
            pref_v = ca * cb * kab * (2.0 * PI * inv_p)
            scales_a = _comp_axial_scales(l_a, normalize)
            scales_b = _comp_axial_scales(l_b, normalize)
            zeros = np.zeros_like(p)

            s_prim = np.empty((num_prims, deg_a, deg_b), dtype=np.float64)
            t_prim = np.empty((num_prims, deg_a, deg_b), dtype=np.float64)
            for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[idx_a]
                for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    w = pref_st * (sa * scales_b[idx_b])
                    sx = ex.get((ix, jx, 0), zeros)
                    sy = ey.get((iy, jy, 0), zeros)
                    sz = ez.get((iz_p, jz, 0), zeros)
                    s_prim[:, idx_a, idx_b] = w * sx * sy * sz

                    sx_p2 = ex.get((ix, jx + 2, 0), zeros)
                    sy_p2 = ey.get((iy, jy + 2, 0), zeros)
                    sz_p2 = ez.get((iz_p, jz + 2, 0), zeros)
                    sx_m2 = ex.get((ix, jx - 2, 0), zeros) if jx >= 2 else zeros
                    sy_m2 = ey.get((iy, jy - 2, 0), zeros) if jy >= 2 else zeros
                    sz_m2 = ez.get((iz_p, jz - 2, 0), zeros) if jz >= 2 else zeros

                    tx = be * float(2 * jx + 1) * sx - 2.0 * (be * be) * sx_p2 - 0.5 * float(jx * (jx - 1)) * sx_m2
                    ty = be * float(2 * jy + 1) * sy - 2.0 * (be * be) * sy_p2 - 0.5 * float(jy * (jy - 1)) * sy_m2
                    tz = be * float(2 * jz + 1) * sz - 2.0 * (be * be) * sz_p2 - 0.5 * float(jz * (jz - 1)) * sz_m2
                    t_prim[:, idx_a, idx_b] = w * (tx * sy * sz + sx * ty * sz + sx * sy * tz)

            s_sp = np.zeros((num_sp, deg_a, deg_b), dtype=np.float64)
            np.add.at(s_sp, sp_k, s_prim)
            h_sp = np.zeros((num_sp, deg_a, deg_b), dtype=np.float64)
            np.add.at(h_sp, sp_k, t_prim)

            fa_starts = ga["shell_func_start"][sh_a]
            fb_starts = gb["shell_func_start"][sh_b]
            _scatter_shell_blocks_to_matrix(s_mat, s_sp, fa_starts, fb_starts, deg_a, deg_b, same_l)
            _scatter_shell_blocks_to_matrix(h_gas, h_sp, fa_starts, fb_starts, deg_a, deg_b, same_l)

            if l_a + l_b <= 4:
                nuc_pos_parts.append(p_pos)
                nuc_exp_parts.append(p)
                nuc_batches.append({
                    "n": num_prims, "l_a": l_a, "l_b": l_b, "deg_a": deg_a, "deg_b": deg_b,
                    "same_l": same_l, "num_sp": num_sp, "sp_k": sp_k, "ex": ex, "ey": ey, "ez": ez,
                    "pref_v": pref_v, "scales_a": scales_a, "scales_b": scales_b,
                    "fa_starts": fa_starts, "fb_starts": fb_starts,
                })

                if has_mm:
                    keep_mm = np.where(mu_d2 < rmax)[0]
                    if len(keep_mm) > 0:
                        mm_pos_parts.append(p_pos[keep_mm])
                        mm_exp_parts.append(p[keep_mm])
                        mm_batches.append({
                            "n": len(keep_mm), "keep": keep_mm, "l_a": l_a, "l_b": l_b,
                            "deg_a": deg_a, "deg_b": deg_b, "same_l": same_l, "num_sp": num_sp,
                            "sp_k": sp_k[keep_mm], "ex": ex, "ey": ey, "ez": ez,
                            "pref_v": pref_v[keep_mm], "scales_a": scales_a, "scales_b": scales_b,
                            "fa_starts": fa_starts, "fb_starts": fb_starts,
                        })
            else:
                r_hi_nuc = _sum_charges_hi_np(l_a + l_b, p_pos, p, rqm, z_f64)
                v_prim_hi = np.zeros((num_prims, deg_a, deg_b), dtype=np.float64)
                for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                    sa = scales_a[idx_a]
                    for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                        acc = np.zeros(num_prims, dtype=np.float64)
                        for t in range(ix + jx + 1):
                            ext = ex.get((ix, jx, t))
                            if ext is None:
                                continue
                            for u in range(iy + jy + 1):
                                eyu = ey.get((iy, jy, u))
                                if eyu is None:
                                    continue
                                exy = ext * eyu
                                for v in range(iz_p + jz + 1):
                                    ezv = ez.get((iz_p, jz, v))
                                    if ezv is None:
                                        continue
                                    acc += exy * ezv * r_hi_nuc[(t, u, v)]
                        v_prim_hi[:, idx_a, idx_b] = pref_v * (sa * scales_b[idx_b]) * acc
                v_sp_hi = np.zeros((num_sp, deg_a, deg_b), dtype=np.float64)
                np.add.at(v_sp_hi, sp_k, v_prim_hi)
                v_mat_hi = np.zeros((m, m), dtype=np.float64)
                _scatter_shell_blocks_to_matrix(v_mat_hi, v_sp_hi, fa_starts, fb_starts, deg_a, deg_b, same_l)
                h_gas += v_mat_hi

                if has_mm:
                    assert rmm is not None and pc_mm is not None
                    keep_mm = np.where(mu_d2 < rmax)[0]
                    if len(keep_mm) > 0:
                        r_hi_mm = _sum_charges_hi_np(l_a + l_b, p_pos[keep_mm], p[keep_mm], rmm, pc_mm)
                        vmm_hi = np.zeros((len(keep_mm), deg_a, deg_b), dtype=np.float64)
                        for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                            sa = scales_a[idx_a]
                            for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                                acc_m = np.zeros(len(keep_mm), dtype=np.float64)
                                for t in range(ix + jx + 1):
                                    ext = ex.get((ix, jx, t))
                                    if ext is None:
                                        continue
                                    ext_k = ext[keep_mm]
                                    for u in range(iy + jy + 1):
                                        eyu = ey.get((iy, jy, u))
                                        if eyu is None:
                                            continue
                                        exy_k = ext_k * eyu[keep_mm]
                                        for v in range(iz_p + jz + 1):
                                            ezv = ez.get((iz_p, jz, v))
                                            if ezv is None:
                                                continue
                                            acc_m += exy_k * ezv[keep_mm] * r_hi_mm[(t, u, v)]
                                vmm_hi[:, idx_a, idx_b] = pref_v[keep_mm] * (sa * scales_b[idx_b]) * acc_m
                        vmm_sp_hi = np.zeros((num_sp, deg_a, deg_b), dtype=np.float64)
                        np.add.at(vmm_sp_hi, sp_k[keep_mm], vmm_hi)
                        _scatter_shell_blocks_to_matrix(v_mm_mat, vmm_sp_hi, fa_starts, fb_starts, deg_a, deg_b, same_l)

    # Batched QM nuclear attraction across all (l_a, l_b) -> ONE GPU/CPU Hermite call
    if nuc_exp_parts:
        if timer is not None:
            timer.start("Nuclear attraction")
        nuc_lab = np.concatenate([np.full(b["n"], b["l_a"] + b["l_b"], dtype=np.int32) for b in nuc_batches])
        r_nuc_all = _sum_point_charges_hermite_batched(
            np.concatenate(nuc_pos_parts, axis=0), np.concatenate(nuc_exp_parts, axis=0), rqm, z_f64,
            l_ab_np=nuc_lab,
            exact_fp64=True,
        )
        off = 0
        for b in nuc_batches:
            n_b = b["n"]
            r_nuc_35 = r_nuc_all[off : off + n_b]
            off += n_b
            l_a, l_b, deg_a, deg_b = b["l_a"], b["l_b"], b["deg_a"], b["deg_b"]
            ex, ey, ez = b["ex"], b["ey"], b["ez"]
            scales_a, scales_b, pref_v = b["scales_a"], b["scales_b"], b["pref_v"]
            v_prim = np.zeros((n_b, deg_a, deg_b), dtype=np.float64)
            for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[idx_a]
                for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    acc = np.zeros(n_b, dtype=np.float64)
                    for t in range(ix + jx + 1):
                        ext = ex.get((ix, jx, t))
                        if ext is None:
                            continue
                        for u in range(iy + jy + 1):
                            eyu = ey.get((iy, jy, u))
                            if eyu is None:
                                continue
                            exy = ext * eyu
                            for v in range(iz_p + jz + 1):
                                ezv = ez.get((iz_p, jz, v))
                                if ezv is None:
                                    continue
                                acc += exy * ezv * r_nuc_35[:, TUV_INDEX_L4[(t, u, v)]]
                    v_prim[:, idx_a, idx_b] = pref_v * (sa * scales_b[idx_b]) * acc
            v_sp = np.zeros((b["num_sp"], deg_a, deg_b), dtype=np.float64)
            np.add.at(v_sp, b["sp_k"], v_prim)
            v_mat_blk = np.zeros((m, m), dtype=np.float64)
            _scatter_shell_blocks_to_matrix(v_mat_blk, v_sp, b["fa_starts"], b["fb_starts"], deg_a, deg_b, b["same_l"])
            h_gas += v_mat_blk
        if timer is not None:
            timer.pause("Nuclear attraction")

    # Batched QM/MM point-charge attraction across all (l_a, l_b) -> ONE GPU/CPU Hermite call
    if has_mm and mm_exp_parts:
        assert rmm is not None and pc_mm is not None
        if timer is not None:
            timer.start("QM/MM")
        mm_lab = np.concatenate([np.full(b["n"], b["l_a"] + b["l_b"], dtype=np.int32) for b in mm_batches])
        r_mm_all = _sum_point_charges_hermite_batched(
            np.concatenate(mm_pos_parts, axis=0), np.concatenate(mm_exp_parts, axis=0), rmm, pc_mm,
            l_ab_np=mm_lab,
        )
        off = 0
        for b in mm_batches:
            n_b = b["n"]
            keep = b["keep"]
            r_mm_35 = r_mm_all[off : off + n_b]
            off += n_b
            l_a, l_b, deg_a, deg_b = b["l_a"], b["l_b"], b["deg_a"], b["deg_b"]
            ex, ey, ez = b["ex"], b["ey"], b["ez"]
            scales_a, scales_b, pref_v = b["scales_a"], b["scales_b"], b["pref_v"]
            vmm_prim = np.zeros((n_b, deg_a, deg_b), dtype=np.float64)
            for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[idx_a]
                for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    acc_m = np.zeros(n_b, dtype=np.float64)
                    for t in range(ix + jx + 1):
                        ext = ex.get((ix, jx, t))
                        if ext is None:
                            continue
                        ext_k = ext[keep]
                        for u in range(iy + jy + 1):
                            eyu = ey.get((iy, jy, u))
                            if eyu is None:
                                continue
                            exy_k = ext_k * eyu[keep]
                            for v in range(iz_p + jz + 1):
                                ezv = ez.get((iz_p, jz, v))
                                if ezv is None:
                                    continue
                                acc_m += exy_k * ezv[keep] * r_mm_35[:, TUV_INDEX_L4[(t, u, v)]]
                    vmm_prim[:, idx_a, idx_b] = pref_v * (sa * scales_b[idx_b]) * acc_m
            vmm_sp = np.zeros((b["num_sp"], deg_a, deg_b), dtype=np.float64)
            np.add.at(vmm_sp, b["sp_k"], vmm_prim)
            _scatter_shell_blocks_to_matrix(v_mm_mat, vmm_sp, b["fa_starts"], b["fb_starts"], deg_a, deg_b, b["same_l"])
        if timer is not None:
            timer.pause("QM/MM")

    h_gas_packed = pack_lower_operator(h_gas)
    h_tot_packed = pack_lower_operator(h_gas + v_mm_mat) if has_mm else h_gas_packed.copy()
    if timer is not None:
        timer.pause("1-e Fock")
    return s_mat, h_gas_packed, h_tot_packed


def compute_dipole_integrals(
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate AO Cartesian dipole operator integrals ``<mu | r | nu>`` on CPU.

    Args:
        ao_basis: Contracted Cartesian AO basis (``M`` functions).
        rqm: QM coordinates ``(natom, 3)`` in Bohr.
        normalize: Apply LIO Cartesian axial normalization.

    Returns:
        Tuple ``(dip_dense, dip_packed)`` in Bohr (``float64``):
          - ``dip_dense``: Shape ``(3, M, M)`` symmetric per Cartesian axis.
          - ``dip_packed``: Shape ``(3, MM)`` lower-triangle packed (for direct
            dot product with ``pack_lower_density`` where off-diagonals carry 2x).
    """
    m = ao_basis.num_functions
    dip_dense = np.zeros((3, m, m), dtype=np.float64)
    grps = _shell_prims_by_l(ao_basis, rqm)

    for l_a in range(ao_basis.max_l + 1):
        for l_b in range(l_a + 1):
            ga, gb = grps[l_a], grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(ga, gb, same_l)
            num_sp = len(sh_a)
            num_prims = len(pa_idx)
            if num_prims == 0:
                continue

            deg_a, deg_b = ANG_DEG[l_a], ANG_DEG[l_b]
            ra = ga["prim_pos"][pa_idx]
            rb = gb["prim_pos"][pb_idx]
            al = ga["prim_exp"][pa_idx]
            be = gb["prim_exp"][pb_idx]
            ca = ga["prim_coef"][pa_idx]
            cb = gb["prim_coef"][pb_idx]

            p = al + be
            inv_p = 1.0 / p
            inv_2p = 0.5 * inv_p
            mu = al * be * inv_p
            rab = ra - rb
            kab = np.exp(-mu * np.sum(rab * rab, axis=-1))
            px = (al * ra[:, 0] + be * rb[:, 0]) * inv_p
            py = (al * ra[:, 1] + be * rb[:, 1]) * inv_p
            pz = (al * ra[:, 2] + be * rb[:, 2]) * inv_p

            ex = hermite_e_1d_np(l_a, l_b + 1, px - ra[:, 0], px - rb[:, 0], inv_2p)
            ey = hermite_e_1d_np(l_a, l_b + 1, py - ra[:, 1], py - rb[:, 1], inv_2p)
            ez = hermite_e_1d_np(l_a, l_b + 1, pz - ra[:, 2], pz - rb[:, 2], inv_2p)

            pref = ca * cb * kab * (PI32 / (p * np.sqrt(p)))
            scales_a = _comp_axial_scales(l_a, normalize)
            scales_b = _comp_axial_scales(l_b, normalize)
            zeros = np.zeros_like(p)

            d_prim = np.empty((3, num_prims, deg_a, deg_b), dtype=np.float64)
            for idx_a, (ix, iy, iz_p) in enumerate(CARTESIAN_POWERS[l_a]):
                sa = scales_a[idx_a]
                for idx_b, (jx, jy, jz) in enumerate(CARTESIAN_POWERS[l_b]):
                    w = pref * (sa * scales_b[idx_b])
                    sx = ex.get((ix, jx, 0), zeros)
                    sy = ey.get((iy, jy, 0), zeros)
                    sz = ez.get((iz_p, jz, 0), zeros)
                    dx_1d = ex.get((ix, jx + 1, 0), zeros) + rb[:, 0] * sx
                    dy_1d = ey.get((iy, jy + 1, 0), zeros) + rb[:, 1] * sy
                    dz_1d = ez.get((iz_p, jz + 1, 0), zeros) + rb[:, 2] * sz
                    d_prim[0, :, idx_a, idx_b] = w * dx_1d * sy * sz
                    d_prim[1, :, idx_a, idx_b] = w * sx * dy_1d * sz
                    d_prim[2, :, idx_a, idx_b] = w * sx * sy * dz_1d

            d_sp = np.zeros((3, num_sp, deg_a, deg_b), dtype=np.float64)
            for c_idx in range(3):
                np.add.at(d_sp[c_idx], sp_id, d_prim[c_idx])

            fa_starts = ga["shell_func_start"][sh_a]
            fb_starts = gb["shell_func_start"][sh_b]
            for c_idx in range(3):
                _scatter_shell_blocks_to_matrix(dip_dense[c_idx], d_sp[c_idx], fa_starts, fb_starts, deg_a, deg_b, same_l)

    dip_packed = np.stack([pack_lower_operator(dip_dense[c]) for c in range(3)], axis=0)
    return dip_dense, dip_packed


def build_screened_ao_pairs_cuda(
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    rmax: float = 16.0,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Build GPU-resident flat screened AO primitive pair arrays (`rexp < rmax`, `s/p/6d`)."""
    ao_grps = _shell_prims_by_l(ao_basis, rqm)
    diff_at = rqm[:, None, :] - rqm[None, :, :]
    d2_at = np.sum(diff_at * diff_at, axis=-1)
    atmin = ao_basis.atmin
    mu_at = (atmin[:, None] * atmin[None, :]) / (atmin[:, None] + atmin[None, :])
    neighbor_atoms = (mu_at * d2_at) < rmax

    f_at_a, f_at_b, f_la, f_lb, f_fa0, f_fb0, f_same, f_al, f_be, f_cacb = (
        [], [], [], [], [], [], [], [], [], []
    )
    for l_a in range(ao_basis.max_l + 1):
        for l_b in range(l_a + 1):
            ga, gb = ao_grps[l_a], ao_grps[l_b]
            if ga["num_shells"] == 0 or gb["num_shells"] == 0:
                continue
            same_l = l_a == l_b
            na, nb = ga["num_shells"], gb["num_shells"]
            ia, ib = (
                np.tril_indices(na)
                if same_l
                else tuple(x.ravel() for x in np.meshgrid(np.arange(na), np.arange(nb), indexing="ij"))
            )
            keep_sp = neighbor_atoms[ga["shell_atom"][ia], gb["shell_atom"][ib]]
            allowed_sp = np.stack([ia[keep_sp], ib[keep_sp]], axis=-1).astype(np.int32)
            if len(allowed_sp) == 0:
                continue
            pa_idx, pb_idx, sp_id, sh_a, sh_b = _expand_shell_pair_primitives(
                ga, gb, same_l, allowed_shell_pairs=allowed_sp
            )
            ra_all, rb_all = ga["prim_pos"][pa_idx], gb["prim_pos"][pb_idx]
            al_all, be_all = ga["prim_exp"][pa_idx], gb["prim_exp"][pb_idx]
            rab = ra_all - rb_all
            rexp = (al_all * be_all / (al_all + be_all)) * np.sum(rab * rab, axis=-1)
            sel = np.where(rexp < rmax)[0]
            if len(sel) == 0:
                continue
            sp_sel = sp_id[sel]
            f_at_a.append(ga["shell_atom"][sh_a][sp_sel].astype(np.int32))
            f_at_b.append(gb["shell_atom"][sh_b][sp_sel].astype(np.int32))
            f_la.append(np.full(len(sel), l_a, dtype=np.int32))
            f_lb.append(np.full(len(sel), l_b, dtype=np.int32))
            f_fa0.append(ga["shell_func_start"][sh_a][sp_sel].astype(np.int32))
            f_fb0.append(gb["shell_func_start"][sh_b][sp_sel].astype(np.int32))
            same_sh = (sh_a[sp_sel] == sh_b[sp_sel]) if same_l else np.zeros(len(sel), dtype=bool)
            f_same.append(same_sh.astype(np.int32))
            f_al.append(al_all[sel].astype(np.float64))
            f_be.append(be_all[sel].astype(np.float64))
            f_cacb.append((ga["prim_coef"][pa_idx[sel]] * gb["prim_coef"][pb_idx[sel]]).astype(np.float64))

    def _cat_i32(parts: list[np.ndarray]) -> jax.Array:
        return jnp.asarray(np.concatenate(parts, axis=0) if parts else np.zeros((0,), dtype=np.int32), dtype=jnp.int32)

    def _cat_f64(parts: list[np.ndarray]) -> jax.Array:
        return jnp.asarray(np.concatenate(parts, axis=0) if parts else np.zeros((0,), dtype=np.float64), dtype=jnp.float64)

    return (
        _cat_i32(f_at_a), _cat_i32(f_at_b), _cat_i32(f_la), _cat_i32(f_lb),
        _cat_i32(f_fa0), _cat_i32(f_fb0), _cat_i32(f_same),
        _cat_f64(f_al), _cat_f64(f_be), _cat_f64(f_cacb),
    )


def build_aux_shell_blocks_cuda(
    aux_basis: BasisSetData,
    max_p: int,
) -> tuple[tuple[tuple[int, int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]], ...], int]:
    """Partition auxiliary shells into contiguous whole-shell blocks padded to fixed `(p_blk, k_aux)`."""
    sh_order = np.argsort(aux_basis.shell_func_start)
    raw_blocks: list[tuple[int, int, list[int]]] = []
    cur_shells: list[int] = []
    cur_p0 = 0
    cur_p1 = 0
    for s_raw in sh_order:
        s_i = int(s_raw)
        fs = int(aux_basis.shell_func_start[s_i])
        fe = fs + ANG_DEG[int(aux_basis.shell_l[s_i])]
        if not cur_shells:
            cur_shells = [s_i]
            cur_p0 = fs
            cur_p1 = fe
        elif (fe - cur_p0) <= max_p:
            cur_shells.append(s_i)
            cur_p1 = fe
        else:
            raw_blocks.append((cur_p0, cur_p1, cur_shells))
            cur_shells = [s_i]
            cur_p0 = fs
            cur_p1 = fe
    if cur_shells:
        raw_blocks.append((cur_p0, cur_p1, cur_shells))

    p_blk_fixed = max((p1 - p0 for p0, p1, _ in raw_blocks), default=1)
    unpadded: list[tuple[int, int, list[int], list[int], list[int], list[float], list[float]]] = []
    max_k = 1
    for p0, p1, sh_list in raw_blocks:
        x_at_c, x_lc, x_fc_loc, x_gam, x_ccg = [], [], [], [], []
        for s_i in sh_list:
            n_pr = int(aux_basis.shell_nprim[s_i])
            at_s = int(aux_basis.shell_atom[s_i])
            lc_s = int(aux_basis.shell_l[s_i])
            fc_loc = int(aux_basis.shell_func_start[s_i]) - p0
            for kp in range(n_pr):
                ex_v = float(aux_basis.shell_exps[s_i, kp])
                co_v = float(aux_basis.shell_coefs[s_i, kp])
                x_at_c.append(at_s)
                x_lc.append(lc_s)
                x_fc_loc.append(fc_loc)
                x_gam.append(ex_v)
                x_ccg.append(co_v / ex_v)
        max_k = max(max_k, len(x_at_c))
        unpadded.append((p0, p1, x_at_c, x_lc, x_fc_loc, x_gam, x_ccg))

    gpu_blocks: list[tuple[int, int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]] = []
    for p0, p1, x_at_c, x_lc, x_fc_loc, x_gam, x_ccg in unpadded:
        pad = max_k - len(x_at_c)
        if pad > 0:
            x_at_c = x_at_c + [0] * pad
            x_lc = x_lc + [0] * pad
            x_fc_loc = x_fc_loc + [0] * pad
            x_gam = x_gam + [1.0] * pad
            x_ccg = x_ccg + [0.0] * pad
        gpu_blocks.append((
            p0,
            p1,
            (
                jnp.asarray(x_at_c, dtype=jnp.int32),
                jnp.asarray(x_lc, dtype=jnp.int32),
                jnp.asarray(x_fc_loc, dtype=jnp.int32),
                jnp.asarray(x_gam, dtype=jnp.float64),
                jnp.asarray(x_ccg, dtype=jnp.float64),
            ),
        ))
    return tuple(gpu_blocks), p_blk_fixed
