"""Native CUDA XLA FFI bindings for LIO-JAX (`py/lio_jax/cuda_kernels/liblio_cuda_ffi.so`).

Provides zero-compile-overhead, CUDA-Graph-compatible fused GPU kernels:
  1. `lio_flat_grid_basis_f32/f64`: single-launch warp-parallel Becke + coalesced flat eager basis.
  2. `lio_eval_1e_2c_3c_f64`: exact FP64 `enuc, ens, S, H_gas, H_tot, G, cool_d` (+ FP32 Hermite `V_mm`).
  3. `lio_eval_nonxc_forces_f64`: fused analytical `dE_nuc, dE_ns, dS, dT, dV_nuc, dV_mm, d3c, d2c`.
  4. `lio_sym_eigh_small_f64`: single-block shared-memory symmetric eigensolver (`N <= 96`).
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import jax
import jax.numpy as jnp

__all__ = [
    "cuda_ffi_available",
    "direct_3c_fock_cuda",
    "direct_3c_rc_cuda",
    "eval_1e_2c_3c_cuda",
    "eval_1e_cuda",
    "eval_2c_metric_strip_cuda",
    "eval_3c_aux_block_cuda",
    "eval_cosx_forces_cuda",
    "eval_cosx_gmat_cuda",
    "eval_frc_vmm_fmm_far_cuda",
    "eval_nonxc_forces_cuda",
    "eval_pc_grad_cuda",
    "eval_pc_moments_cuda",
    "eval_rik_3c_forces_cuda",
    "eval_vmm_fmm_far_cuda",
    "flat_grid_basis_cuda",
    "sym_eigh_small_cuda",
    "sym_eigh_warm_cuda",
]

_SO_PATH = Path(__file__).resolve().parent / "cuda_kernels" / "liblio_cuda_ffi.so"
_REGISTERED = False
_AVAILABLE: bool | None = None
_LIB_HANDLE: ctypes.CDLL | None = None


def cuda_ffi_available() -> bool:
    """Return True if the compiled CUDA FFI shared library is loaded and a CUDA GPU is active."""
    global _AVAILABLE, _REGISTERED, _LIB_HANDLE
    if _AVAILABLE is not None:
        return _AVAILABLE
    devs = jax.devices()
    if not (devs and devs[0].platform == "gpu") or not _SO_PATH.is_file():
        _AVAILABLE = False
        return False
    try:
        lib = ctypes.CDLL(str(_SO_PATH))
        _LIB_HANDLE = lib
        if not _REGISTERED:
            for name, sym in (
                ("lio_flat_grid_basis_f32", "LioFlatGridBasisF32"),
                ("lio_flat_grid_basis_f64", "LioFlatGridBasisF64"),
                ("lio_eval_1e_2c_3c_f64", "LioEval1e2c3cF64"),
                ("lio_eval_nonxc_forces_f64", "LioEvalNonxcForcesF64"),
                ("lio_eval_pc_moments_f64", "LioEvalPcMomentsF64"),
                ("lio_eval_pc_grad_f64", "LioEvalPcGradF64"),
                ("lio_eval_rik_3c_forces_f64", "LioEvalRik3cForcesF64"),
                ("lio_direct_3c_rc_f64", "LioDirect3cRcF64"),
                ("lio_direct_3c_fock_f64", "LioDirect3cFockF64"),
                ("lio_eval_3c_aux_blk_f32", "LioEval3cAuxBlockF32"),
                ("lio_eval_1e_f64", "LioEval1eF64"),
                ("lio_eval_2c_metric_strip_f64", "LioEval2cMetricStripF64"),
                ("lio_cosx_gmat_f32", "LioCosxGMatF32"),
                ("lio_cosx_forces_f64", "LioCosxForcesF64"),
                ("lio_vmm_fmm_far_f64", "LioVmmFmmFarF64"),
                ("lio_frc_vmm_fmm_far_f64", "LioFrcVmmFmmFarF64"),
                ("lio_sym_eigh_small_f64", "LioSymEighSmallF64"),
                ("lio_sym_eigh_warm_f64", "LioSymEighWarmF64"),
            ):
                jax.ffi.register_ffi_target(
                    name,
                    jax.ffi.pycapsule(getattr(lib, sym)),
                    platform="CUDA",
                )
            _REGISTERED = True
        _AVAILABLE = True
    except Exception:
        _AVAILABLE = False
    return _AVAILABLE


def flat_grid_basis_cuda(
    rqm: jax.Array,
    rel_pts: jax.Array,
    w0_quad: jax.Array,
    home_atom: jax.Array,
    a_ij: jax.Array,
    atom_max_rad: jax.Array,
    sh_atom: jax.Array,
    sh_nprim: jax.Array,
    sh_exps: jax.Array,
    sh_coefs: jax.Array,
    fn_shell: jax.Array,
    fn_l: jax.Array,
    fn_comp: jax.Array,
    *,
    normalize: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-launch fused CUDA flat atomic grid + Becke + eager `(phi4, hess1, hess2)`."""
    assert cuda_ffi_available()
    dtype = rqm.dtype
    n_pts = rel_pts.shape[0]
    m_funcs = fn_shell.shape[0]
    target = "lio_flat_grid_basis_f32" if dtype == jnp.float32 else "lio_flat_grid_basis_f64"
    call = jax.ffi.ffi_call(
        target,
        (
            jax.ShapeDtypeStruct((n_pts, 3), dtype),
            jax.ShapeDtypeStruct((n_pts,), dtype),
            jax.ShapeDtypeStruct((4, n_pts, m_funcs), dtype),
            jax.ShapeDtypeStruct((3, n_pts, m_funcs), dtype),
            jax.ShapeDtypeStruct((3, n_pts, m_funcs), dtype),
        ),
    )
    a0, a1, a2, a3, a4 = call(
        rqm, rel_pts, w0_quad, home_atom, a_ij, atom_max_rad,
        sh_atom, sh_nprim, sh_exps, sh_coefs,
        fn_shell, fn_l, fn_comp,
        normalize=1 if normalize else 0,
    )
    return a0, a1, a2, a3, a4


def eval_1e_2c_3c_cuda(
    rqm: jax.Array,
    iz: jax.Array,
    rmm: jax.Array,
    qmm: jax.Array,
    ao_at_a: jax.Array,
    ao_at_b: jax.Array,
    ao_la: jax.Array,
    ao_lb: jax.Array,
    ao_fa0: jax.Array,
    ao_fb0: jax.Array,
    ao_same_sh: jax.Array,
    ao_al: jax.Array,
    ao_be: jax.Array,
    ao_cacb: jax.Array,
    aux_at_c: jax.Array,
    aux_lc: jax.Array,
    aux_fc0: jax.Array,
    aux_gamma: jax.Array,
    aux_cc_over_g: jax.Array,
    g2_at_a: jax.Array,
    g2_at_b: jax.Array,
    g2_la: jax.Array,
    g2_lb: jax.Array,
    g2_fa0: jax.Array,
    g2_fb0: jax.Array,
    g2_same_sh: jax.Array,
    g2_al: jax.Array,
    g2_be: jax.Array,
    g2_pref: jax.Array,
    *,
    m_funcs: int,
    mm: int,
    md: int,
    normalize: bool,
    rmax: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fused native CUDA 1e (`enuc, ens, S, H_gas, H_tot`), 2c (`G`), and exact FP64 3c (`cool_d`)."""
    assert cuda_ffi_available()
    call = jax.ffi.ffi_call(
        "lio_eval_1e_2c_3c_f64",
        (
            jax.ShapeDtypeStruct((1,), jnp.float64),
            jax.ShapeDtypeStruct((1,), jnp.float64),
            jax.ShapeDtypeStruct((m_funcs, m_funcs), jnp.float64),
            jax.ShapeDtypeStruct((mm,), jnp.float64),
            jax.ShapeDtypeStruct((mm,), jnp.float64),
            jax.ShapeDtypeStruct((md, md), jnp.float64),
            jax.ShapeDtypeStruct((md, mm), jnp.float64),
        ),
    )
    o0, o1, o2, o3, o4, o5, o6 = call(
        rqm, iz, rmm, qmm,
        ao_at_a, ao_at_b, ao_la, ao_lb, ao_fa0, ao_fb0, ao_same_sh, ao_al, ao_be, ao_cacb,
        aux_at_c, aux_lc, aux_fc0, aux_gamma, aux_cc_over_g,
        g2_at_a, g2_at_b, g2_la, g2_lb, g2_fa0, g2_fb0, g2_same_sh, g2_al, g2_be, g2_pref,
        m_funcs=int(m_funcs),
        mm=int(mm),
        md=int(md),
        normalize=1 if normalize else 0,
        rmax=float(rmax),
    )
    return o0, o1, o2, o3, o4, o5, o6


def eval_nonxc_forces_cuda(
    rqm: jax.Array,
    iz: jax.Array,
    rmm: jax.Array,
    qmm: jax.Array,
    rho_tot: jax.Array,
    neg_w: jax.Array,
    af: jax.Array,
    ao_at_a: jax.Array,
    ao_at_b: jax.Array,
    ao_la: jax.Array,
    ao_lb: jax.Array,
    ao_fa0: jax.Array,
    ao_fb0: jax.Array,
    ao_same_sh: jax.Array,
    ao_al: jax.Array,
    ao_be: jax.Array,
    ao_cacb: jax.Array,
    aux_at_c: jax.Array,
    aux_lc: jax.Array,
    aux_fc0: jax.Array,
    aux_gamma: jax.Array,
    aux_cc_over_g: jax.Array,
    g2_at_a: jax.Array,
    g2_at_b: jax.Array,
    g2_la: jax.Array,
    g2_lb: jax.Array,
    g2_fa0: jax.Array,
    g2_fb0: jax.Array,
    g2_same_sh: jax.Array,
    g2_al: jax.Array,
    g2_be: jax.Array,
    g2_pref: jax.Array,
    *,
    m_funcs: int,
    normalize: bool,
    rmax: float,
) -> tuple[jax.Array, jax.Array]:
    """Fused native CUDA analytical non-XC forces `(dxyzqm, dxyzcl)` in Hartree/Bohr."""
    assert cuda_ffi_available()
    natom = rqm.shape[0]
    nsol = qmm.shape[0]
    n_pairs = ao_at_a.shape[0]
    mp_rows = min(max(n_pairs, 1), 65_536)
    call = jax.ffi.ffi_call(
        "lio_eval_nonxc_forces_f64",
        (
            jax.ShapeDtypeStruct((natom, 3), jnp.float64),
            jax.ShapeDtypeStruct((nsol, 3), jnp.float64),
            jax.ShapeDtypeStruct((mp_rows, 208), jnp.float32),
        ),
    )
    dqm, dcl, _ = call(
        rqm, iz, rmm, qmm, rho_tot, neg_w, af,
        ao_at_a, ao_at_b, ao_la, ao_lb, ao_fa0, ao_fb0, ao_same_sh, ao_al, ao_be, ao_cacb,
        aux_at_c, aux_lc, aux_fc0, aux_gamma, aux_cc_over_g,
        g2_at_a, g2_at_b, g2_la, g2_lb, g2_fa0, g2_fb0, g2_same_sh, g2_al, g2_be, g2_pref,
        m_funcs=int(m_funcs),
        normalize=1 if normalize else 0,
        rmax=float(rmax),
    )
    return dqm, dcl


def sym_eigh_small_cuda(a: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Single-block FP32 Jacobi + multi-block FP64 Ogita-Aishima eigensolver (`N <= 96`)."""
    assert cuda_ffi_available()
    n = a.shape[0]
    call = jax.ffi.ffi_call(
        "lio_sym_eigh_small_f64",
        (
            jax.ShapeDtypeStruct((n,), jnp.float64),
            jax.ShapeDtypeStruct((n, n), jnp.float64),
            jax.ShapeDtypeStruct((5 * n * n + 8,), jnp.float64),
        ),
    )
    w, v, _ = call(a)
    return w, v


def sym_eigh_warm_cuda(a: jax.Array, v_init: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Warm-start exact FP64 symmetric eigensolver (`N <= 96`): ~0.22 ms when V_init is close,
    falling back seamlessly to FP32 Jacobi + 2-pass FP64 Ogita-Aishima when cold."""
    assert cuda_ffi_available()
    n = a.shape[0]
    call = jax.ffi.ffi_call(
        "lio_sym_eigh_warm_f64",
        (
            jax.ShapeDtypeStruct((n,), jnp.float64),
            jax.ShapeDtypeStruct((n, n), jnp.float64),
            jax.ShapeDtypeStruct((5 * n * n + 8,), jnp.float64),
        ),
    )
    w, v, _ = call(a, v_init)
    return w, v


def eval_pc_moments_cuda(
    p_pos: jax.Array,
    p_exp: jax.Array,
    l_ab: jax.Array,
    rc: jax.Array,
    charges: jax.Array,
) -> jax.Array:
    """Single-launch native CUDA Hermite moments `(N_p, 35)` for arbitrary MM/nuclear/PCM point charges."""
    assert cuda_ffi_available()
    n_p = p_exp.shape[0]
    call = jax.ffi.ffi_call(
        "lio_eval_pc_moments_f64",
        jax.ShapeDtypeStruct((n_p, 35), jnp.float64),
    )
    return call(p_pos, p_exp, l_ab, rc, charges)


def eval_pc_grad_cuda(
    p_pos: jax.Array,
    p_exp: jax.Array,
    q_mult35: jax.Array,
    l_ab: jax.Array,
    rc: jax.Array,
    charges: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Single-launch native CUDA Hermite moments `(N_p, 56)` + charge gradients `(N_c, 3)`."""
    assert cuda_ffi_available()
    n_p = p_exp.shape[0]
    n_c = charges.shape[0]
    call = jax.ffi.ffi_call(
        "lio_eval_pc_grad_f64",
        (
            jax.ShapeDtypeStruct((n_p, 56), jnp.float64),
            jax.ShapeDtypeStruct((n_c, 3), jnp.float64),
        ),
    )
    r56, grc = call(p_pos, p_exp, q_mult35, l_ab, rc, charges)
    return r56, grc


def eval_rik_3c_forces_cuda(
    rqm: jax.Array,
    ao_at_a: jax.Array,
    ao_at_b: jax.Array,
    ao_la: jax.Array,
    ao_lb: jax.Array,
    ao_fa0: jax.Array,
    ao_fb0: jax.Array,
    ao_same_sh: jax.Array,
    ao_al: jax.Array,
    ao_be: jax.Array,
    ao_cacb: jax.Array,
    aux_at_c: jax.Array,
    aux_lc: jax.Array,
    aux_fc_loc: jax.Array,
    aux_gamma: jax.Array,
    aux_cc_over_g: jax.Array,
    gamma_3c: jax.Array,
    *,
    m_funcs: int,
    normalize: bool,
    rmax: float,
) -> jax.Array:
    """Single-launch native CUDA 3-center RI-K exchange nuclear gradient `(natom, 3)` for one aux block."""
    assert cuda_ffi_available()
    natom = rqm.shape[0]
    call = jax.ffi.ffi_call(
        "lio_eval_rik_3c_forces_f64",
        jax.ShapeDtypeStruct((natom, 3), jnp.float64),
    )
    return call(
        rqm,
        ao_at_a, ao_at_b, ao_la, ao_lb, ao_fa0, ao_fb0, ao_same_sh, ao_al, ao_be, ao_cacb,
        aux_at_c, aux_lc, aux_fc_loc, aux_gamma, aux_cc_over_g,
        gamma_3c,
        m_funcs=int(m_funcs),
        normalize=1 if normalize else 0,
        rmax=float(rmax),
    )


def direct_3c_rc_cuda(
    rqm: jax.Array,
    p_packed: jax.Array,
    ao_at_a: jax.Array,
    ao_at_b: jax.Array,
    ao_la: jax.Array,
    ao_lb: jax.Array,
    ao_fa0: jax.Array,
    ao_fb0: jax.Array,
    ao_same_sh: jax.Array,
    ao_al: jax.Array,
    ao_be: jax.Array,
    ao_cacb: jax.Array,
    aux_at_c: jax.Array,
    aux_lc: jax.Array,
    aux_fc0: jax.Array,
    aux_gamma: jax.Array,
    aux_cc_over_g: jax.Array,
    *,
    m_funcs: int,
    md: int,
    normalize: bool,
    use_f64: bool,
) -> jax.Array:
    """Single-launch native CUDA direct 3c forward contraction `rc[k] = sum_{ab} (ab|k) p_packed[ab]`."""
    assert cuda_ffi_available()
    call = jax.ffi.ffi_call(
        "lio_direct_3c_rc_f64",
        jax.ShapeDtypeStruct((md,), jnp.float64),
    )
    return call(
        rqm, p_packed,
        ao_at_a, ao_at_b, ao_la, ao_lb, ao_fa0, ao_fb0, ao_same_sh, ao_al, ao_be, ao_cacb,
        aux_at_c, aux_lc, aux_fc0, aux_gamma, aux_cc_over_g,
        m_funcs=int(m_funcs),
        md=int(md),
        normalize=1 if normalize else 0,
        use_f64=1 if use_f64 else 0,
    )


def direct_3c_fock_cuda(
    rqm: jax.Array,
    af: jax.Array,
    ao_at_a: jax.Array,
    ao_at_b: jax.Array,
    ao_la: jax.Array,
    ao_lb: jax.Array,
    ao_fa0: jax.Array,
    ao_fb0: jax.Array,
    ao_same_sh: jax.Array,
    ao_al: jax.Array,
    ao_be: jax.Array,
    ao_cacb: jax.Array,
    aux_at_c: jax.Array,
    aux_lc: jax.Array,
    aux_fc0: jax.Array,
    aux_gamma: jax.Array,
    aux_cc_over_g: jax.Array,
    *,
    m_funcs: int,
    mm: int,
    normalize: bool,
    use_f64: bool,
) -> jax.Array:
    """Single-launch native CUDA direct 3c backward contraction `j_packed[ab] = sum_k (ab|k) af[k]`."""
    assert cuda_ffi_available()
    call = jax.ffi.ffi_call(
        "lio_direct_3c_fock_f64",
        jax.ShapeDtypeStruct((mm,), jnp.float64),
    )
    return call(
        rqm, af,
        ao_at_a, ao_at_b, ao_la, ao_lb, ao_fa0, ao_fb0, ao_same_sh, ao_al, ao_be, ao_cacb,
        aux_at_c, aux_lc, aux_fc0, aux_gamma, aux_cc_over_g,
        m_funcs=int(m_funcs),
        mm=int(mm),
        normalize=1 if normalize else 0,
        use_f64=1 if use_f64 else 0,
    )


def eval_3c_aux_block_cuda(
    rqm: jax.Array,
    ao_at_a: jax.Array,
    ao_at_b: jax.Array,
    ao_la: jax.Array,
    ao_lb: jax.Array,
    ao_fa0: jax.Array,
    ao_fb0: jax.Array,
    ao_same_sh: jax.Array,
    ao_al: jax.Array,
    ao_be: jax.Array,
    ao_cacb: jax.Array,
    aux_at_c: jax.Array,
    aux_lc: jax.Array,
    aux_fc_loc: jax.Array,
    aux_gamma: jax.Array,
    aux_cc_over_g: jax.Array,
    *,
    m_funcs: int,
    mm: int,
    p_blk: int,
    normalize: bool,
) -> jax.Array:
    """Single-launch native CUDA FP32 3c integral block `(p_blk, MM)` for one whole-shell aux block."""
    assert cuda_ffi_available()
    call = jax.ffi.ffi_call(
        "lio_eval_3c_aux_blk_f32",
        jax.ShapeDtypeStruct((p_blk, mm), jnp.float32),
    )
    return call(
        rqm,
        ao_at_a, ao_at_b, ao_la, ao_lb, ao_fa0, ao_fb0, ao_same_sh, ao_al, ao_be, ao_cacb,
        aux_at_c, aux_lc, aux_fc_loc, aux_gamma, aux_cc_over_g,
        m_funcs=int(m_funcs),
        mm=int(mm),
        p_blk=int(p_blk),
        normalize=1 if normalize else 0,
    )


def eval_1e_cuda(
    rqm: jax.Array,
    iz: jax.Array,
    rmm: jax.Array,
    qmm: jax.Array,
    ao_at_a: jax.Array,
    ao_at_b: jax.Array,
    ao_la: jax.Array,
    ao_lb: jax.Array,
    ao_fa0: jax.Array,
    ao_fb0: jax.Array,
    ao_same_sh: jax.Array,
    ao_al: jax.Array,
    ao_be: jax.Array,
    ao_cacb: jax.Array,
    *,
    m_funcs: int,
    mm: int,
    normalize: bool,
    rmax: float = 16.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Standalone exact FP64 native CUDA 1-electron `(s_mat, h_gas, h_tot)` for arbitrary M."""
    assert cuda_ffi_available()
    call = jax.ffi.ffi_call(
        "lio_eval_1e_f64",
        (
            jax.ShapeDtypeStruct((m_funcs, m_funcs), jnp.float64),
            jax.ShapeDtypeStruct((mm,), jnp.float64),
            jax.ShapeDtypeStruct((mm,), jnp.float64),
        ),
    )
    s_m, h_g, h_t = call(
        rqm, iz, rmm, qmm,
        ao_at_a, ao_at_b, ao_la, ao_lb, ao_fa0, ao_fb0, ao_same_sh, ao_al, ao_be, ao_cacb,
        m_funcs=int(m_funcs),
        mm=int(mm),
        normalize=1 if normalize else 0,
        rmax=float(rmax),
    )
    return s_m, h_g, h_t


def eval_vmm_fmm_far_cuda(
    rqm: jax.Array,
    rmm_far: jax.Array,
    qmm_far: jax.Array,
    cell_centers: jax.Array,
    grid_to_cell: jax.Array,
    ao_at_a: jax.Array,
    ao_at_b: jax.Array,
    ao_la: jax.Array,
    ao_lb: jax.Array,
    ao_fa0: jax.Array,
    ao_fb0: jax.Array,
    ao_same_sh: jax.Array,
    ao_al: jax.Array,
    ao_be: jax.Array,
    ao_cacb: jax.Array,
    *,
    m_funcs: int,
    mm: int,
    normalize: bool,
    rmax: float,
    qmin: tuple[float, float, float],
    inv_h: float,
    grid_shape: tuple[int, int, int],
) -> jax.Array:
    """Exact FP64 far-field Cell-Multipole (FMM, L=10) 1-electron V_mm contribution `(mm,)`."""
    assert cuda_ffi_available()
    n_cells = max(int(cell_centers.shape[0]), 1)
    call = jax.ffi.ffi_call(
        "lio_vmm_fmm_far_f64",
        (
            jax.ShapeDtypeStruct((mm,), jnp.float64),
            jax.ShapeDtypeStruct((n_cells, 81), jnp.float64),
            jax.ShapeDtypeStruct((n_cells, 165), jnp.float64),
        ),
    )
    h_tot_far, _, _ = call(
        rqm, rmm_far, qmm_far, cell_centers, grid_to_cell,
        ao_at_a, ao_at_b, ao_la, ao_lb, ao_fa0, ao_fb0, ao_same_sh, ao_al, ao_be, ao_cacb,
        m_funcs=int(m_funcs),
        mm=int(mm),
        normalize=1 if normalize else 0,
        rmax=float(rmax),
        qmin_x=float(qmin[0]),
        qmin_y=float(qmin[1]),
        qmin_z=float(qmin[2]),
        inv_h=float(inv_h),
        nx=int(grid_shape[0]),
        ny=int(grid_shape[1]),
        nz=int(grid_shape[2]),
    )
    return h_tot_far


def eval_frc_vmm_fmm_far_cuda(
    rqm: jax.Array,
    iz: jax.Array,
    rmm_far: jax.Array,
    qmm_far: jax.Array,
    rho_tot: jax.Array,
    cell_centers: jax.Array,
    grid_to_cell: jax.Array,
    ao_at_a: jax.Array,
    ao_at_b: jax.Array,
    ao_la: jax.Array,
    ao_lb: jax.Array,
    ao_fa0: jax.Array,
    ao_fb0: jax.Array,
    ao_same_sh: jax.Array,
    ao_al: jax.Array,
    ao_be: jax.Array,
    ao_cacb: jax.Array,
    *,
    m_funcs: int,
    normalize: bool,
    qmin: tuple[float, float, float],
    inv_h: float,
    grid_shape: tuple[int, int, int],
) -> tuple[jax.Array, jax.Array]:
    """Exact FP64 far-field Cell-Multipole (FMM, L=10) QM+MM forces `(dxyzqm_far, dxyzcl_far)`."""
    assert cuda_ffi_available()
    natom = int(rqm.shape[0])
    nsol_far = int(qmm_far.shape[0])
    n_cells = max(int(cell_centers.shape[0]), 1)
    call = jax.ffi.ffi_call(
        "lio_frc_vmm_fmm_far_f64",
        (
            jax.ShapeDtypeStruct((natom, 3), jnp.float64),
            jax.ShapeDtypeStruct((nsol_far, 3), jnp.float64),
            jax.ShapeDtypeStruct((n_cells, 81), jnp.float64),
            jax.ShapeDtypeStruct((n_cells, 165), jnp.float64),
            jax.ShapeDtypeStruct((n_cells, 120), jnp.float64),
            jax.ShapeDtypeStruct((n_cells, 3, 81), jnp.float64),
        ),
    )
    dqm_far, dcl_far, _, _, _, _ = call(
        rqm, iz, rmm_far, qmm_far, rho_tot, cell_centers, grid_to_cell,
        ao_at_a, ao_at_b, ao_la, ao_lb, ao_fa0, ao_fb0, ao_same_sh, ao_al, ao_be, ao_cacb,
        m_funcs=int(m_funcs),
        normalize=1 if normalize else 0,
        qmin_x=float(qmin[0]),
        qmin_y=float(qmin[1]),
        qmin_z=float(qmin[2]),
        inv_h=float(inv_h),
        nx=int(grid_shape[0]),
        ny=int(grid_shape[1]),
        nz=int(grid_shape[2]),
    )
    return dqm_far, dcl_far


def eval_2c_metric_strip_cuda(
    rqm: jax.Array,
    row_at: jax.Array,
    row_l: jax.Array,
    row_fc_loc: jax.Array,
    row_gam: jax.Array,
    row_ccg: jax.Array,
    col_at: jax.Array,
    col_l: jax.Array,
    col_fc0: jax.Array,
    col_gam: jax.Array,
    col_ccg: jax.Array,
    *,
    n_rows: int,
    md: int,
    normalize: bool,
    omega: float = 0.0,
) -> jax.Array:
    """Direct 2D exact FP64 native CUDA 2-center auxiliary metric strip `(n_rows, md)`."""
    assert cuda_ffi_available()
    call = jax.ffi.ffi_call(
        "lio_eval_2c_metric_strip_f64",
        jax.ShapeDtypeStruct((n_rows, md), jnp.float64),
    )
    return call(
        rqm,
        row_at, row_l, row_fc_loc, row_gam, row_ccg,
        col_at, col_l, col_fc0, col_gam, col_ccg,
        n_rows=int(n_rows),
        md=int(md),
        normalize=1 if normalize else 0,
        omega=float(omega),
    )


def eval_cosx_gmat_cuda(
    grid_pts: jax.Array,
    f_mat: jax.Array,
    f_max: jax.Array,
    sh_seg_ptr: jax.Array,
    sh_fa0: jax.Array,
    pr_fb0: jax.Array,
    pr_p4: jax.Array,
    pr_a4: jax.Array,
    pr_b4: jax.Array,
    *,
    m_funcs: int,
    normalize: bool,
    n_sh_s: int,
    n_sh_p: int,
    n_sh_d: int,
) -> jax.Array:
    """Zero-spill (LA, LB)-specialized native CUDA COSX/sn-K intermediate `G[s, nu, g]`."""
    assert cuda_ffi_available()
    n_spins = int(f_mat.shape[0])
    n_pts = int(grid_pts.shape[0])
    call = jax.ffi.ffi_call(
        "lio_cosx_gmat_f32",
        jax.ShapeDtypeStruct((n_spins, int(m_funcs), n_pts), jnp.float32),
    )
    return call(
        grid_pts, f_mat, f_max,
        sh_seg_ptr, sh_fa0,
        pr_fb0, pr_p4, pr_a4, pr_b4,
        m_funcs=int(m_funcs),
        normalize=1 if normalize else 0,
        n_sh_s=int(n_sh_s),
        n_sh_p=int(n_sh_p),
        n_sh_d=int(n_sh_d),
    )


def eval_cosx_forces_cuda(
    grid_pts: jax.Array,
    grid_w: jax.Array,
    grid_atom: jax.Array,
    f_mat: jax.Array,
    ft_mat: jax.Array,
    f_max: jax.Array,
    sh_seg_ptr: jax.Array,
    sh_at_a: jax.Array,
    sh_fa0: jax.Array,
    pr_fb0: jax.Array,
    pr_p4: jax.Array,
    pr_a4: jax.Array,
    pr_b4: jax.Array,
    pr_al: jax.Array,
    *,
    natom: int,
    m_funcs: int,
    normalize: bool,
    include_grid_shift: bool = True,
    n_sh_s: int,
    n_sh_p: int,
    n_sh_d: int,
) -> jax.Array:
    """Zero-spill (LA, LB)-specialized exact FP64 analytical COSX nuclear gradient `(natom, 3)`."""
    assert cuda_ffi_available()
    call = jax.ffi.ffi_call(
        "lio_cosx_forces_f64",
        jax.ShapeDtypeStruct((int(natom), 3), jnp.float64),
    )
    return call(
        grid_pts, grid_w, grid_atom, f_mat, ft_mat, f_max,
        sh_seg_ptr, sh_at_a, sh_fa0,
        pr_fb0, pr_p4, pr_a4, pr_b4, pr_al,
        natom=int(natom),
        m_funcs=int(m_funcs),
        normalize=1 if normalize else 0,
        include_grid_shift=1 if include_grid_shift else 0,
        n_sh_s=int(n_sh_s),
        n_sh_p=int(n_sh_p),
        n_sh_d=int(n_sh_d),
    )
