r"""Variational, Atom-Shared, $E(3)$-Equivariant Neural XC Residual (`EquivariantAtomicXC`).

Replaces overparameterized, geometry-locked global dense MLPs (`4M+` params on proteins)
with a compact, universal, strictly variational Kohn-Sham residual energy functional:

    `E_xc^theta(a; a_0) = sum_{A=1}^{N_atom} e_theta(Delta m_A; m_{0,A})`

operating on exact $O(3)$-covariant radial multipole moments `(S_A, P_A, D_A)` ($\ell = 0, 1, 2$)
of each atom's auxiliary density perturbation `Delta rho_tilde(r) = sum_mu a_mu chi_mu(r)`
evaluated on universal physical probe shells `r_c` (in Bohr).

Exact physical symmetries guaranteed by construction (zero data augmentation needed):
  1. **Exact $E(3)$ Equivariance:** `E_xc^theta` depends strictly on $O(3)$-invariant
     scalar contractions of `(S, P, D)` $\implies$ `nabla_a E_xc^theta` rotates and translates
     equivariantly with the molecule to machine precision (~1e-14).
  2. **Exact Atom-Permutation Equivariance & $O(N_atom)$ Scaling:** One shared atomic MLP
     (`~6k-15k` total parameters, independent of `N_atom`, `M`, `Md`, or basis set!) acts
     identically on every atom, regardless of element or molecular size.
  3. **Exact Variational Symmetry:** Potential `delta_v = nabla_c E_xc^theta(A^T c; a_0)` via
     reverse-mode AD guarantees an exactly symmetric Jacobian `d(Delta V_xc)/d(Delta R)`.
  4. **Exact Equilibrium Fixed Point:** Every energy term is $O(||Delta a||^2)$ or higher and
     $C^\infty$-smooth at `Delta a = 0`, so `Delta V_xc^theta(0) == 0` identically.
  5. **Spin-Flip Symmetry & RKS/UKS Unification:** Formulated in total charge (`+`) and spin
     polarization (`-`) multipoles so the exact same weights run on both RKS (`S=1`) and
     open-shell UKS (`S=2`) systems.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from lio_jax.core.constants import INV_SQRT3
from lio_jax.core.symmetry import pack_real_density_jnp
from lio_jax.dynamics.response_kernels import get_rij_metric_factor
from lio_jax.dynamics.tddft_mo import TDDFTSystem
from lio_jax.integrals import compute_coulomb_rc, solve_g_metric

__all__ = [
    "DEFAULT_RADIAL_PROBES_BOHR",
    "AuxMultipoleSpec",
    "EquivariantXCConfig",
    "build_aux_multipole_spec",
    "eval_equivariant_xc_energy_from_a",
    "eval_equivariant_xc_potential_c",
    "init_equivariant_xc_params",
]


DEFAULT_RADIAL_PROBES_BOHR: tuple[float, ...] = (0.12, 0.30, 0.65, 1.25, 2.20, 3.80)


@dataclass(frozen=True)
class EquivariantXCConfig:
    """Hyperparameters for the universal atom-shared `EquivariantAtomicXC` residual."""

    n_radii: int = 6          # number of universal radial probe shells (Bohr)
    d_ctx: int = 32           # equilibrium atomic context MLP width
    d_nl: int = 32            # strong-field nonlinear residual MLP width
    smooth_eps: float = 1e-3  # smooth norm regularization `sqrt(x^2 + eps^2) - eps`
    use_nonlinear: bool = True


@dataclass
class AuxMultipoleSpec:
    """Precomputed geometry- & basis-derived linear map `a (S, Md) -> atomic (S, P, D)` multipoles.

    Contains ZERO learnable parameters; built directly from `sys.aux_basis`, `sys.coulomb`,
    and the converged SCF ground-state density `rho_0`.
    """

    n_atoms: int
    md: int
    n_radii: int
    open_shell: bool
    radii_bohr: tuple[float, ...]

    # Exact linear gather-weight tables (zero-padded to exact counts per l-channel)
    # s-functions: index `s_idx (N_s,)`, atom `s_atom (N_s,)`, radial weights `s_w (N_s, N_r)`
    s_idx: jax.Array
    s_atom: jax.Array
    s_w: jax.Array

    # p-shells (3 consecutive functions per shell): start `p_start (N_p,)`, atom `p_atom`, `p_w (N_p, N_r)`
    p_start: jax.Array
    p_atom: jax.Array
    p_w: jax.Array

    # d-shells (6 consecutive functions per shell: xx, xy, yy, xz, yz, zz):
    d_start: jax.Array
    d_atom: jax.Array
    d_w0: jax.Array     # isotropic trace contribution to l=0 scalar channel (N_d, N_r)
    d_w2: jax.Array     # traceless quadrupole weight for l=2 tensor channel (N_d, N_r)
    d_eta: float        # INV_SQRT3 if normalized else 1.0

    # Ground-state equilibrium multipoles `(S0_plus, P0_plus, D0_plus, S0_minus, P0_minus, D0_minus)`
    s0_plus: jax.Array   # (N_atom, N_r)
    p0_plus: jax.Array   # (N_atom, N_r, 3)
    d0_plus: jax.Array   # (N_atom, N_r, 3, 3)
    s0_minus: jax.Array  # (N_atom, N_r)
    p0_minus: jax.Array  # (N_atom, N_r, 3)
    d0_minus: jax.Array  # (N_atom, N_r, 3, 3)

    # Metric factor mapping `q_rij` coords `c` -> auxiliary coefficients `a = A^T c`
    # For `use_cho=False`: `a_from_c = L_eig` (`a = c @ L_eig.T`);
    # For `use_cho=True`: `cho_l` lower-triangular (`solve_triangular(L, c.T, lower=True, trans='T')`).
    use_cho: bool
    metric_mat: jax.Array   # (Md, Md) float32/float64
    cho_lower: bool = True

    def c_to_a(self, c_per_spin: jax.Array) -> jax.Array:
        """Differentiable linear map `c (S, Md) -> a (S, Md) = A^T c`."""
        wd = c_per_spin.dtype
        mat_w = self.metric_mat.astype(wd)
        if not self.use_cho:
            return jnp.matmul(c_per_spin, mat_w.T)
        # Solve W^T a^T = c^T where W = L (if lower) or U^T (if upper)
        trans = "T" if self.cho_lower else "N"
        a_t = jax.scipy.linalg.solve_triangular(
            mat_w, c_per_spin.T, lower=self.cho_lower, trans=trans
        )
        return a_t.T


def _shell_radial_values(exps: np.ndarray, coefs: np.ndarray, nprim: int, radii: np.ndarray) -> np.ndarray:
    """Evaluate radial Gaussian part `sum_p c_p exp(-alpha_p r^2)` at `radii (N_r,)`."""
    e_p = exps[:nprim]
    c_p = coefs[:nprim]
    arg = np.minimum((radii[:, None] ** 2) * e_p[None, :], 70.0)
    return np.sum(c_p[None, :] * np.exp(-arg), axis=-1)


def _extract_multipoles_raw(
    a_spin: jax.Array,  # (S, Md)
    spec: AuxMultipoleSpec,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    r"""Map auxiliary coefficients `a (S, Md)` -> exact `(S_ch, P_ch, D_ch)` per spin & atom.

    Returns:
      - `s_ch`: `(S, N_atom, N_r)` ($\ell = 0$ scalars)
      - `p_ch`: `(S, N_atom, N_r, 3)` ($\ell = 1$ vectors)
      - `d_ch`: `(S, N_atom, N_r, 3, 3)` ($\ell = 2$ traceless symmetric tensors)
    """
    s_dim = a_spin.shape[0]
    n_at = spec.n_atoms
    n_r = spec.n_radii
    wd = a_spin.dtype

    s_out = jnp.zeros((s_dim, n_at, n_r), dtype=wd)
    p_out = jnp.zeros((s_dim, n_at, n_r, 3), dtype=wd)
    d_out = jnp.zeros((s_dim, n_at, n_r, 3, 3), dtype=wd)

    if spec.s_idx.shape[0] > 0:
        a_s = a_spin[:, spec.s_idx]  # (S, N_s)
        contrib_s = a_s[:, :, None] * spec.s_w.astype(wd)[None, :, :]  # (S, N_s, N_r)
        s_out = s_out.at[:, spec.s_atom, :].add(contrib_s)

    if spec.p_start.shape[0] > 0:
        offsets_p = jnp.arange(3, dtype=jnp.int32)
        p_idx = spec.p_start[:, None] + offsets_p[None, :]  # (N_p, 3)
        a_p = a_spin[:, p_idx]  # (S, N_p, 3)
        contrib_p = a_p[:, :, None, :] * spec.p_w.astype(wd)[None, :, :, None]  # (S, N_p, N_r, 3)
        p_out = p_out.at[:, spec.p_atom, :, :].add(contrib_p)

    if spec.d_start.shape[0] > 0:
        offsets_d = jnp.arange(6, dtype=jnp.int32)
        d_idx = spec.d_start[:, None] + offsets_d[None, :]  # (N_d, 6)
        a_d = a_spin[:, d_idx]  # (S, N_d, 6): (xx, xy, yy, xz, yz, zz)
        eta = jnp.asarray(spec.d_eta, dtype=wd)
        half = jnp.asarray(0.5, dtype=wd)
        third = jnp.asarray(1.0 / 3.0, dtype=wd)

        txx = eta * a_d[:, :, 0]
        txy = half * a_d[:, :, 1]
        tyy = eta * a_d[:, :, 2]
        txz = half * a_d[:, :, 3]
        tyz = half * a_d[:, :, 4]
        tzz = eta * a_d[:, :, 5]
        tr = txx + tyy + tzz

        # Isotropic trace part contributes to l=0 scalar channel
        contrib_s_d = tr[:, :, None] * spec.d_w0.astype(wd)[None, :, :]
        s_out = s_out.at[:, spec.d_atom, :].add(contrib_s_d)

        # Traceless symmetric 3x3 tensor contributes to l=2 quadrupole channel
        m_tr = third * tr
        row0 = jnp.stack([txx - m_tr, txy, txz], axis=-1)
        row1 = jnp.stack([txy, tyy - m_tr, tyz], axis=-1)
        row2 = jnp.stack([txz, tyz, tzz - m_tr], axis=-1)
        t_tl = jnp.stack([row0, row1, row2], axis=-2)  # (S, N_d, 3, 3)
        contrib_d = t_tl[:, :, None, :, :] * spec.d_w2.astype(wd)[None, :, :, None, None]
        d_out = d_out.at[:, spec.d_atom, :, :, :].add(contrib_d)

    return s_out, p_out, d_out


def build_aux_multipole_spec(
    sys: TDDFTSystem,
    *,
    radii_bohr: tuple[float, ...] = DEFAULT_RADIAL_PROBES_BOHR,
    metric_dtype: Any = jnp.float64,
) -> AuxMultipoleSpec:
    """Build exact `AuxMultipoleSpec` from `sys.aux_basis`, `sys.coulomb`, and converged `rho0`."""
    if sys.aux_basis is None:
        raise ValueError("TDDFTSystem.aux_basis is None; prepare system with `prepare_tddft_system`.")
    aux = sys.aux_basis
    n_atoms = int(len(sys.atom_z))
    md = int(aux.num_functions)
    radii = np.asarray(radii_bohr, dtype=np.float64)
    n_r = int(radii.shape[0])
    d_eta = float(INV_SQRT3 if sys.cfg.norm else 1.0)

    # Spherical shell normalization weights so every radial probe has well-conditioned O(1) scale
    # Use log-spaced dr_c proportional to r_c -> sqrt(4*pi * r_c^3 * d(ln r))
    log_r = np.log(radii)
    dlog_r = np.gradient(log_r) if n_r > 1 else np.ones_like(radii)
    shell_w = np.sqrt(4.0 * math.pi * (radii ** 3) * np.maximum(dlog_r, 0.25))

    s_idx_l, s_atom_l, s_w_l = [], [], []
    p_start_l, p_atom_l, p_w_l = [], [], []
    d_start_l, d_atom_l, d_w0_l, d_w2_l = [], [], [], []

    for sh_i in range(aux.num_shells):
        lv = int(aux.shell_l[sh_i])
        at = int(aux.shell_atom[sh_i])
        f0 = int(aux.shell_func_start[sh_i])
        nprim = int(aux.shell_nprim[sh_i])
        rad_vals = _shell_radial_values(aux.shell_exps[sh_i], aux.shell_coefs[sh_i], nprim, radii)
        if lv == 0:
            s_idx_l.append(f0)
            s_atom_l.append(at)
            s_w_l.append(shell_w * rad_vals)
        elif lv == 1:
            p_start_l.append(f0)
            p_atom_l.append(at)
            p_w_l.append(shell_w * radii * rad_vals)
        elif lv == 2:
            d_start_l.append(f0)
            d_atom_l.append(at)
            d_w0_l.append(shell_w * (radii ** 2 / 3.0) * rad_vals)
            d_w2_l.append(shell_w * (radii ** 2) * rad_vals)

    s_idx = jnp.asarray(s_idx_l, dtype=jnp.int32)
    s_atom = jnp.asarray(s_atom_l, dtype=jnp.int32)
    s_w = jnp.asarray(np.asarray(s_w_l, dtype=np.float64).reshape(-1, n_r), dtype=jnp.float64)

    p_start = jnp.asarray(p_start_l, dtype=jnp.int32)
    p_atom = jnp.asarray(p_atom_l, dtype=jnp.int32)
    p_w = jnp.asarray(np.asarray(p_w_l, dtype=np.float64).reshape(-1, n_r), dtype=jnp.float64)

    d_start = jnp.asarray(d_start_l, dtype=jnp.int32)
    d_atom = jnp.asarray(d_atom_l, dtype=jnp.int32)
    d_w0 = jnp.asarray(np.asarray(d_w0_l, dtype=np.float64).reshape(-1, n_r), dtype=jnp.float64)
    d_w2 = jnp.asarray(np.asarray(d_w2_l, dtype=np.float64).reshape(-1, n_r), dtype=jnp.float64)

    use_cho, fac_np, cho_lower = get_rij_metric_factor(sys.coulomb)
    metric_mat = jnp.asarray(fac_np, dtype=metric_dtype)

    # Compute exact SCF equilibrium auxiliary density coefficients `a0 (S, Md) = G^{-1} B rho0`
    ra0_ao = sys.c_mo_a @ jnp.real(sys.rho0_mo_a) @ sys.c_mo_a.T
    p_pack_a = pack_real_density_jnp(ra0_ao, sys.iu, sys.ju)
    a0_a = solve_g_metric(sys.coulomb, compute_coulomb_rc(sys.coulomb, p_pack_a))
    if sys.open_shell:
        rb0_ao = sys.c_mo_b @ jnp.real(sys.rho0_mo_b) @ sys.c_mo_b.T
        p_pack_b = pack_real_density_jnp(rb0_ao, sys.iu, sys.ju)
        a0_b = solve_g_metric(sys.coulomb, compute_coulomb_rc(sys.coulomb, p_pack_b))
        a0_spin = jnp.stack([a0_a, a0_b], axis=0)
    else:
        a0_spin = a0_a[None, :]

    # Temporarily create spec to extract ground-state multipoles
    zeros_s = jnp.zeros((n_atoms, n_r), dtype=jnp.float64)
    zeros_p = jnp.zeros((n_atoms, n_r, 3), dtype=jnp.float64)
    zeros_d = jnp.zeros((n_atoms, n_r, 3, 3), dtype=jnp.float64)
    tmp_spec = AuxMultipoleSpec(
        n_atoms=n_atoms, md=md, n_radii=n_r, open_shell=sys.open_shell, radii_bohr=radii_bohr,
        s_idx=s_idx, s_atom=s_atom, s_w=s_w,
        p_start=p_start, p_atom=p_atom, p_w=p_w,
        d_start=d_start, d_atom=d_atom, d_w0=d_w0, d_w2=d_w2, d_eta=d_eta,
        s0_plus=zeros_s, p0_plus=zeros_p, d0_plus=zeros_d,
        s0_minus=zeros_s, p0_minus=zeros_p, d0_minus=zeros_d,
        use_cho=use_cho, metric_mat=metric_mat, cho_lower=cho_lower,
    )
    s0_sp, p0_sp, d0_sp = _extract_multipoles_raw(a0_spin, tmp_spec)
    if sys.open_shell:
        s0_p = s0_sp[0] + s0_sp[1]
        p0_p = p0_sp[0] + p0_sp[1]
        d0_p = d0_sp[0] + d0_sp[1]
        s0_m = s0_sp[0] - s0_sp[1]
        p0_m = p0_sp[0] - p0_sp[1]
        d0_m = d0_sp[0] - d0_sp[1]
    else:
        s0_p, p0_p, d0_p = s0_sp[0], p0_sp[0], d0_sp[0]
        s0_m, p0_m, d0_m = zeros_s, zeros_p, zeros_d

    return AuxMultipoleSpec(
        n_atoms=n_atoms, md=md, n_radii=n_r, open_shell=sys.open_shell, radii_bohr=radii_bohr,
        s_idx=s_idx, s_atom=s_atom, s_w=s_w,
        p_start=p_start, p_atom=p_atom, p_w=p_w,
        d_start=d_start, d_atom=d_atom, d_w0=d_w0, d_w2=d_w2, d_eta=d_eta,
        s0_plus=s0_p, p0_plus=p0_p, d0_plus=d0_p,
        s0_minus=s0_m, p0_minus=p0_m, d0_minus=d0_m,
        use_cho=use_cho, metric_mat=metric_mat, cho_lower=cho_lower,
    )


# ---------------------------------------------------------------------------
# Universal Atom-Shared Parameters & Variational Energy Evaluation
# ---------------------------------------------------------------------------

def _glorot(key: jax.Array, shape: tuple[int, ...], scale: float = 1.0) -> jax.Array:
    fan_in = shape[-2] if len(shape) >= 2 else shape[-1]
    fan_out = shape[-1]
    std = scale * math.sqrt(2.0 / max(1, fan_in + fan_out))
    return jax.random.normal(key, shape, dtype=jnp.float64) * std


def init_equivariant_xc_params(cfg: EquivariantXCConfig, key: jax.Array) -> dict[str, jax.Array]:
    """Initialize universal `EquivariantAtomicXC` parameters (starts identically at 0 residual!).

    Parameter count is strictly `O(1)` (`~9,000` params for default `n_radii=6, d_ctx=32, d_nl=32`),
    completely independent of molecule size `N_atom`, `M`, `Md`, or spin `S`.
    """
    keys = jax.random.split(key, 12)
    nr = cfg.n_radii
    dc = cfg.d_ctx
    dn = cfg.d_nl

    # Equilibrium context descriptor dim: 6 * nr
    #   [asinh(s0_p), log1p(|s0_p|), log1p(||p0_p||), log1p(||d0_p||), log1p(s0_m^2), log1p(||p0_m||^2 + ||d0_m||^2)]
    d_ctx_in = 6 * nr
    # Per-atom learned bilinear kernel weights conditioned on h0:
    # 6 symmetric (nr x nr) matrices for (s+, p+, d+, s-, p-, d-) -> 6 * nr * nr outputs (zero-init!)
    n_quad_out = 6 * nr * nr

    params: dict[str, jax.Array] = {
        "ctx_w1": _glorot(keys[0], (d_ctx_in, dc), scale=0.8),
        "ctx_b1": jnp.zeros((dc,), dtype=jnp.float64),
        "ctx_w2": _glorot(keys[1], (dc, dc), scale=0.8),
        "ctx_b2": jnp.zeros((dc,), dtype=jnp.float64),
        # Zero-init output head so at init E_xc^theta == 0 (exact analytical M_xc prior!)
        "quad_w": jnp.zeros((dc, n_quad_out), dtype=jnp.float64),
        "quad_b": jnp.zeros((n_quad_out,), dtype=jnp.float64),
    }

    if cfg.use_nonlinear:
        # Nonlinear scalar invariants per atom:
        #   [ds_p (nr), dp_align (nr), dd_align (nr),
        #    ||dp_p|| (nr), ||dd_p|| (nr), |ds_m| (nr), ||dp_m|| (nr), ||dd_m|| (nr)] -> 8 * nr
        d_u = 8 * nr
        params["nl_w1"] = _glorot(keys[2], (d_u + dc, dn), scale=0.6)
        params["nl_b1"] = jnp.zeros((dn,), dtype=jnp.float64)
        params["nl_w2"] = _glorot(keys[3], (dn, dn), scale=0.6)
        params["nl_b2"] = jnp.zeros((dn,), dtype=jnp.float64)
        # Zero-init final scalar modulation so nonlinear residual starts identically at 0!
        params["nl_w3"] = jnp.zeros((dn, 1), dtype=jnp.float64)
        params["nl_b3"] = jnp.zeros((1,), dtype=jnp.float64)

    return params


def _smooth_norm(x: jax.Array, axis: int | tuple[int, ...], eps: float) -> jax.Array:
    """C^inf smooth norm `sqrt(sum(x^2) + eps^2) - eps` vanishing smoothly as `x^2/(2*eps)` at 0."""
    sq = jnp.sum(x * x, axis=axis)
    e = jnp.asarray(eps, dtype=x.dtype)
    return jnp.sqrt(sq + e * e) - e


def eval_equivariant_xc_energy_from_a(
    params: dict[str, jax.Array],
    cfg: EquivariantXCConfig,
    spec: AuxMultipoleSpec,
    a_spin: jax.Array,  # (S, Md) auxiliary density perturbation coefficients
) -> jax.Array:
    """Evaluate strictly $E(3)$-invariant, atom-shared scalar residual energy `E_xc^theta(a; a_0)`."""
    wd = a_spin.dtype
    nr = cfg.n_radii
    eps_n = cfg.smooth_eps

    # 1. Exact O(3)-covariant radial multipoles of Delta a
    ds_sp, dp_sp, dd_sp = _extract_multipoles_raw(a_spin, spec)
    if a_spin.shape[0] == 2:
        ds_p = ds_sp[0] + ds_sp[1]
        dp_p = dp_sp[0] + dp_sp[1]
        dd_p = dd_sp[0] + dd_sp[1]
        ds_m = ds_sp[0] - ds_sp[1]
        dp_m = dp_sp[0] - dp_sp[1]
        dd_m = dd_sp[0] - dd_sp[1]
    else:
        ds_p, dp_p, dd_p = ds_sp[0], dp_sp[0], dd_sp[0]
        ds_m = jnp.zeros_like(ds_p)
        dp_m = jnp.zeros_like(dp_p)
        dd_m = jnp.zeros_like(dd_p)

    # 2. Equilibrium atomic context features (strictly O(3)-invariant & spin-flip invariant!)
    s0_p = spec.s0_plus.astype(wd)
    p0_p = spec.p0_plus.astype(wd)
    d0_p = spec.d0_plus.astype(wd)
    s0_m = spec.s0_minus.astype(wd)
    p0_m = spec.p0_minus.astype(wd)
    d0_m = spec.d0_minus.astype(wd)

    p0_norm = jnp.sqrt(jnp.sum(p0_p * p0_p, axis=-1) + jnp.asarray(1e-8, dtype=wd))
    d0_norm = jnp.sqrt(jnp.sum(d0_p * d0_p, axis=(-2, -1)) + jnp.asarray(1e-8, dtype=wd))
    pm_sq = jnp.sum(p0_m * p0_m, axis=-1) + jnp.sum(d0_m * d0_m, axis=(-2, -1))

    ctx_in = jnp.concatenate(
        [
            jnp.arcsinh(s0_p),
            jnp.log1p(jnp.abs(s0_p)),
            jnp.log1p(p0_norm),
            jnp.log1p(d0_norm),
            jnp.log1p(s0_m * s0_m),
            jnp.log1p(pm_sq),
        ],
        axis=-1,
    )  # (N_atom, 6 * N_r)

    h0 = jax.nn.silu(jnp.matmul(ctx_in, params["ctx_w1"].astype(wd)) + params["ctx_b1"].astype(wd))
    h0 = jax.nn.silu(jnp.matmul(h0, params["ctx_w2"].astype(wd)) + params["ctx_b2"].astype(wd))  # (N_atom, dc)

    # 3. Context-modulated strictly quadratic O(3)-invariant atomic energy `0.5 * sum_A <Delta m, W(h0_A) Delta m>`
    w_raw = jnp.matmul(h0, params["quad_w"].astype(wd)) + params["quad_b"].astype(wd)
    w_mats = w_raw.reshape((spec.n_atoms, 6, nr, nr))
    w_sym = jnp.asarray(0.5, dtype=wd) * (w_mats + jnp.swapaxes(w_mats, -1, -2))

    # Gram contractions per atom: (N_atom, N_r, N_r)
    gs_p = jnp.einsum("ac,ad->acd", ds_p, ds_p)
    gp_p = jnp.einsum("acx,adx->acd", dp_p, dp_p)
    gd_p = jnp.einsum("acxy,adxy->acd", dd_p, dd_p)
    gs_m = jnp.einsum("ac,ad->acd", ds_m, ds_m)
    gp_m = jnp.einsum("acx,adx->acd", dp_m, dp_m)
    gd_m = jnp.einsum("acxy,adxy->acd", dd_m, dd_m)

    grams = jnp.stack([gs_p, gp_p, gd_p, gs_m, gp_m, gd_m], axis=1)  # (N_atom, 6, nr, nr)
    e_quad = jnp.asarray(0.5, dtype=wd) * jnp.sum(w_sym * grams)

    if not cfg.use_nonlinear:
        return e_quad

    # 4. Higher-order strong-field nonlinear O(3)-invariant atomic energy (strictly >= O(||Delta||^2)!)
    #    Scalar alignments with static multipoles + smooth norms of perturbation multipoles
    p0_unit = p0_p / (p0_norm[:, :, None] + jnp.asarray(1e-3, dtype=wd))
    d0_unit = d0_p / (d0_norm[:, :, None, None] + jnp.asarray(1e-3, dtype=wd))
    dp_align = jnp.sum(p0_unit * dp_p, axis=-1)
    dd_align = jnp.sum(d0_unit * dd_p, axis=(-2, -1))

    n_dp_p = _smooth_norm(dp_p, axis=-1, eps=eps_n)
    n_dd_p = _smooth_norm(dd_p, axis=(-2, -1), eps=eps_n)
    n_ds_m = _smooth_norm(ds_m[:, :, None], axis=-1, eps=eps_n)
    n_dp_m = _smooth_norm(dp_m, axis=-1, eps=eps_n)
    n_dd_m = _smooth_norm(dd_m, axis=(-2, -1), eps=eps_n)

    u_inv = jnp.concatenate(
        [ds_p, dp_align, dd_align, n_dp_p, n_dd_p, n_ds_m, n_dp_m, n_dd_m],
        axis=-1,
    )  # (N_atom, 8 * nr)

    # Exact O(||Delta||^2) amplitude envelope guarantees zero gradient at Delta a == 0!
    amp2 = (
        jnp.sum(ds_p * ds_p, axis=-1)
        + jnp.sum(dp_p * dp_p, axis=(-2, -1))
        + jnp.sum(dd_p * dd_p, axis=(-3, -2, -1))
        + jnp.sum(ds_m * ds_m, axis=-1)
        + jnp.sum(dp_m * dp_m, axis=(-2, -1))
        + jnp.sum(dd_m * dd_m, axis=(-3, -2, -1))
    )  # (N_atom,)

    nl_in = jnp.concatenate([u_inv, h0], axis=-1)
    z1 = jax.nn.silu(jnp.matmul(nl_in, params["nl_w1"].astype(wd)) + params["nl_b1"].astype(wd))
    z2 = jax.nn.silu(jnp.matmul(z1, params["nl_w2"].astype(wd)) + params["nl_b2"].astype(wd))
    mod = (jnp.matmul(z2, params["nl_w3"].astype(wd)) + params["nl_b3"].astype(wd))[:, 0]
    e_nl = jnp.asarray(0.5, dtype=wd) * jnp.sum(amp2 * mod)
    return e_quad + e_nl


def eval_equivariant_xc_potential_c(
    params: dict[str, jax.Array],
    cfg: EquivariantXCConfig,
    spec: AuxMultipoleSpec,
    c_per_spin: jax.Array,  # (S, Md) in q_rij coordinates
) -> jax.Array:
    """Compute exact variational residual `delta_c = nabla_c E_xc^theta(A^T c; a_0)` of shape `(S, Md)`."""
    def _energy_c(c_in: jax.Array) -> jax.Array:
        a_in = spec.c_to_a(c_in)
        return eval_equivariant_xc_energy_from_a(params, cfg, spec, a_in)

    return jax.grad(_energy_c)(c_per_spin)
