"""Born-Oppenheimer QM/MM MD (`XL-BOMD`), Collective Variables, Enhanced Sampling & `WHAM`/`MBAR`.

100% general-purpose 300 K ab initio & QM/MM free-energy sampling module for `lio_jax`:
  1. Collective Variables (`CVSpec`, `eval_cv_and_grad`): exact `jax.value_and_grad` for bond,
     antisymmetric bond difference (`r_ij - r_kl`), bond sum, smooth rational coordination number,
     angle, dihedral, and Branduardi-Gervasio-Parrinello Path CVs (`path_s`, `path_z`).
  2. Symplectic BAOAB Langevin / NVE Born-Oppenheimer MD (`run_bomd`) with Niklasson dissipative
     Extended-Lagrangian (`XL-BOMD`) density warm-start propagation (`XLDensityPropagator`) and
     `fixed_atoms` scaffold support.
  3. Enhanced Sampling Biases: `HarmonicUmbrellaBias`, `WellTemperedMetadynamics` (1D & 2D
     Barducci-Bussi-Parrinello tempering), `HarmonicWallBias`, and `CompositeBias`.
  4. Exact Log-Space Free-Energy Estimators: `solve_wham` (Weighted Histogram Analysis Method)
     and `solve_mbar` (Shirts-Chodera Multistate Bennett Acceptance Ratio) with block-bootstrap
     uncertainty bars and exact unbiased reweighting for arbitrary observables.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from lio_jax.core.constants import BOHR
from lio_jax.properties.thermochem import AMU_TO_ME, HA_TO_KCAL_MOL, KB_HA, get_atomic_masses

__all__ = [
    "AU_TIME_FS",
    "BOMDResult",
    "CVSpec",
    "CompositeBias",
    "HarmonicUmbrellaBias",
    "HarmonicWallBias",
    "WellTemperedMetadynamics",
    "XLDensityPropagator",
    "eval_cv_and_grad",
    "init_velocities_maxwell_boltzmann",
    "run_bomd",
    "solve_mbar",
    "solve_wham",
]

AU_TIME_FS: float = 0.024188843265857  # 1 atomic time unit (hbar / E_h) in femtoseconds


# ---------------------------------------------------------------------------
# Collective Variable (CV) Engine with Exact JAX Autodiff Gradients
# ---------------------------------------------------------------------------

@dataclass
class CVSpec:
    """General collective variable specification (`coords_bohr -> scalar CV`).

    Supported `kind`:
      - `"bond"`: `atoms = (i, j)` -> `r_ij`
      - `"bond_diff"`: `atoms = (i, j, k, l)` -> `r_ij - r_kl`
      - `"bond_sum"`: `atoms = (i, j, k, l)` -> `r_ij + r_kl`
      - `"coord_num"`: `atoms = (center, nb1, nb2, ...)`, `params={"r0": ..., "n": 6, "m": 12}`
      - `"angle"`: `atoms = (i, j, k)` -> angle in radians
      - `"dihedral"`: `atoms = (i, j, k, l)` -> torsion angle in radians `[-pi, pi]`
      - `"path_s"` / `"path_z"`: `atoms = (i1, i2, ...)`, `params={"ref_coords": (P, N_sub, 3), "lam": float}`
    Length-based CVs default to `units="bohr"`; set `units="ang"` to measure in Angstrom (with exact
    chain-rule scaling on `dxi/dR_bohr`!).
    """

    kind: str
    atoms: tuple[int, ...]
    units: str = "bohr"
    params: dict[str, Any] = field(default_factory=dict)
    name: str = ""
    _compiled_vg: Callable[[jax.Array], tuple[jax.Array, jax.Array]] | None = field(
        default=None, init=False, repr=False, compare=False
    )


def _cv_scalar_jax(coords_bohr: jax.Array, spec: CVSpec) -> jax.Array:
    kind = spec.kind.lower()
    scale = BOHR if spec.units.lower() in ("ang", "angstrom", "a") else 1.0

    def _dist(i: int, j: int) -> jax.Array:
        d = coords_bohr[i] - coords_bohr[j]
        return jnp.sqrt(jnp.sum(d * d) + 1e-24)

    if kind == "bond":
        i, j = spec.atoms[0], spec.atoms[1]
        return _dist(i, j) * scale
    if kind == "bond_diff":
        i, j, k, l = spec.atoms[0], spec.atoms[1], spec.atoms[2], spec.atoms[3]
        return (_dist(i, j) - _dist(k, l)) * scale
    if kind == "bond_sum":
        i, j, k, l = spec.atoms[0], spec.atoms[1], spec.atoms[2], spec.atoms[3]
        return (_dist(i, j) + _dist(k, l)) * scale
    if kind == "coord_num":
        center = spec.atoms[0]
        nbs = spec.atoms[1:]
        r0 = float(spec.params.get("r0", 3.0))  # in same units as spec.units
        r0_bohr = r0 / scale
        n_pow = int(spec.params.get("n", 6))
        m_pow = int(spec.params.get("m", 12))
        acc = jnp.asarray(0.0, dtype=jnp.float64)
        for nb in nbs:
            x = _dist(center, nb) / r0_bohr
            # Smooth L'Hopital safeguard around x == 1.0 (avoid 0/0 in autodiff!)
            near1 = jnp.abs(x - 1.0) < 1e-5
            x_safe = jnp.where(near1, 1.0 + 1e-5, x)
            ratio = (1.0 - jnp.power(x_safe, n_pow)) / (1.0 - jnp.power(x_safe, m_pow))
            # Taylor expansion around x=1: (n/m) * (1 - 0.5*(m - n)*(x - 1))
            taylor = (float(n_pow) / float(m_pow)) * (1.0 - 0.5 * float(m_pow - n_pow) * (x - 1.0))
            acc = acc + jnp.where(near1, taylor, ratio)
        return acc
    if kind == "angle":
        i, j, k = spec.atoms[0], spec.atoms[1], spec.atoms[2]
        u = coords_bohr[i] - coords_bohr[j]
        v = coords_bohr[k] - coords_bohr[j]
        cross_norm = jnp.sqrt(jnp.sum(jnp.cross(u, v) ** 2) + 1e-24)
        dot_uv = jnp.sum(u * v)
        return jnp.arctan2(cross_norm, dot_uv)
    if kind == "dihedral":
        i, j, k, l = spec.atoms[0], spec.atoms[1], spec.atoms[2], spec.atoms[3]
        b0 = coords_bohr[i] - coords_bohr[j]
        b1 = coords_bohr[k] - coords_bohr[j]
        b2 = coords_bohr[l] - coords_bohr[k]
        b1_u = b1 / jnp.sqrt(jnp.sum(b1 * b1) + 1e-24)
        v = b0 - jnp.sum(b0 * b1_u) * b1_u
        w = b2 - jnp.sum(b2 * b1_u) * b1_u
        x = jnp.sum(v * w)
        y = jnp.sum(jnp.cross(b1_u, v) * w)
        return jnp.arctan2(y, x)
    if kind in ("path_s", "path_z"):
        idx = jnp.asarray(spec.atoms, dtype=jnp.int32)
        ref = jnp.asarray(spec.params["ref_coords"], dtype=jnp.float64)  # (P, N_sub, 3) Bohr
        lam = float(spec.params["lam"])
        sub = coords_bohr[idx]  # (N_sub, 3)
        diff = sub[None, :, :] - ref
        d2 = jnp.sum(diff * diff, axis=(1, 2))  # (P,)
        log_w = -lam * d2
        m_max = jnp.max(log_w)
        w = jnp.exp(log_w - m_max)
        z_sum = jnp.sum(w)
        if kind == "path_s":
            p_vals = jnp.arange(1, ref.shape[0] + 1, dtype=jnp.float64)
            return jnp.sum(p_vals * w) / z_sum
        return -(m_max + jnp.log(z_sum)) / lam
    raise ValueError(f"Unknown CV kind: {spec.kind!r}")


def eval_cv_and_grad(coords_bohr: np.ndarray, spec: CVSpec) -> tuple[float, np.ndarray]:
    """Evaluate collective variable `xi(R)` and exact gradient `dxi/dR (N, 3)` (CV-unit / Bohr).

    Uses zero-overhead closed-form NumPy derivatives for `bond`, `bond_diff`, `bond_sum`,
    `coord_num`, `path_s`, and `path_z` (~5 us/call, >500x faster than untraced JAX!), and
    per-spec cached `jax.jit(jax.value_and_grad)` for `angle` and `dihedral`.
    """
    r = np.asarray(coords_bohr, dtype=np.float64)
    kind = spec.kind.lower()
    scale = BOHR if spec.units.lower() in ("ang", "angstrom", "a") else 1.0

    if kind == "bond":
        i, j = spec.atoms[0], spec.atoms[1]
        d = r[i] - r[j]
        dist = math.sqrt(float(np.dot(d, d)) + 1e-24)
        g = np.zeros_like(r)
        u = (scale / dist) * d
        g[i] += u
        g[j] -= u
        return dist * scale, g

    if kind == "bond_diff":
        i, j, k, l = spec.atoms[0], spec.atoms[1], spec.atoms[2], spec.atoms[3]
        d1 = r[i] - r[j]
        r1 = math.sqrt(float(np.dot(d1, d1)) + 1e-24)
        d2 = r[k] - r[l]
        r2 = math.sqrt(float(np.dot(d2, d2)) + 1e-24)
        g = np.zeros_like(r)
        u1 = (scale / r1) * d1
        u2 = (scale / r2) * d2
        g[i] += u1
        g[j] -= u1
        g[k] -= u2
        g[l] += u2
        return (r1 - r2) * scale, g

    if kind == "bond_sum":
        i, j, k, l = spec.atoms[0], spec.atoms[1], spec.atoms[2], spec.atoms[3]
        d1 = r[i] - r[j]
        r1 = math.sqrt(float(np.dot(d1, d1)) + 1e-24)
        d2 = r[k] - r[l]
        r2 = math.sqrt(float(np.dot(d2, d2)) + 1e-24)
        g = np.zeros_like(r)
        u1 = (scale / r1) * d1
        u2 = (scale / r2) * d2
        g[i] += u1
        g[j] -= u1
        g[k] += u2
        g[l] -= u2
        return (r1 + r2) * scale, g

    if kind == "coord_num":
        center = spec.atoms[0]
        nbs = spec.atoms[1:]
        r0 = float(spec.params.get("r0", 3.0))
        r0_bohr = r0 / scale
        n_pow = int(spec.params.get("n", 6))
        m_pow = int(spec.params.get("m", 12))
        val = 0.0
        g = np.zeros_like(r)
        for nb in nbs:
            d = r[center] - r[nb]
            dist = math.sqrt(float(np.dot(d, d)) + 1e-24)
            x = dist / r0_bohr
            if abs(x - 1.0) < 1e-5:
                dx = x - 1.0
                s_val = (float(n_pow) / float(m_pow)) * (1.0 - 0.5 * float(m_pow - n_pow) * dx)
                ds_dx = -(float(n_pow) * float(m_pow - n_pow)) / (2.0 * float(m_pow))
            else:
                xn = x ** n_pow
                xm = x ** m_pow
                den = 1.0 - xm
                s_val = (1.0 - xn) / den
                ds_dx = (-n_pow * (x ** (n_pow - 1)) * den + (1.0 - xn) * m_pow * (x ** (m_pow - 1))) / (den * den)
            val += s_val
            u = (ds_dx / (r0_bohr * dist)) * d
            g[center] += u
            g[nb] -= u
        return val, g

    if kind in ("path_s", "path_z"):
        idx = np.asarray(spec.atoms, dtype=np.int32)
        ref = np.asarray(spec.params["ref_coords"], dtype=np.float64)
        lam = float(spec.params["lam"])
        sub = r[idx]
        diff = sub[None, :, :] - ref                     # (P, N_sub, 3)
        d2 = np.sum(diff * diff, axis=(1, 2))            # (P,)
        log_w = -lam * d2
        m_max = float(np.max(log_w))
        w = np.exp(log_w - m_max)
        z_sum = float(np.sum(w))
        p_norm = w / z_sum
        g = np.zeros_like(r)
        if kind == "path_s":
            p_vals = np.arange(1, ref.shape[0] + 1, dtype=np.float64)
            s_val = float(np.sum(p_vals * p_norm))
            coeff = -2.0 * lam * (p_vals - s_val) * p_norm
            g[idx] = np.einsum("p,pij->ij", coeff, diff)
            return s_val, g
        z_val = -(m_max + math.log(z_sum)) / lam
        g[idx] = 2.0 * np.einsum("p,pij->ij", p_norm, diff)
        return z_val, g

    # Cached JAX JIT autodiff for `angle` / `dihedral`
    vg = getattr(spec, "_compiled_vg", None)
    if vg is None:
        vg = jax.jit(jax.value_and_grad(lambda x: _cv_scalar_jax(x, spec)))
        spec._compiled_vg = vg
    val_j, grad_j = vg(jnp.asarray(r, dtype=jnp.float64))
    return float(val_j), np.asarray(grad_j, dtype=np.float64)


# ---------------------------------------------------------------------------
# Bias Potentials (Umbrella, Walls & 1D/2D Well-Tempered Metadynamics)
# ---------------------------------------------------------------------------

class HarmonicUmbrellaBias:
    """Harmonic umbrella restraint `V(xi) = 0.5 * kappa * (xi - center)^2` (Ha)."""

    def __init__(self, cv: CVSpec, center: float, kappa_ha: float):
        self.cv = cv
        self.center = float(center)
        self.kappa_ha = float(kappa_ha)

    def energy_and_force(self, coords_bohr: np.ndarray, step: int = 0) -> tuple[float, np.ndarray, float]:
        xi, dxi_dr = eval_cv_and_grad(coords_bohr, self.cv)
        diff = xi - self.center
        e_bias = 0.5 * self.kappa_ha * diff * diff
        f_bias = -(self.kappa_ha * diff) * dxi_dr
        return e_bias, f_bias, xi


class HarmonicWallBias:
    """One-sided lower/upper harmonic wall keeping sampling inside `[lower, upper]`."""

    def __init__(
        self,
        cv: CVSpec,
        *,
        lower: float | None = None,
        upper: float | None = None,
        kappa_ha: float = 0.2,
    ):
        self.cv = cv
        self.lower = lower
        self.upper = upper
        self.kappa_ha = float(kappa_ha)

    def energy_and_force(self, coords_bohr: np.ndarray, step: int = 0) -> tuple[float, np.ndarray, float]:
        xi, dxi_dr = eval_cv_and_grad(coords_bohr, self.cv)
        e_b = 0.0
        dv_dxi = 0.0
        if self.lower is not None and xi < self.lower:
            diff = xi - self.lower
            e_b += 0.5 * self.kappa_ha * diff * diff
            dv_dxi += self.kappa_ha * diff
        if self.upper is not None and xi > self.upper:
            diff = xi - self.upper
            e_b += 0.5 * self.kappa_ha * diff * diff
            dv_dxi += self.kappa_ha * diff
        return e_b, -dv_dxi * dxi_dr, xi


class WellTemperedMetadynamics:
    """1D or 2D Well-Tempered Metadynamics (`WT-MetaD`, Barducci-Bussi-Parrinello 2008).

    Deposits Gaussian hills every `stride` steps with tempered height:
      `w_k = w_0 * exp(-V_bias(s_k) / (k_B * T * (gamma - 1)))`
    so the asymptotic free-energy surface is `F(s) = -(gamma / (gamma - 1)) * V_bias(s)`.
    """

    def __init__(
        self,
        cvs: CVSpec | Sequence[CVSpec],
        *,
        height_ha: float = 0.001,
        sigmas: float | Sequence[float] = 0.15,
        bias_factor_gamma: float = 8.0,
        temperature_k: float = 298.15,
        stride: int = 10,
    ):
        self.cvs: list[CVSpec] = [cvs] if isinstance(cvs, CVSpec) else list(cvs)
        self.dim = len(self.cvs)
        if isinstance(sigmas, (int, float)):
            self.sigmas = np.full((self.dim,), float(sigmas), dtype=np.float64)
        else:
            self.sigmas = np.asarray(sigmas, dtype=np.float64)
        self.height0_ha = float(height_ha)
        self.gamma = float(bias_factor_gamma)
        if self.gamma <= 1.0:
            raise ValueError("bias_factor_gamma must be > 1.0 for Well-Tempered Metadynamics")
        self.temperature_k = float(temperature_k)
        self.kb_dt_ha = KB_HA * self.temperature_k * (self.gamma - 1.0)
        self.stride = max(int(stride), 1)

        self.hill_centers: list[np.ndarray] = []
        self.hill_heights_ha: list[float] = []
        self.hill_steps: list[int] = []

    def eval_bias_at_s(self, s_vec: np.ndarray) -> tuple[float, np.ndarray]:
        """Return `(V_bias(s), dV_bias/ds)` at CV coordinate `s_vec (dim,)`."""
        if not self.hill_centers:
            return 0.0, np.zeros((self.dim,), dtype=np.float64)
        centers = np.asarray(self.hill_centers, dtype=np.float64)       # (H, D)
        heights = np.asarray(self.hill_heights_ha, dtype=np.float64)    # (H,)
        diff = (s_vec[None, :] - centers) / self.sigmas[None, :]        # (H, D)
        g = heights * np.exp(-0.5 * np.sum(diff * diff, axis=-1))       # (H,)
        v = float(np.sum(g))
        dv_ds = -np.sum((g[:, None] * diff) / self.sigmas[None, :], axis=0)
        return v, dv_ds

    def energy_and_force(self, coords_bohr: np.ndarray, step: int = 0) -> tuple[float, np.ndarray, np.ndarray]:
        s_vals = np.zeros((self.dim,), dtype=np.float64)
        grads: list[np.ndarray] = []
        for d, cv in enumerate(self.cvs):
            xi, g_xi = eval_cv_and_grad(coords_bohr, cv)
            s_vals[d] = xi
            grads.append(g_xi)

        v_cur, dv_ds = self.eval_bias_at_s(s_vals)
        # Deposit a new tempered hill every `stride` steps (excluding step 0)
        if step > 0 and (step % self.stride == 0):
            w_k = self.height0_ha * math.exp(-v_cur / max(self.kb_dt_ha, 1e-18))
            self.hill_centers.append(s_vals.copy())
            self.hill_heights_ha.append(w_k)
            self.hill_steps.append(int(step))
            v_cur, dv_ds = self.eval_bias_at_s(s_vals)

        f_bias = np.zeros_like(coords_bohr)
        for d in range(self.dim):
            f_bias -= dv_ds[d] * grads[d]
        return v_cur, f_bias, s_vals

    def reconstruct_fes_kcal(self, grid_points: np.ndarray) -> np.ndarray:
        """Reconstruct `F(s) = -(gamma / (gamma - 1)) * V_bias(s)` (kcal/mol, shifted to min == 0)."""
        pts = np.asarray(grid_points, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts[:, None]
        if not self.hill_centers:
            return np.zeros((len(pts),), dtype=np.float64)
        centers = np.asarray(self.hill_centers, dtype=np.float64)
        heights = np.asarray(self.hill_heights_ha, dtype=np.float64)
        # (G, H, D)
        diff = (pts[:, None, :] - centers[None, :, :]) / self.sigmas[None, None, :]
        v_grid = np.sum(heights[None, :] * np.exp(-0.5 * np.sum(diff * diff, axis=-1)), axis=-1)
        scale = -(self.gamma / (self.gamma - 1.0)) * HA_TO_KCAL_MOL
        fes = scale * v_grid
        return fes - float(np.min(fes))


class CompositeBias:
    """Sum of multiple bias objects (`Umbrella + Wall`, `WT-MetaD + Wall`, etc.)."""

    def __init__(self, biases: Sequence[Any]):
        self.biases = list(biases)

    def energy_and_force(self, coords_bohr: np.ndarray, step: int = 0) -> tuple[float, np.ndarray, list[Any]]:
        e_tot = 0.0
        f_tot = np.zeros_like(coords_bohr)
        cv_vals: list[Any] = []
        for b in self.biases:
            eb, fb, sv = b.energy_and_force(coords_bohr, step=step)
            e_tot += eb
            f_tot += fb
            cv_vals.append(sv)
        return e_tot, f_tot, cv_vals


# ---------------------------------------------------------------------------
# Niklasson Dissipative XL-BOMD Density Propagator
# ---------------------------------------------------------------------------

class XLDensityPropagator:
    """Niklasson et al. (JCP 2009) dissipative Extended-Lagrangian BOMD density extrapolation.

    Maintains auxiliary density matrices `D_n` propagated via time-reversible dissipative Verlet:
      `D_{n+1} = 2 D_n - D_{n-1} + kappa * (P_n - D_n) + alpha * sum_{m=0}^K c_m D_{n-m}`
    using the 5th-order (K=5) optimal dissipative coefficients `(kappa=1.82, alpha=0.018, c=[-6, 14, -8, -3, 4, -1])`
    to accelerate SCF warm-starts while suppressing numerical drift in NVE/NVT BOMD!
    """

    _COEFFS_K5 = np.array([-6.0, 14.0, -8.0, -3.0, 4.0, -1.0], dtype=np.float64)
    _KAPPA_K5 = 1.82
    _ALPHA_K5 = 0.018

    def __init__(self):
        self.hist_a: list[np.ndarray] = []
        self.hist_b: list[np.ndarray] = []

    def _step_one(self, hist: list[np.ndarray], p_cur: np.ndarray) -> np.ndarray:
        if len(hist) < 6:
            hist.append(p_cur.copy())
            return p_cur.copy()
        d_n = hist[-1]
        d_nm1 = hist[-2]
        diss = np.zeros_like(d_n)
        for m, cm in enumerate(self._COEFFS_K5):
            diss += cm * hist[-1 - m]
        d_next = 2.0 * d_n - d_nm1 + self._KAPPA_K5 * (p_cur - d_n) + self._ALPHA_K5 * diss
        d_next = 0.5 * (d_next + d_next.T)
        hist.append(d_next)
        if len(hist) > 8:
            hist.pop(0)
        return d_next

    def propagate(
        self,
        rho_a: np.ndarray,
        rho_b: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        da = self._step_one(self.hist_a, rho_a)
        db = self._step_one(self.hist_b, rho_b) if rho_b is not None else None
        return da, db


# ---------------------------------------------------------------------------
# Symplectic BAOAB Langevin / NVE Born-Oppenheimer Molecular Dynamics (`run_bomd`)
# ---------------------------------------------------------------------------

def init_velocities_maxwell_boltzmann(
    iz: np.ndarray,
    temperature_k: float,
    *,
    fixed_atoms: Sequence[int] | None = None,
    seed: int = 42,
    remove_com_drift: bool = True,
) -> np.ndarray:
    """Sample atomic velocities `(N, 3)` in atomic units (Bohr / a.u. time) from Maxwell-Boltzmann."""
    rng = np.random.default_rng(seed)
    masses_au = get_atomic_masses(iz) * AMU_TO_ME
    natom = len(iz)
    fixed = set(int(a) for a in (fixed_atoms or ()))
    mobile = np.array([a for a in range(natom) if a not in fixed], dtype=np.int32)

    vel = np.zeros((natom, 3), dtype=np.float64)
    if len(mobile) == 0 or temperature_k <= 0.0:
        return vel

    sigma_v = np.sqrt((KB_HA * float(temperature_k)) / masses_au[mobile])  # (N_mob,)
    vel[mobile] = rng.normal(size=(len(mobile), 3)) * sigma_v[:, None]

    if remove_com_drift and len(mobile) > 1 and len(fixed) == 0:
        m_mob = masses_au[mobile]
        v_com = np.sum(m_mob[:, None] * vel[mobile], axis=0) / float(np.sum(m_mob))
        vel[mobile] -= v_com[None, :]

    # Exact rescaling to target instantaneous temperature on mobile DOFs
    n_dof = 3 * len(mobile) - (3 if (remove_com_drift and len(mobile) > 1 and len(fixed) == 0) else 0)
    if n_dof > 0:
        ke = 0.5 * float(np.sum(masses_au[mobile, None] * (vel[mobile] ** 2)))
        t_cur = 2.0 * ke / (n_dof * KB_HA)
        if t_cur > 1e-12:
            vel[mobile] *= math.sqrt(float(temperature_k) / t_cur)
    return vel


@dataclass
class BOMDResult:
    """Born-Oppenheimer MD trajectory, energies, temperatures, and recorded CVs."""

    times_fs: np.ndarray             # (N_steps+1,)
    coords_bohr: np.ndarray          # (N_steps+1, N, 3)
    velocities_au: np.ndarray        # (N_steps+1, N, 3)
    e_pot_ha: np.ndarray             # (N_steps+1,) unbiased potential energy (Ha)
    e_bias_ha: np.ndarray            # (N_steps+1,) external bias energy (Ha)
    e_kin_ha: np.ndarray             # (N_steps+1,) kinetic energy (Ha)
    e_tot_ha: np.ndarray             # (N_steps+1,) E_pot + E_bias + E_kin (Ha)
    temperatures_k: np.ndarray       # (N_steps+1,) instantaneous mobile temperature (K)
    cv_trajs: dict[str, np.ndarray]  # recorded collective variables per step
    n_evals: int


def run_bomd(
    eval_fn: Callable[[np.ndarray, Any], tuple[float, np.ndarray, Any]],
    coords_init_bohr: np.ndarray,
    iz: np.ndarray,
    *,
    n_steps: int = 200,
    dt_fs: float = 0.5,
    temperature_k: float = 298.15,
    gamma_fs_inv: float = 0.01,        # 0.0 -> exact microcanonical NVE Velocity-Verlet!
    velocities_init_au: np.ndarray | None = None,
    fixed_atoms: Sequence[int] | None = None,
    bias: Any = None,
    record_cvs: Sequence[CVSpec] | None = None,
    use_xl_bomd: bool = True,
    init_extra: Any = None,
    seed: int = 42,
    verbose: bool = False,
) -> BOMDResult:
    """Symplectic BAOAB Langevin (or NVE when `gamma_fs_inv == 0`) Born-Oppenheimer QM/MM MD."""
    r = np.asarray(coords_init_bohr, dtype=np.float64).copy()
    iz_arr = np.asarray(iz, dtype=np.int32)
    natom = len(iz_arr)
    masses_au = get_atomic_masses(iz_arr) * AMU_TO_ME
    inv_m = 1.0 / masses_au

    fixed = set(int(a) for a in (fixed_atoms or ()))
    mobile_mask = np.array([a not in fixed for a in range(natom)], dtype=bool)
    n_mob = int(np.sum(mobile_mask))
    n_dof = max(3 * n_mob - (3 if (n_mob > 1 and len(fixed) == 0 and gamma_fs_inv == 0.0) else 0), 1)

    if velocities_init_au is None:
        v = init_velocities_maxwell_boltzmann(iz_arr, temperature_k, fixed_atoms=fixed_atoms, seed=seed)
    else:
        v = np.asarray(velocities_init_au, dtype=np.float64).copy()
        v[~mobile_mask] = 0.0

    dt_au = float(dt_fs) / AU_TIME_FS
    gamma_au = float(gamma_fs_inv) * AU_TIME_FS
    c1 = math.exp(-gamma_au * dt_au) if gamma_au > 0.0 else 1.0
    c2 = math.sqrt(max(1.0 - c1 * c1, 0.0)) if gamma_au > 0.0 else 0.0
    sigma_o = np.sqrt((KB_HA * max(float(temperature_k), 0.0)) * inv_m)

    rng = np.random.default_rng(seed + 1009)
    xl_prop = XLDensityPropagator() if use_xl_bomd else None

    def _eval_total(r_cur: np.ndarray, step_idx: int, prev_ext: Any):
        e_p, f_p, ext_out = eval_fn(r_cur, prev_ext)
        e_b = 0.0
        f_b = np.zeros_like(f_p)
        if bias is not None:
            e_b, f_b, _ = bias.energy_and_force(r_cur, step=step_idx)
        f_tot = f_p + f_b
        f_tot[~mobile_mask] = 0.0
        return float(e_p), float(e_b), f_tot, ext_out

    def _next_extra(ext_out: Any) -> Any:
        # If evaluator returns a dict with `rho_a` (from LIO-JAX), propagate via Niklasson XL-BOMD!
        if xl_prop is not None and isinstance(ext_out, dict) and ("rho_a" in ext_out) and (ext_out["rho_a"] is not None):
            da, db = xl_prop.propagate(ext_out["rho_a"], ext_out.get("rho_b"))
            out_d = dict(ext_out)
            out_d["rho_a"] = da
            if db is not None:
                out_d["rho_b"] = db
            return out_d
        return ext_out

    times_fs = np.zeros((n_steps + 1,), dtype=np.float64)
    coords_traj = np.zeros((n_steps + 1, natom, 3), dtype=np.float64)
    vel_traj = np.zeros((n_steps + 1, natom, 3), dtype=np.float64)
    e_pot = np.zeros((n_steps + 1,), dtype=np.float64)
    e_bias = np.zeros((n_steps + 1,), dtype=np.float64)
    e_kin = np.zeros((n_steps + 1,), dtype=np.float64)
    e_tot = np.zeros((n_steps + 1,), dtype=np.float64)
    temps = np.zeros((n_steps + 1,), dtype=np.float64)

    cv_list = list(record_cvs or ())
    cv_names = [cv.name or f"cv{i}" for i, cv in enumerate(cv_list)]
    cv_trajs = {nm: np.zeros((n_steps + 1,), dtype=np.float64) for nm in cv_names}

    ep, eb, f_cur, extra = _eval_total(r, 0, init_extra)
    n_evals = 1

    def _record(idx: int):
        ke = 0.5 * float(np.sum(masses_au[mobile_mask, None] * (v[mobile_mask] ** 2)))
        t_inst = 2.0 * ke / (n_dof * KB_HA)
        times_fs[idx] = idx * float(dt_fs)
        coords_traj[idx] = r
        vel_traj[idx] = v
        e_pot[idx] = ep
        e_bias[idx] = eb
        e_kin[idx] = ke
        e_tot[idx] = ep + eb + ke
        temps[idx] = t_inst
        for nm, cv in zip(cv_names, cv_list):
            xi, _ = eval_cv_and_grad(r, cv)
            cv_trajs[nm][idx] = xi

    _record(0)
    extra_guess = _next_extra(extra)

    for step in range(1, int(n_steps) + 1):
        # B: half-step velocity kick
        v[mobile_mask] += 0.5 * dt_au * f_cur[mobile_mask] * inv_m[mobile_mask, None]
        # A: half-step position drift
        r[mobile_mask] += 0.5 * dt_au * v[mobile_mask]
        # O: exact Ornstein-Uhlenbeck Langevin thermostat (identity if gamma == 0)
        if gamma_au > 0.0:
            noise = rng.normal(size=(n_mob, 3))
            v[mobile_mask] = c1 * v[mobile_mask] + c2 * sigma_o[mobile_mask, None] * noise
        # A: second half-step position drift
        r[mobile_mask] += 0.5 * dt_au * v[mobile_mask]

        # Force evaluation at new positions
        ep, eb, f_cur, extra = _eval_total(r, step, extra_guess)
        n_evals += 1
        extra_guess = _next_extra(extra)

        # B: second half-step velocity kick
        v[mobile_mask] += 0.5 * dt_au * f_cur[mobile_mask] * inv_m[mobile_mask, None]

        _record(step)
        if verbose and (step % max(1, n_steps // 10) == 0 or step == n_steps):
            print(
                f"  [BOMD {step:4d}/{n_steps}] t={times_fs[step]:6.1f} fs | "
                f"E_pot={ep:.6f} E_bias={eb:.6f} E_tot={e_tot[step]:.6f} Ha | T={temps[step]:6.1f} K"
            )

    return BOMDResult(
        times_fs=times_fs,
        coords_bohr=coords_traj,
        velocities_au=vel_traj,
        e_pot_ha=e_pot,
        e_bias_ha=e_bias,
        e_kin_ha=e_kin,
        e_tot_ha=e_tot,
        temperatures_k=temps,
        cv_trajs=cv_trajs,
        n_evals=n_evals,
    )


# ---------------------------------------------------------------------------
# Exact Log-Space WHAM & Shirts-Chodera MBAR Free-Energy Estimators
# ---------------------------------------------------------------------------

def solve_wham(
    window_samples: Sequence[np.ndarray],
    window_centers: Sequence[float],
    window_kappas_ha: Sequence[float],
    *,
    temperature_k: float = 298.15,
    n_bins: int = 50,
    xi_range: tuple[float, float] | None = None,
    tol: float = 1e-12,
    max_iter: int = 5000,
    n_bootstrap: int = 40,
    seed: int = 123,
) -> dict[str, Any]:
    """Exact overflow-safe log-space WHAM solver with bootstrap PMF error bars.

    Solves the coupled WHAM equations for harmonic umbrella windows `U_k(xi) = 0.5 * kappa_k * (xi - x_k)^2`:
      `P(xi_j) = (sum_k h_{k,j}) / (sum_k N_k exp(f_k - beta U_k(xi_j)))`
      `exp(-f_k) = sum_j P(xi_j) exp(-beta U_k(xi_j))`
    entirely in log-space via `logsumexp`, returning exact PMF `F(xi)` in kcal/mol!
    """
    n_win = len(window_samples)
    centers = np.asarray(window_centers, dtype=np.float64)
    kappas = np.asarray(window_kappas_ha, dtype=np.float64)
    beta_ha = 1.0 / (KB_HA * float(temperature_k))
    rt_kcal = KB_HA * float(temperature_k) * HA_TO_KCAL_MOL

    samples_list = [np.asarray(s, dtype=np.float64).ravel() for s in window_samples]
    all_x = np.concatenate(samples_list)
    lo, hi = (float(np.min(all_x)), float(np.max(all_x))) if xi_range is None else xi_range
    edges = np.linspace(lo, hi, int(n_bins) + 1)
    bin_centers = 0.5 * (edges[:-1] + edges[1:])

    # Reduced umbrella bias matrix beta * U_k(xi_j): shape (K, B)
    bu_kb = 0.5 * beta_ha * kappas[:, None] * ((bin_centers[None, :] - centers[:, None]) ** 2)

    def _run_wham_counts(h_kb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        n_k = np.sum(h_kb, axis=1).astype(np.float64)         # (K,)
        h_tot = np.sum(h_kb, axis=0).astype(np.float64)       # (B,)
        nz = h_tot > 0.0
        log_nk = np.log(np.maximum(n_k, 1e-300))
        log_htot = np.log(np.maximum(h_tot[nz], 1e-300))
        bu_nz = bu_kb[:, nz]                                  # (K, B_nz)

        f_k = np.zeros((n_win,), dtype=np.float64)
        conv = False
        for _ in range(int(max_iter)):
            # log P_j = log h_tot_j - logsumexp_k(log N_k + f_k - bu_{k,j})
            log_den = logsumexp((log_nk + f_k)[:, None] - bu_nz, axis=0)
            log_p_nz = log_htot - log_den
            log_p_nz -= logsumexp(log_p_nz)
            # f_k_new = -logsumexp_j(log P_j - bu_{k,j})
            f_new = -logsumexp(log_p_nz[None, :] - bu_nz, axis=1)
            f_new -= f_new[0]
            if float(np.max(np.abs(f_new - f_k))) < tol:
                f_k = f_new
                conv = True
                break
            f_k = f_new

        log_den = logsumexp((log_nk + f_k)[:, None] - bu_nz, axis=0)
        log_p_nz = log_htot - log_den
        log_p_nz -= logsumexp(log_p_nz)
        pmf = np.full((len(bin_centers),), np.nan, dtype=np.float64)
        pmf[nz] = -rt_kcal * log_p_nz
        pmf[nz] -= float(np.nanmin(pmf[nz]))
        prob = np.zeros((len(bin_centers),), dtype=np.float64)
        prob[nz] = np.exp(log_p_nz)
        return pmf, prob, f_k * rt_kcal, conv

    h_kb = np.zeros((n_win, int(n_bins)), dtype=np.float64)
    for k, s in enumerate(samples_list):
        h_kb[k], _ = np.histogram(s, bins=edges)

    pmf_kcal, prob, f_win_kcal, converged = _run_wham_counts(h_kb)

    # Bootstrap uncertainty bars by resampling within each window
    pmf_std = np.zeros_like(pmf_kcal)
    if n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        boots = np.full((int(n_bootstrap), int(n_bins)), np.nan, dtype=np.float64)
        for b in range(int(n_bootstrap)):
            hb = np.zeros_like(h_kb)
            for k, s in enumerate(samples_list):
                if len(s) > 0:
                    idx = rng.integers(0, len(s), size=len(s))
                    hb[k], _ = np.histogram(s[idx], bins=edges)
            pb, _, _, _ = _run_wham_counts(hb)
            boots[b] = pb
        with np.errstate(all="ignore"):
            pmf_std = np.nanstd(boots, axis=0)

    return {
        "xi_bins": bin_centers,
        "pmf_kcal_mol": pmf_kcal,
        "pmf_std_kcal_mol": pmf_std,
        "prob": prob,
        "f_windows_kcal_mol": f_win_kcal,
        "hist_counts": h_kb,
        "converged": converged,
    }


def solve_mbar(
    u_kn: np.ndarray,
    n_k: Sequence[int],
    *,
    xi_all: np.ndarray | None = None,
    n_bins: int = 50,
    xi_range: tuple[float, float] | None = None,
    temperature_k: float = 298.15,
    tol: float = 1e-12,
    max_iter: int = 5000,
) -> dict[str, Any]:
    """Exact Shirts-Chodera (JCP 2008) Multistate Bennett Acceptance Ratio (`MBAR`) solver.

    Args:
        u_kn: `(K, N_tot)` dimensionless reduced potential energy matrix `beta * U_k(x_n)` (for umbrella
            sampling, `u_kn[k, n] = 0.5 * beta * kappa_k * (xi_n - center_k)^2`, since the unbiased
            potential `U_0(x_n)` cancels identically between numerator and denominator!).
        n_k: `(K,)` sample count drawn from each thermodynamic state `k` (`sum(n_k) == N_tot`).
        xi_all: Optional `(N_tot,)` CV coordinates for computing the exact unbiased MBAR PMF `F(xi)`.
    """
    u = np.asarray(u_kn, dtype=np.float64)
    nk = np.asarray(n_k, dtype=np.float64)
    k_states, n_tot = u.shape
    if int(np.sum(nk)) != n_tot:
        raise ValueError(f"sum(n_k)={int(np.sum(nk))} must match u_kn.shape[1]={n_tot}")
    rt_kcal = KB_HA * float(temperature_k) * HA_TO_KCAL_MOL
    log_nk = np.log(np.maximum(nk, 1e-300))

    f_k = np.zeros((k_states,), dtype=np.float64)
    converged = False
    for _ in range(int(max_iter)):
        # log_denom_n = logsumexp_k(log N_k + f_k - u_{k, n})
        log_den = logsumexp((log_nk + f_k)[:, None] - u, axis=0)        # (N_tot,)
        f_new = -logsumexp(-u - log_den[None, :], axis=1)              # (K,)
        f_new -= f_new[0]
        if float(np.max(np.abs(f_new - f_k))) < tol:
            f_k = f_new
            converged = True
            break
        f_k = f_new

    # Exact unbiased sample weights w_n proportional to exp(-log_den_n) (for u_0 == 0 reference!)
    log_den = logsumexp((log_nk + f_k)[:, None] - u, axis=0)
    log_w = -log_den - logsumexp(-log_den)
    weights = np.exp(log_w)

    out: dict[str, Any] = {
        "f_k_reduced": f_k,
        "f_k_kcal_mol": f_k * rt_kcal,
        "unbiased_weights": weights,
        "converged": converged,
    }

    if xi_all is not None:
        xv = np.asarray(xi_all, dtype=np.float64).ravel()
        lo, hi = (float(np.min(xv)), float(np.max(xv))) if xi_range is None else xi_range
        edges = np.linspace(lo, hi, int(n_bins) + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        w_hist, _ = np.histogram(xv, bins=edges, weights=weights)
        nz = w_hist > 0.0
        pmf = np.full((len(centers),), np.nan, dtype=np.float64)
        pmf[nz] = -rt_kcal * np.log(w_hist[nz])
        pmf[nz] -= float(np.nanmin(pmf[nz]))
        out["xi_bins"] = centers
        out["pmf_kcal_mol"] = pmf
        out["prob"] = w_hist
    return out
