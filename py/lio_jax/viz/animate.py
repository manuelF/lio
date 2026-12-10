"""Real-time TD-DFT charge & electron-density animation toolkit for `lio_jax.viz`.

Two clean stages (decoupled so GPU JAX simulation and matplotlib/ffmpeg rendering can run
in the same or separate Python environments):

  1. `--mode simulate`: Runs `GL4-HybridRIJ-XC` (`fp32_ns64`, loading or training a cached
     checkpoint) for 10,000+ exact-step equivalents and extracts:
       - Exact Mulliken atomic charge shifts `Delta q_A(t)` & open-shell spin shifts `Delta s_A(t)`
       - Induced 3D electric dipole `Delta mu(t)` & applied laser waveform `E(t)`
       - Column-integrated real-space quantum electron density difference `Delta Sigma(u, v, t)`
         evaluated from LIO's exact Gaussian AO basis across 7 planes spanning the molecular slab
         (capturing both in-plane sigma and out-of-plane pi / transition-metal 3d orbitals!)
       - Exact worst-case FP64 quantum invariants (`trace_err_max`, `idempotency_max`)
     Saves a compact `.npz` animation bundle.

  2. `--mode render`: Reads the `.npz` bundle (zero JAX imports!) and renders a cinema-grade
     1280x720 30 fps H.264 `.mp4`, an optimized looping `.gif`, and keyframe preview `.png`s
     using multiprocessing + `matplotlib` + `ffmpeg`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "ATOM_SIZE_BASE",
    "BOHR_TO_ANG",
    "COV_RADII_ANG",
    "CPK_COLOR",
    "FS_PER_AU",
    "Z_TO_SYM",
    "compute_view_frame",
    "detect_bonds_and_fragments",
    "main",
    "run_render",
    "run_simulation",
]

BOHR_TO_ANG = 0.529177210903
FS_PER_AU = 0.024188843265857

COV_RADII_ANG: dict[int, float] = {
    1: 0.35, 6: 0.77, 7: 0.75, 8: 0.73, 12: 1.41, 15: 1.07, 16: 1.02, 17: 0.99, 26: 1.32,
}
Z_TO_SYM: dict[int, str] = {
    1: "H", 6: "C", 7: "N", 8: "O", 12: "Mg", 15: "P", 16: "S", 17: "Cl", 26: "Fe",
}
CPK_COLOR: dict[int, str] = {
    1: "#E5E7EB",
    6: "#94A3B8",
    7: "#38BDF8",
    8: "#F87171",
    12: "#22C55E",
    15: "#FB923C",
    16: "#FACC15",
    17: "#4ADE80",
    26: "#F59E0B",
}
ATOM_SIZE_BASE: dict[int, float] = {
    1: 28.0, 6: 72.0, 7: 82.0, 8: 84.0, 12: 195.0, 15: 110.0, 16: 105.0, 17: 165.0, 26: 210.0,
}


# ---------------------------------------------------------------------------
# Molecular geometry, bonding, fragment detection, and plane alignment
# ---------------------------------------------------------------------------

def detect_bonds_and_fragments(coords_ang: np.ndarray, iz: np.ndarray, case_name: str) -> dict[str, Any]:
    """Detect covalent + metal-coordination bonds and chemically meaningful fragments."""
    n = len(iz)
    d = np.linalg.norm(coords_ang[:, None, :] - coords_ang[None, :, :], axis=-1)
    cov_bonds: list[tuple[int, int]] = []
    coord_bonds: list[tuple[int, int]] = []
    fe_indices = np.where((iz == 26) | (iz == 12))[0]
    fe_idx = int(fe_indices[0]) if len(fe_indices) > 0 else -1
    metal_cut = 2.38 if (fe_idx >= 0 and int(iz[fe_idx]) == 12) else 2.45

    for i in range(n):
        for j in range(i + 1, n):
            if i == fe_idx or j == fe_idx:
                if d[i, j] < metal_cut:
                    coord_bonds.append((i, j))
                continue
            if case_name == "crambin" and int(iz[i]) == 16 and int(iz[j]) == 16 and d[i, j] < 2.50:
                coord_bonds.append((i, j))
                cov_bonds.append((i, j))
                continue
            r_cut = 1.24 * (COV_RADII_ANG.get(int(iz[i]), 0.80) + COV_RADII_ANG.get(int(iz[j]), 0.80))
            if 0.4 < d[i, j] < r_cut:
                cov_bonds.append((i, j))

    # Connected components of covalent graph (excluding Fe)
    adj: dict[int, list[int]] = {i: [] for i in range(n)}
    for i, j in cov_bonds:
        adj[i].append(j)
        adj[j].append(i)
    seen = set([fe_idx] if fe_idx >= 0 else [])
    comps: list[list[int]] = []
    for i in range(n):
        if i in seen:
            continue
        q, comp = [i], []
        seen.add(i)
        while q:
            cur = q.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        comps.append(sorted(comp))

    fragments: list[tuple[str, list[int], str]] = []
    if case_name == "hcl":
        cl_idx = [int(i) for i in range(n) if int(iz[i]) == 17]
        h_idx = [int(i) for i in range(n) if int(iz[i]) == 1]
        if cl_idx:
            fragments.append(("Chlorine (Cl)", cl_idx, "#34D399"))
        if h_idx:
            fragments.append(("Hydrogen (H)", h_idx, "#38BDF8"))
    elif case_name == "heme" and fe_idx >= 0:
        fragments.append(("Fe(II) Center", [fe_idx], "#F59E0B"))
        for cp in comps:
            if len(cp) == 2 and set(iz[cp].tolist()) == {7, 8}:
                fragments.append(("Axial NO", cp, "#38BDF8"))
            elif len(cp) <= 12:
                fragments.append(("Axial His", cp, "#A78BFA"))
            else:
                fragments.append(("Porphyrin Ring", cp, "#34D399"))
    elif case_name == "chlorophyll" and fe_idx >= 0:
        fragments.append(("Mg²⁺ Center", [fe_idx], "#22C55E"))
        # Partition chlorin macrocycle (N4 + 2-hop core), oxygens/carbonyl/ester groups, and peripheral sidechains
        n4_set = {j if i == fe_idx else i for (i, j) in coord_bonds}
        core_set: set[int] = set(n4_set)
        front = set(n4_set)
        for _ in range(2):
            nxt: set[int] = set()
            for u in front:
                for nb in adj[u]:
                    if nb != fe_idx and int(iz[nb]) in (6, 7) and nb not in core_set:
                        nxt.add(nb)
            core_set |= nxt
            front = nxt
        oxy_set: set[int] = {int(i) for i in range(n) if int(iz[i]) == 8}
        for oi in list(oxy_set):
            for nb in adj[oi]:
                if nb not in core_set and nb != fe_idx:
                    oxy_set.add(nb)
        for ci in list(oxy_set):
            for nb in adj[ci]:
                if int(iz[nb]) == 1 and nb not in core_set:
                    oxy_set.add(nb)
        rest_set = [i for i in range(n) if i != fe_idx and i not in core_set and i not in oxy_set]
        fragments.append(("Chlorin Macrocycle", sorted(core_set), "#34D399"))
        if oxy_set:
            fragments.append(("E-Ring & Ester O", sorted(oxy_set), "#F59E0B"))
        if rest_set:
            fragments.append(("Vinyl & Sidechains", sorted(rest_set), "#38BDF8"))
    elif case_name == "crambin":
        # Partition 642-atom globular protein into 3x S-S Disulfide Bridges + 3 spatial domains along principal axis u
        heavy_idx = np.where(iz > 1)[0]
        h_cen = np.mean(coords_ang[heavy_idx], axis=0)
        _, _, vt = np.linalg.svd(coords_ang[heavy_idx] - h_cen[None, :], full_matrices=False)
        u_proj = (coords_ang - h_cen[None, :]) @ vt[0]

        ss_heavy: set[int] = set(int(i) for i in np.where(iz == 16)[0])
        for s_i in list(ss_heavy):
            for nb in adj[s_i]:
                if int(iz[nb]) > 1:
                    ss_heavy.add(int(nb))
        rem_heavy = sorted([int(i) for i in heavy_idx if int(i) not in ss_heavy], key=lambda i: float(u_proj[i]))
        n_rem = len(rem_heavy)
        c1, c2 = n_rem // 3, (2 * n_rem) // 3
        dom_sets: list[set[int]] = [
            set(ss_heavy),
            set(rem_heavy[:c1]),
            set(rem_heavy[c1:c2]),
            set(rem_heavy[c2:]),
        ]
        atom_dom: dict[int, int] = {}
        for d_i, ds in enumerate(dom_sets):
            for a_i in ds:
                atom_dom[a_i] = d_i
        for h_i in np.where(iz == 1)[0]:
            h_int = int(h_i)
            assigned = 1
            for nb in adj[h_int]:
                if int(nb) in atom_dom:
                    assigned = atom_dom[int(nb)]
                    break
            dom_sets[assigned].add(h_int)
        fragments = [
            ("3× S–S Bridges", sorted(dom_sets[0]), "#FACC15"),
            ("N-Term / α1 Lobe", sorted(dom_sets[1]), "#34D399"),
            ("Central α2 Core", sorted(dom_sets[2]), "#38BDF8"),
            ("C-Term / β-Sheet", sorted(dom_sets[3]), "#A78BFA"),
        ]
    else:
        # Sort components by heavy-atom count descending; highlight top 4 groups
        comps_sorted = sorted(comps, key=lambda c: (-int(np.sum(iz[c] > 1)), -len(c)))
        if case_name == "gfp77":
            # Group chromophore/largest rings + key catalytic pocket residues
            palette = ["#34D399", "#F59E0B", "#38BDF8", "#A78BFA"]
            labels = ["Chromophore Core", "Pocket Res. A", "Pocket Res. B", "Pocket Res. C"]
            for idx_c in range(min(3, len(comps_sorted))):
                fragments.append((labels[idx_c], comps_sorted[idx_c], palette[idx_c]))
            rest = [a for c in comps_sorted[3:] for a in c]
            if rest:
                fragments.append(("Surrounding Pocket", rest, palette[3]))
        else:
            palette = ["#34D399", "#F59E0B", "#38BDF8", "#A78BFA"]
            for idx_c, cp in enumerate(comps_sorted[:4]):
                fragments.append((f"Fragment {idx_c + 1}", cp, palette[idx_c]))

    return {
        "cov_bonds": np.asarray(cov_bonds, dtype=np.int32).reshape((-1, 2)),
        "coord_bonds": np.asarray(coord_bonds, dtype=np.int32).reshape((-1, 2)),
        "fragments": fragments,
        "fe_idx": fe_idx,
    }


def compute_view_frame(
    coords_bohr: np.ndarray,
    iz: np.ndarray,
    case_name: str,
    tilt_deg: float = 14.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute an orthonormal molecular view frame `(origin_bohr, u_vec, v_vec, w_vec)`.

    For Heme, aligns `(u, v)` to the planar porphyrin ring (heavy atoms in the largest
    macrocycle) and tilts slightly around `u` by `tilt_deg` so the axial His-Fe-NO axis is
    visually distinct instead of eclipsing Fe!
    """
    coords_ang = coords_bohr * BOHR_TO_ANG
    meta = detect_bonds_and_fragments(coords_ang, iz, case_name)
    if case_name == "hcl":
        origin = np.mean(coords_bohr, axis=0)
        u = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return origin, u, v, w
    elif case_name == "chlorophyll" and meta["fe_idx"] >= 0:
        # Chlorophyll a is pre-aligned with Mg at origin, Q_y along +X, Q_x along +Y, and macrocycle in XY
        origin = coords_bohr[meta["fe_idx"]].copy()
        u = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    elif case_name == "heme" and meta["fe_idx"] >= 0:
        porph_atoms = [a for name, idx, _ in meta["fragments"] if "Porphyrin" in name for a in idx]
        ring_heavy = [a for a in porph_atoms if iz[a] > 1]
        pts = coords_bohr[ring_heavy]
        origin = coords_bohr[meta["fe_idx"]].copy()
        centered = pts - origin[None, :]
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        u, v, w = vt[0], vt[1], vt[2]
        # Orient w so axial NO points toward viewer (+w)
        no_atoms = [a for name, idx, _ in meta["fragments"] if "NO" in name for a in idx]
        if no_atoms:
            no_vec = np.mean(coords_bohr[no_atoms], axis=0) - origin
            if np.dot(no_vec, w) < 0:
                w = -w
                v = -v
    else:
        heavy = coords_bohr[iz > 1] if np.any(iz > 1) else coords_bohr
        origin = np.mean(heavy, axis=0)
        _, _, vt = np.linalg.svd(heavy - origin[None, :], full_matrices=False)
        u, v, w = vt[0], vt[1], vt[2]

    # Ensure right-handed orthonormal basis
    if np.dot(np.cross(u, v), w) < 0:
        w = -w

    # Apply subtle tilt around `u` so axial/out-of-plane groups are clearly readable
    th = np.deg2rad(tilt_deg)
    v_t = np.cos(th) * v + np.sin(th) * w
    w_t = -np.sin(th) * v + np.cos(th) * w
    return origin, u / np.linalg.norm(u), v_t / np.linalg.norm(v_t), w_t / np.linalg.norm(w_t)


# ---------------------------------------------------------------------------
# Stage 1: GPU Neural RT-TDDFT Simulation + Charge & Real-Space Density Extraction
# ---------------------------------------------------------------------------

def _eval_ao_basis_at_points_gpu(
    pts_bohr: Any,  # jax.Array (P, 3) float32
    ao_basis: Any,
    rqm_bohr: np.ndarray,
    normalize: bool,
) -> Any:
    """Evaluate contracted Gaussian AO basis `phi(r)` of shape `(P, M)` in float32 on GPU."""
    import jax
    import jax.numpy as jnp

    from lio_jax.core.constants import INV_SQRT3

    sh_centers = rqm_bohr[ao_basis.shell_atom]
    k_max = ao_basis.shell_exps.shape[1]

    def _pack_l(lv: int):
        idx = np.where(ao_basis.shell_l == lv)[0]
        if len(idx) == 0:
            return (
                jnp.zeros((0, 3), dtype=jnp.float32),
                jnp.zeros((0, k_max), dtype=jnp.float32),
                jnp.zeros((0, k_max), dtype=jnp.float32),
                jnp.zeros((0, k_max), dtype=bool),
            )
        nprims = ao_basis.shell_nprim[idx]
        mask = np.arange(k_max)[None, :] < nprims[:, None]
        return (
            jnp.asarray(sh_centers[idx], dtype=jnp.float32),
            jnp.asarray(ao_basis.shell_exps[idx], dtype=jnp.float32),
            jnp.asarray(ao_basis.shell_coefs[idx], dtype=jnp.float32),
            jnp.asarray(mask, dtype=bool),
        )

    s_args = _pack_l(0)
    p_args = _pack_l(1)
    d_args = _pack_l(2)
    eta = jnp.asarray(INV_SQRT3 if normalize else 1.0, dtype=jnp.float32)

    @jax.jit
    def _eval_blk(pts):
        p_len = pts.shape[0]
        parts = []

        def _rad(ctr, exps, cofs, mask):
            v = pts[:, None, :] - ctr[None, :, :]
            d2 = jnp.sum(v * v, axis=-1)
            expon = d2[:, :, None] * exps[None, :, :]
            keep = mask[None, :, :] & (expon < 24.0)
            safe_e = jnp.minimum(expon, 40.0)
            t = jnp.sum(jnp.where(keep, cofs[None, :, :] * jnp.exp(-safe_e), 0.0), axis=-1)
            return v, t

        if s_args[0].shape[0] > 0:
            _, ts = _rad(*s_args)
            parts.append(ts)
        if p_args[0].shape[0] > 0:
            vp, tp = _rad(*p_args)
            parts.append((vp * tp[:, :, None]).reshape((p_len, p_args[0].shape[0] * 3)))
        if d_args[0].shape[0] > 0:
            vd, td = _rad(*d_args)
            vx, vy, vz = vd[..., 0], vd[..., 1], vd[..., 2]
            phi_d = jnp.stack(
                [
                    eta * td * vx * vx,
                    td * vx * vy,
                    eta * td * vy * vy,
                    td * vx * vz,
                    td * vy * vz,
                    eta * td * vz * vz,
                ],
                axis=-1,
            ).reshape((p_len, d_args[0].shape[0] * 6))
            parts.append(phi_d)
        return jnp.concatenate(parts, axis=-1)

    return _eval_blk(pts_bohr)


def run_simulation(args: argparse.Namespace) -> Path:
    """Build generalized first-principles GL4-IP propagator, roll out long TD-DFT, and save `.npz` bundle."""
    import dataclasses
    import gc
    import time

    import jax
    import jax.numpy as jnp

    from lio_jax.dynamics.tddft_mo import (
        PulseParams,
        compute_filon_field_matrix,
        eval_pulse_waveform,
        prepare_tddft_system,
    )
    from lio_jax.ml.model import (
        ActiveSpaceSpec,
        ModelConfig,
        build_streaming_field_nodes,
        build_sym_modes,
        count_params,
        init_unitary_params,
        prepare_fast_tddft_propagator,
        unitary_step_orbital,
    )
    from lio_jax.properties.population import compute_mulliken_charges

    case = args.case
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_crpa = bool(getattr(args, "use_crpa", False))
    crpa_dress_dipole = not bool(getattr(args, "no_crpa_dress_dipole", False))
    xc_mode_arg = str(getattr(args, "xc_mode", "auto"))
    q_dtype_arg = str(getattr(args, "q_dtype", "auto"))

    if case == "heme":
        case_dir = Path("test/LIO_test/23_Heme_TDDFT").resolve()
        inp_name, xyz_name, basis_file, int_basis = "heme_td.in", "heme.xyz", "DZVP", None
        dt_fine = 0.004
        k_roll = args.macro_k if args.macro_k > 0 else 50
        n_exact_steps = args.n_exact_steps if args.n_exact_steps > 0 else 24000
        fort_ms_per_step = 181.87
        title = "64-Atom Open-Shell Fe(II)-Porphyrin-His-NO Heme (UKS S=2, 264 Ha)"
    elif case == "gfp77":
        case_dir = Path("test/LIO_test/22_GFP77_TDDFT_QMMM").resolve()
        inp_name, xyz_name, basis_file, int_basis = "gfp77_td.in", "gfp77.xyz", None, True
        dt_fine = 0.01
        k_roll = args.macro_k if args.macro_k > 0 else 20
        n_exact_steps = args.n_exact_steps if args.n_exact_steps > 0 else 10000
        fort_ms_per_step = 94.26
        title = "28,272-Atom Solvated GFP Chromophore QM/MM (84 QM + 28,188 MM)"
    elif case == "hcl":
        case_dir = Path("test/LIO_test/07_TDDFTHCL").resolve()
        inp_name, xyz_name, basis_file, int_basis = "chloride.in", "chloride.xyz", None, True
        dt_fine = 0.004
        k_roll = args.macro_k if args.macro_k > 0 else 50
        n_exact_steps = args.n_exact_steps if args.n_exact_steps > 0 else 1000000
        fort_ms_per_step = 0.12106
        title = "2-Atom Open-Shell HCl (07_TDDFTHCL · UKS M=21, Full R=21)"
    elif case == "chlorophyll":
        case_dir = Path("test/LIO_test/25_Chlorophyll_TDDFT").resolve()
        inp_name, xyz_name, basis_file, int_basis = "chlorophyll_td.in", "chlorophyll.xyz", None, True
        dt_fine = 0.004
        k_roll = args.macro_k if args.macro_k > 0 else 50
        n_exact_steps = args.n_exact_steps if args.n_exact_steps > 0 else 500000
        fort_ms_per_step = 254.88  # Measured exact full-space M=766 lio_jax ms/step on RTX 3080 Ti
        title = "82-Atom Photosynthesis Chlorophyll a (Mg-Chlorin · Qy||X, Qx||Y · RKS M=766)"
    elif case == "crambin":
        case_dir = Path("test/LIO_test/24_Crambin_TDDFT").resolve()
        inp_name, xyz_name, basis_file, int_basis = "crambin_td.in", "crambin.xyz", None, True
        dt_fine = 0.004
        k_roll = args.macro_k if args.macro_k > 0 else 50
        n_exact_steps = args.n_exact_steps if args.n_exact_steps > 0 else 10000
        fort_ms_per_step = 12192.25  # Measured exact full-space M=5,559 lio_jax ms/step on RTX 3080 Ti
        if use_crpa:
            title = "642-Atom Crambin (M=5,559, R=256 · Exact M_xc + cRPA)"
        else:
            title = "642-Atom Crambin (M=5,559, R=256 · Exact M_xc Unscreened)"
    else:
        raise ValueError(f"Unsupported case: {case}")

    dt_macro = dt_fine * k_roll
    n_macro = n_exact_steps // k_roll
    n_frames = min(args.n_frames, n_macro)
    frame_stride = max(1, n_macro // n_frames)

    print(f"\n================ FIRST-PRINCIPLES TD-DFT ANIMATION SIMULATOR: {case.upper()} ================", flush=True)
    print(f"  Target: {n_exact_steps:,d} exact steps (K={k_roll}x, {n_macro} macro-steps, dT={dt_macro:.3f} a.u., T={n_exact_steps*dt_fine*FS_PER_AU:.2f} fs)", flush=True)

    # 1-2. Build generalized zero-training propagator (cached first-principles operators for 642-atom Crambin)
    t0 = time.perf_counter()
    sc_act_np: np.ndarray | None = None
    xc_mode_eff = xc_mode_arg
    q_dtype_eff = q_dtype_arg
    if case == "crambin":
        from lio_jax.core.basis import load_basis_sets
        from lio_jax.core.config import LioConfig
        from lio_jax.interfaces.input_parser import read_namelist_file, read_xyz_coords
        from lio_jax.ml.model import GL_C1 as _GL_C1
        from lio_jax.ml.model import GL_C2 as _GL_C2

        q_cache_p = out_dir / "crambin_qrij_r256_fp32.npz"
        mxc_cache_p = out_dir / "crambin_mxc_fp32.npz"
        crpa_cache_p = out_dir / "crambin_crpa_r128.npz"
        basis_cache_p = out_dir / "crambin_anim_basis_cache.npz"
        scf_cache_p = out_dir / "crambin_scf_cache.npz"
        if not (q_cache_p.exists() and mxc_cache_p.exists()):
            raise FileNotFoundError(f"Expected cached {q_cache_p.name} and {mxc_cache_p.name} for Crambin animation")
        if use_crpa and not crpa_cache_p.exists():
            raise FileNotFoundError(f"Expected cached {crpa_cache_p.name} for Crambin cRPA animation")

        cfg_lio = read_namelist_file(case_dir / inp_name, LioConfig())
        geom = read_xyz_coords(case_dir / xyz_name, natom=cfg_lio.natom, nsol=cfg_lio.nsol)
        ao_basis, _ = load_basis_sets(
            geom.iz, basis_set=cfg_lio.basis_set, fitting_set=cfg_lio.fitting_set,
            int_basis=cfg_lio.int_basis, normalize=cfg_lio.norm, workdir=case_dir,
        )
        rqm_bohr = np.asarray(geom.rqm, dtype=np.float64)
        iz = np.asarray(geom.iz, dtype=np.int32)
        func_atom = np.asarray(ao_basis.func_atom, dtype=np.int32)
        normalize_flag = bool(cfg_lio.norm)

        q_c = np.load(q_cache_p)
        lo_c, hi_c, nco_c = int(q_c["lo"]), int(q_c["hi"]), int(q_c["nco"])
        r_c = hi_c - lo_c
        eps_a = np.asarray(q_c["eps_a"], dtype=np.float64)
        q_f32_np = np.asarray(q_c["q_rij"], dtype=np.float32)
        if q_f32_np.ndim == 2:
            q_f32_np = q_f32_np[None, :, :]

        if basis_cache_p.exists():
            bc = np.load(basis_cache_p)
            c_act_np = np.asarray(bc["c_act"], dtype=np.float32)
            sc_act_np = np.asarray(bc["sc_act"], dtype=np.float32)
            q0_mull = np.asarray(bc["q0_mull"], dtype=np.float64)
            print(f"  [1/4] Loaded cached Crambin basis & active MOs in {time.perf_counter() - t0:.2f}s (M={ao_basis.num_functions}, R={r_c})", flush=True)
        else:
            rho_scf_np = np.asarray(np.load(scf_cache_p)["rho_a"], dtype=np.float64)
            sys_cr = prepare_tddft_system(
                case_dir, inp_name, xyz_name,
                basis_file=basis_file, int_basis=int_basis,
                sign=-1.0, xc_float32=True, name=case,
                skip_scf_with_rho=(rho_scf_np, None),
            )
            s_mat_cr = np.asarray(sys_cr.s_mat, dtype=np.float64)
            c_mo_cr = np.asarray(sys_cr.c_mo_a, dtype=np.float64)
            c_act_np = c_mo_cr[:, lo_c:hi_c][None, :, :].astype(np.float32)
            sc_act_np = (s_mat_cr @ c_mo_cr[:, lo_c:hi_c])[None, :, :].astype(np.float32)
            q0_mull, _ = compute_mulliken_charges(ao_basis, iz, s_mat_cr, rho_scf_np, None)
            np.savez(basis_cache_p, c_act=c_act_np, sc_act=sc_act_np, q0_mull=q0_mull)
            print(f"  [1/4] Built & cached Crambin active basis ({basis_cache_p.name}) in {time.perf_counter() - t0:.2f}s", flush=True)
            del sys_cr, s_mat_cr, c_mo_cr, rho_scf_np
            jax.clear_caches()
            gc.collect()

        iu_r, ju_r = np.triu_indices(r_c)
        eps_act = jnp.asarray(eps_a[lo_c:hi_c][None, :], dtype=jnp.float64)
        omega_c = eps_act[:, :, None] - eps_act[:, None, :]
        sign_val = -1.0
        _ph_c = lambda tau: jnp.exp((1j * sign_val) * omega_c * tau)
        hx_c = 0.5 * omega_c * dt_macro
        sm_c = jnp.abs(hx_c) < 1e-4
        sinc_c = jnp.where(sm_c, 1.0 - hx_c * hx_c / 6.0, jnp.sin(jnp.where(sm_c, 1.0, hx_c)) / jnp.where(sm_c, 1.0, hx_c))
        rho0_c = np.zeros((1, r_c, r_c), dtype=np.complex128)
        for idx_o in range(nco_c - lo_c):
            rho0_c[0, idx_o, idx_o] = 2.0

        q_dtype_eff = "fp16" if q_dtype_arg in ("auto", "fp16") else q_dtype_arg
        if q_dtype_eff == "fp16":
            rs_c = np.maximum(np.max(np.abs(q_f32_np), axis=-1), 1e-12) / np.float32(32768.0)
            q_j = jnp.asarray(np.clip(q_f32_np / rs_c[:, :, None], -65504.0, 65504.0).astype(np.float16), dtype=jnp.float16)
            qs_j = jnp.asarray(rs_c, dtype=jnp.float32)
        else:
            q_j = jnp.asarray(q_f32_np, dtype=jnp.float32)
            qs_j = None
        del q_f32_np

        m_c = np.load(mxc_cache_p)
        m_xc_j = jnp.asarray(np.asarray(m_c["m_xc"], dtype=np.float32), dtype=jnp.float32)
        m_xc_scale_j = (
            jnp.asarray(np.asarray(m_c["m_xc_scale"], dtype=np.float32), dtype=jnp.float32)
            if "m_xc_scale" in m_c.files
            else None
        )
        mxc_build_s = float(m_c["build_wall_s"]) if "build_wall_s" in m_c.files else 77.59

        dip_mo_use = np.asarray(q_c["dip_mo_act"], dtype=np.float64)
        if dip_mo_use.ndim == 3:
            dip_mo_use = dip_mo_use[None, :, :, :]
        u_crpa_j: jax.Array | None = None
        crpa_rank_eff = 0
        if use_crpa:
            cr_c = np.load(crpa_cache_p)
            u_crpa_j = jnp.asarray(np.asarray(cr_c["u_scr"], dtype=np.float32), dtype=jnp.float32)
            crpa_rank_eff = int(u_crpa_j.shape[1])
            if crpa_dress_dipole:
                dip_mo_use = np.asarray(cr_c["dip_mo_dressed"], dtype=np.float64)
                if dip_mo_use.ndim == 3:
                    dip_mo_use = dip_mo_use[None, :, :, :]

        space = ActiveSpaceSpec(
            m_full=int(eps_a.shape[0]), lo=lo_c, hi=hi_c, open_shell=False,
            occ_scale=2.0, nco_a=nco_c, nco_b=nco_c, eps=eps_act,
            rho0=jnp.asarray(rho0_c, dtype=jnp.complex128),
            dip_mo=jnp.asarray(dip_mo_use, dtype=jnp.float64),
            dip0_debye=jnp.asarray(q_c["dip0_debye"], dtype=jnp.float64),
            dip_factor=float(q_c["dip_factor"]), omega_mat=omega_c,
            q_rij=q_j, triu_i=jnp.asarray(iu_r, dtype=jnp.int32),
            triu_j=jnp.asarray(ju_r, dtype=jnp.int32),
            triu_mult=jnp.asarray(np.where(iu_r == ju_r, 1.0, 2.0), dtype=jnp.float64),
            half_phase=_ph_c(0.5 * dt_macro), p_c1_half=_ph_c(0.5 * _GL_C1 * dt_macro),
            p_c12_half=_ph_c(0.5 * (_GL_C2 - _GL_C1) * dt_macro),
            p_mtau1=_ph_c(-(_GL_C1 - 0.5) * dt_macro), p_mtau2=_ph_c(-(_GL_C2 - 0.5) * dt_macro),
            p_q1_ip=_ph_c(+0.25 * dt_macro), p_q2_ip=_ph_c(-0.25 * dt_macro),
            sinc_half=sinc_c, q_rij_scale=qs_j,
            m_xc_aux=m_xc_j, m_xc_aux_scale=m_xc_scale_j, u_crpa_scr=u_crpa_j,
        ).with_dt(dt_macro, sign_val)
        cfg = ModelConfig(
            n_spin=1, r_dim=r_c, dt_macro=dt_macro, sign=sign_val, md_aux=space.md_aux,
            k_modes=0, d_hidden=0, n_bilinear=0, n_lie=0, d_mem=0,
            use_exact_hartree=True, use_gl4=True, use_nonlinear=False, use_aux_xc=False,
            n_sq=3, precision="fp32_psi64",
            use_analytic_xc=True, use_crpa_screening=use_crpa,
        )
        params = init_unitary_params(cfg, jax.random.PRNGKey(0))
        xc_mode_eff = "aux_kernel"
        setup_wall_s = mxc_build_s + (270.42 if use_crpa else 0.0)
        method_label = (
            f"GL4-IP Exact M_xc + cRPA (rank={crpa_rank_eff}, 0 trained)"
            if use_crpa
            else "GL4-IP Exact M_xc (0 trained)"
        )
        print(
            f"  [2/4] Loaded first-principles Crambin operators: Q_rij({q_dtype_eff}, {tuple(space.q_rij.shape)}), "
            f"M_xc{tuple(m_xc_j.shape)}, cRPA={use_crpa} (rank={crpa_rank_eff}), params={count_params(params)}",
            flush=True,
        )
        s_mat_np = np.zeros((0, 0), dtype=np.float64)
    else:
        sys = prepare_tddft_system(
            case_dir, inp_name, xyz_name,
            basis_file=basis_file, int_basis=int_basis,
            sign=-1.0, xc_float32=(case != "hcl"), name=case,
        )
        t_scf_s = time.perf_counter() - t0
        print(f"  [1/4] SCF + canonical MOs ready in {t_scf_s:.2f}s (M={sys.m}, Md={sys.md}, open={sys.open_shell})", flush=True)

        rqm_bohr = np.asarray(sys.geom.rqm, dtype=np.float64)
        iz = np.asarray(sys.geom.iz, dtype=np.int32)
        ao_basis = sys.ao_basis
        func_atom = np.asarray(ao_basis.func_atom, dtype=np.int32)
        s_mat_np = np.asarray(sys.s_mat, dtype=np.float64)
        normalize_flag = bool(sys.cfg.norm)

        # Ground-state Mulliken charges for reference
        ra0_ao = np.asarray(sys.c_mo_a) @ np.real(np.asarray(sys.rho0_mo_a)) @ np.asarray(sys.c_mo_a).T
        rb0_ao = (
            np.asarray(sys.c_mo_b) @ np.real(np.asarray(sys.rho0_mo_b)) @ np.asarray(sys.c_mo_b).T
            if sys.open_shell
            else None
        )
        q0_mull, s0_mull = compute_mulliken_charges(ao_basis, iz, s_mat_np, ra0_ao, rb0_ao)

        # Build generalized zero-training first-principles propagator!
        ehrenfest_flag = bool(getattr(args, "ehrenfest", False))
        vib_cache_arg = str(getattr(args, "vib_cache", "")).strip()
        vib_loaded = None
        vib_active_win = None
        if ehrenfest_flag and vib_cache_arg and Path(vib_cache_arg).is_file():
            from lio_jax.dynamics.ehrenfest import load_vibronic_model
            vib_loaded = load_vibronic_model(vib_cache_arg)
            vib_active_win = vib_loaded.active_window
        aw_arg = str(getattr(args, "active_window", "")).strip()
        if vib_active_win is None and aw_arg:
            lo_s, hi_s = aw_arg.split(",")
            vib_active_win = (int(lo_s), int(hi_s))
        need_build_vib = ehrenfest_flag and (vib_loaded is None)
        space, cfg, params, prep_info = prepare_fast_tddft_propagator(
            sys, dt_macro,
            active_window=vib_active_win,
            xc_mode=xc_mode_arg,
            use_crpa=use_crpa,
            crpa_dress_dipole=crpa_dress_dipole,
            q_dtype=q_dtype_arg,
            precision="auto",
            free_sys_caches=(not need_build_vib),
        )
        lo_w, hi_w = space.lo, space.hi
        c_act_np = (
            np.stack([np.asarray(sys.c_mo_a[:, lo_w:hi_w]), np.asarray(sys.c_mo_b[:, lo_w:hi_w])], axis=0)
            if sys.open_shell
            else np.asarray(sys.c_mo_a[:, lo_w:hi_w])[None, :, :]
        )  # (S, M, R)
        sign_val = sys.sign
        xc_mode_eff = str(prep_info["xc_mode"])
        q_dtype_eff = str(prep_info["q_dtype"])
        setup_wall_s = t_scf_s + float(prep_info["total_prepare_s"])
        xc_tag = "Exact-MO PBE" if xc_mode_eff == "exact_mo" else ("Exact M_xc" if xc_mode_eff == "aux_kernel" else xc_mode_eff)
        method_label = f"GL4-IP {xc_tag}" + (" + cRPA" if cfg.use_crpa_screening else "") + " (0 trained)"
        print(
            f"  [2/4] Built first-principles propagator in {prep_info['total_prepare_s']:.2f}s "
            f"(active=[{lo_w},{hi_w}) R={space.r_dim}, xc={xc_mode_eff} [{prep_info['xc_kernel_build_s']:.2f}s], "
            f"Q_rij({q_dtype_eff}) [{prep_info['q_rij_build_s']:.2f}s], prec={cfg.precision}, params={prep_info['n_params']})",
            flush=True,
        )
        if need_build_vib:
            from lio_jax.dynamics.ehrenfest import build_vibronic_model, save_vibronic_model
            vib_loaded = build_vibronic_model(
                sys, space, cfg, params,
                n_modes=(None if case == "hcl" else int(getattr(args, "n_vib_modes", 8))),
                free_sys_xc_during_build=(sys.m > 150),
                verbose=True,
            )
            if vib_cache_arg:
                save_vibronic_model(vib_cache_arg, vib_loaded)
        del sys
        jax.clear_caches()
        gc.collect()

    heavy_dev = (space.q_rij, space.m_xc_aux, space.k_xc_mo, space.u_crpa_scr)
    space_noheavy = dataclasses.replace(
        space,
        q_rij=jnp.zeros((space.n_spin, 0, 1), dtype=space.q_rij.dtype),
        m_xc_aux=None,
        k_xc_mo=None,
        u_crpa_scr=None,
    )

    # 3. Design an in-plane laser pulse aligned with the molecular ring!
    origin_bohr, u_vec, v_vec, w_vec = compute_view_frame(rqm_bohr, iz, case, tilt_deg=(14.0 if case == "heme" else 8.0))
    t_total_au = n_macro * dt_macro
    pol = 0.78 * u_vec + 0.62 * v_vec
    pol = pol / np.linalg.norm(pol)
    if args.pulse == "kick":
        if case == "hcl":
            # Exact same broadband diagonal kick used in the 1M-step Fortran & Exact JAX ground-truth run!
            pulse = PulseParams.gaussian_kick((0.02, 0.015, 0.01), t0=0.20, sigma=0.012, t_start=0.0, t_end=0.40, windowed=True)
            pulse_desc = f"Diagonal Kick (Σ+Π) + {t_total_au * FS_PER_AU:.2f} fs Free Evolution"
        elif case == "chlorophyll":
            amp_mag_k = 0.005 if bool(getattr(args, "ehrenfest", False)) else 0.012
            amp_vec = tuple((amp_mag_k * pol).tolist())
            pulse = PulseParams.gaussian_kick(amp_vec, t0=0.20, sigma=0.012, t_start=0.0, t_end=0.40, windowed=True)
            pulse_desc = (
                f"In-Plane Qy+Qx Kick + {t_total_au * FS_PER_AU:.1f} fs 300K Ehrenfest"
                if bool(getattr(args, "ehrenfest", False))
                else f"In-Plane Qy+Qx Kick + {t_total_au * FS_PER_AU:.1f} fs Free"
            )
        elif case == "crambin":
            from lio_jax.core.config import LioConfig
            from lio_jax.dynamics.tddft import load_td_fields
            from lio_jax.interfaces.input_parser import read_namelist_file
            cfg_p = read_namelist_file(case_dir / inp_name, LioConfig())
            pulse = PulseParams.from_lio_field_spec(load_td_fields(cfg_p, case_dir))
            pulse_desc = f"3D Optical Kick + {t_total_au * FS_PER_AU:.1f} fs Free"
        else:
            amp_mag_k = 0.004 if bool(getattr(args, "ehrenfest", False)) else 0.025
            amp_vec = tuple((amp_mag_k * pol).tolist())
            t0_k = min(2.0, 0.06 * t_total_au) if bool(getattr(args, "ehrenfest", False)) else (0.06 * t_total_au)
            pulse = PulseParams.gaussian_kick(
                amp_vec, t0=t0_k, sigma=0.025, t_start=0.0, t_end=t0_k + 0.5,
                windowed=bool(getattr(args, "ehrenfest", False)),
            )
            pulse_desc = (
                f"Broadband In-Plane Kick + {t_total_au * FS_PER_AU:.1f} fs Coupled Ehrenfest"
                if bool(getattr(args, "ehrenfest", False))
                else "Broadband In-Plane Gaussian Kick"
            )
    elif args.pulse == "long_pump":
        # Few-cycle ~2 fs broadband visible-UV pump cleanly windowed to 0 after 2.2 fs -> 21+ fs free evolution!
        omega_ha = 0.145 if case == "heme" else 0.135
        amp_mag = 0.018 if case == "heme" else 0.020
        amp_vec = tuple((amp_mag * pol).tolist())
        sig_p = min(10.0, 0.03 * t_total_au)
        t0_p = min(45.0, 0.08 * t_total_au)
        t_end_p = t0_p + 4.5 * sig_p
        pulse = PulseParams(
            amp_xyz=jnp.asarray([amp_vec], dtype=jnp.float64),
            t0=jnp.asarray([t0_p], dtype=jnp.float64),
            sigma=jnp.asarray([sig_p], dtype=jnp.float64),
            omega=jnp.asarray([omega_ha], dtype=jnp.float64),
            chirp=jnp.asarray([0.001], dtype=jnp.float64),
            phase=jnp.asarray([0.0], dtype=jnp.float64),
            t_start=jnp.asarray([0.0], dtype=jnp.float64),
            t_end=jnp.asarray([t_end_p], dtype=jnp.float64),
            windowed=jnp.asarray([True], dtype=bool),
        )
        if t_total_au > 2000.0:
            pulse_desc = f"2 fs Vis-UV Pump + {t_total_au * FS_PER_AU:.0f} fs Free Evolution"
        else:
            pulse_desc = f"2 fs Broadband Vis-UV Pump ({omega_ha * 27.211:.1f} eV) + {t_total_au * FS_PER_AU:.1f} fs Free Evolution"
    else:
        # Multi-cycle resonant oscillating optical pulse (~3.5 cycles inside envelope -> back-and-forth sloshing!)
        omega_ha = 0.24 if case == "heme" else 0.22
        amp_mag = 0.018 if case == "heme" else 0.020
        amp_vec = tuple((amp_mag * pol).tolist())
        pulse = PulseParams.chirped_pulse(
            amp_vec,
            t0=0.36 * t_total_au,
            sigma=0.17 * t_total_au,
            omega=omega_ha,
            chirp=0.002,
            phase=0.0,
        )
        pulse_desc = f"Multi-Cycle In-Plane Laser ({omega_ha * 27.211:.1f} eV)"

    # 4. Run streaming rank-N_occ orbital rollout capturing Mulliken charges, dipoles, AND strided active Re(Delta rho)!
    print(f"  [3/4] Running {n_exact_steps:,d}-step {method_label} ({cfg.precision}, q={q_dtype_eff}) rollout ({pulse_desc})...", flush=True)

    c_act_j = jnp.asarray(c_act_np, dtype=jnp.float32)                      # (S, M, R)
    sc_act_j = (
        jnp.asarray(sc_act_np, dtype=jnp.float32)
        if sc_act_np is not None
        else jnp.asarray(np.einsum("ij,sja->sia", s_mat_np, c_act_np), dtype=jnp.float32)
    )  # (S, M, R)
    func_atom_j = jnp.asarray(func_atom, dtype=jnp.int32)
    natom = len(iz)
    n_elec_act = float(jnp.real(jnp.trace(space.rho0, axis1=-2, axis2=-1).sum()))
    occ_scale = space.occ_scale
    n_saved = n_macro // frame_stride
    n_macro_exec = n_saved * frame_stride

    # Choose clean divisor of frame_stride for Mulliken sampling (full rate for <=8k macro-steps; ~5k pts for 100x)
    mull_stride = 1
    if n_macro_exec > 8000:
        target_ms = max(1, n_macro_exec // 5000)
        divs = [dv for dv in range(1, frame_stride + 1) if (frame_stride % dv) == 0]
        mull_stride = min(divs, key=lambda dv: abs(dv - target_ms))
    n_mull_per_frame = frame_stride // mull_stride

    from lio_jax.ml.model import GL_C1, GL_C2

    work_rdtype = jnp.float64 if cfg.precision == "fp64" else jnp.float32
    rho0_re_64 = jnp.real(space.rho0)
    rho0_re_f32 = rho0_re_64.astype(jnp.float32)
    use_fp64_mull = cfg.precision == "fp64"

    def _mull_from_dr(dr_f32):
        # dr_f32: (S, R, R) -> exact per-spin Mulliken electron shift dn_A (S, natom)
        tmp = jnp.matmul(sc_act_j, dr_f32)         # (S, M, R)
        diag_ao = jnp.sum(c_act_j * tmp, axis=-1)  # (S, M)
        return jax.vmap(lambda d_s: jax.ops.segment_sum(d_s, func_atom_j, num_segments=natom))(diag_ao)

    def _dr_from_psi_vis(sp_w, psi_n):
        if use_fp64_mull:
            return (sp_w.rho_real_from_orbitals(psi_n, is_hole=use_hole) - rho0_re_64).astype(jnp.float32)
        return sp_w.rho_real_from_orbitals(psi_n.astype(jnp.complex64), is_hole=use_hole) - rho0_re_f32

    sp_nh_ref = space_noheavy

    def _rehydrate_space(hv):
        q_a, m_a, k_a, u_a = hv
        return dataclasses.replace(sp_nh_ref, q_rij=q_a, m_xc_aux=m_a, k_xc_mo=k_a, u_crpa_scr=u_a)

    use_two_phase = (
        (args.pulse == "long_pump" and n_macro_exec > 8000)
        or (case in ("hcl", "crambin", "chlorophyll") and args.pulse == "kick" and n_macro_exec > 1500)
    )
    dip0_np = np.asarray(space.dipole_from_active(space.rho0), dtype=np.float64)

    psi0_dev, occ_mask_dev, use_hole = space.psi0_prop_active()
    n_prop_elec = occ_scale * float(jnp.sum(occ_mask_dev))

    def _orb_invariants(psi_n):
        g = jnp.matmul(jnp.conj(jnp.swapaxes(psi_n, -1, -2)), psi_n)
        tr_e = jnp.abs(occ_scale * jnp.real(jnp.trace(g, axis1=-2, axis2=-1).sum()) - n_prop_elec)
        idem_e = (occ_scale * occ_scale) * jnp.max(jnp.linalg.norm(jnp.matmul(g, g) - g, axis=(-2, -1)))
        return tr_e, idem_e

    # Optional Tier-2 Symplectic Vibronic-Ehrenfest moving-nuclei + 300 K thermal ensemble mode!
    ehrenfest_mode = bool(getattr(args, "ehrenfest", False))
    ehr_extra: dict[str, Any] = {"ehrenfest_mode": 0}
    if ehrenfest_mode:
        from lio_jax.dynamics.ehrenfest import (
            DEBYE_LIO,
            load_vibronic_model,
            rollout_vibronic_thermal_ensemble,
            sample_vibronic_initial_conditions,
            solve_adiabatic_ground_state_at_q,
        )
        from lio_jax.ml.model import eval_neural_xc_potential, rollout_unitary_streaming_field

        vib_cache_p = Path(str(getattr(args, "vib_cache", "")).strip())
        vib = vib_loaded if ("vib_loaded" in locals() and vib_loaded is not None) else load_vibronic_model(vib_cache_p)
        temp_k = float(getattr(args, "temp_k", 300.0))
        n_ens_traj = int(getattr(args, "n_ens_traj", 16))
        vis_amp_arg = float(getattr(args, "vib_vis_amp", 0.0))
        vis_amp = vis_amp_arg if vis_amp_arg > 0.0 else (4.0 if case == "hcl" else (24.0 if case == "crambin" else 16.0))
        method_label = f"GL4-IP Ehrenfest {temp_k:.0f}K ({vib.n_modes} modes)"

        # Representative live moving-nuclei trajectory initialized from a typical 300 K Wigner sample
        q0_pair, p0_pair = sample_vibronic_initial_conditions(vib, n_traj=2, temp_k=temp_k, sampling="wigner", seed=7)
        q0_vis = jnp.asarray(q0_pair[0], dtype=jnp.float64)
        p0_vis = jnp.asarray(p0_pair[0], dtype=jnp.float64)
        g_mo_64 = jnp.asarray(vib.g_mo, dtype=jnp.float64)
        d_mo_64 = jnp.asarray(vib.d_mo, dtype=jnp.float64)
        g_mo_w = g_mo_64.astype(work_rdtype)
        d_mo_w = d_mo_64.astype(work_rdtype)
        k_eff_64 = jnp.asarray(vib.effective_k_matrix, dtype=jnp.float64)
        has_c34 = (vib.c3_au is not None) and (vib.c4_au is not None)
        c3_64 = jnp.asarray(vib.c3_au, dtype=jnp.float64) if has_c34 else None
        c4_64 = jnp.asarray(vib.c4_au, dtype=jnp.float64) if has_c34 else None
        has_g2 = vib.g2_mo is not None
        g2_mo_64 = jnp.asarray(vib.g2_mo, dtype=jnp.float64) if has_g2 else None
        g2_mo_w = g2_mo_64.astype(work_rdtype) if g2_mo_64 is not None else None
        z_eff_64 = jnp.asarray(vib.z_eff_au, dtype=jnp.float64)
        eps_64 = space.eps.astype(jnp.float64)
        b_sym_vis = build_sym_modes(params, cfg).astype(work_rdtype)
        rho_init_64, psi_init_64 = solve_adiabatic_ground_state_at_q(
            params, cfg, space, b_sym_vis, g_mo_64, q0_vis, g2_mo_j=g2_mo_64, is_hole=use_hole
        )
        rho_init_re_64 = jnp.real(rho_init_64).astype(jnp.float64)
        rho_init_re_f32 = rho_init_re_64.astype(jnp.float32)

        def _ehr_nuc_energy(q_v, p_v):
            e_n = 0.5 * jnp.sum(p_v * p_v) + 0.5 * jnp.dot(q_v, jnp.matmul(k_eff_64, q_v))
            if has_c34:
                q2 = q_v * q_v
                e_n = e_n + jnp.sum((1.0 / 6.0) * c3_64 * (q2 * q_v) + (1.0 / 24.0) * c4_64 * (q2 * q2))
            return e_n

        def _ehr_force_energy(sp_w, b_s, rho_re, q_v, p_v, e_v):
            dr = rho_re - rho0_re_64
            df_w, _ = eval_neural_xc_potential(params, cfg, sp_w, b_s, dr.astype(work_rdtype), mem=None, include_hartree=cfg.use_exact_hartree)
            df64 = df_w.astype(jnp.float64)
            e_free = jnp.sum(eps_64 * jnp.diagonal(dr, axis1=-2, axis2=-1))
            e_hxc = 0.5 * jnp.sum(dr * df64)
            tr_g = jnp.einsum("ksab,sab->k", g_mo_64, dr)
            e_el = e_free + e_hxc + jnp.dot(q_v, tr_g)
            f_k = -jnp.matmul(k_eff_64, q_v) - tr_g
            v_pert_w = df_w + jnp.einsum("k,ksab->sab", q_v.astype(work_rdtype), g_mo_w)
            if has_g2:
                tr_g2 = jnp.einsum("ksab,sab->k", g2_mo_64, dr)
                e_el = e_el + 0.5 * jnp.dot(q_v * q_v, tr_g2)
                f_k = f_k - q_v * tr_g2
                v_pert_w = v_pert_w + jnp.asarray(0.5, dtype=work_rdtype) * jnp.einsum("k,ksab->sab", (q_v * q_v).astype(work_rdtype), g2_mo_w)
            if has_c34:
                q2 = q_v * q_v
                f_k = f_k - 0.5 * c3_64 * q2 - (1.0 / 6.0) * c4_64 * (q2 * q_v)
            v_pert_w = v_pert_w + jnp.einsum("d,sdab->sab", e_v.astype(work_rdtype), sp_w.dip_mo.astype(work_rdtype))
            m_rh = rho_re * eps_64[:, None, :] + jnp.matmul(rho_re.astype(work_rdtype), v_pert_w).astype(jnp.float64)
            f_nac = 2.0 * jnp.einsum("ksab,sba->k", d_mo_64, m_rh)
            f_k = f_k + f_nac + jnp.einsum("kd,d->k", z_eff_64, e_v)
            return f_k, e_el, _ehr_nuc_energy(q_v, p_v), df_w

        ef_all, ec1_all, ec12_all = build_streaming_field_nodes(pulse, n_macro_exec, dt_macro, q_sub=max(k_roll, 16))
        q_half_e = (ef_all.shape[1] - 1) // 2
        f0_vis, e_el0_v, e_nuc0_v, df0_vis = _ehr_force_energy(space, b_sym_vis, rho_init_re_64, q0_vis, p0_vis, ef_all[0, 0, :])
        dip0_vis = np.asarray(space.dipole_from_active(rho_init_64) + jnp.einsum("k,kd->d", q0_vis, z_eff_64) * DEBYE_LIO, dtype=np.float64)

        def _rollout_ehrenfest_vis(p_dict, hv, ef_a, ec1_a, ec12_a):
            sp_w = _rehydrate_space(hv)
            b_sym = build_sym_modes(p_dict, cfg).astype(work_rdtype)
            mem0 = jnp.zeros((max(1, cfg.d_mem),), dtype=jnp.float64)
            cdt_w = jnp.complex64 if work_rdtype == jnp.float32 else jnp.complex128

            def _vpack(ef_i, ec1_i, ec12_i):
                has_e = jnp.max(jnp.abs(ef_i)) > 1e-15

                def _nz(_):
                    if not sp_w.open_shell:
                        return (
                            compute_filon_field_matrix(sp_w.eps[0], sp_w.dip_mo[0], ef_i, dt_macro, sign_val)[None],
                            compute_filon_field_matrix(sp_w.eps[0], sp_w.dip_mo[0], ef_i[: q_half_e + 1], 0.5 * dt_macro, sign_val)[None],
                            compute_filon_field_matrix(sp_w.eps[0], sp_w.dip_mo[0], ef_i[q_half_e:], 0.5 * dt_macro, sign_val)[None],
                            compute_filon_field_matrix(sp_w.eps[0], sp_w.dip_mo[0], ec1_i, GL_C1 * dt_macro, sign_val)[None],
                            compute_filon_field_matrix(sp_w.eps[0], sp_w.dip_mo[0], ec12_i, (GL_C2 - GL_C1) * dt_macro, sign_val)[None],
                        )
                    return tuple(
                        jnp.stack(
                            [compute_filon_field_matrix(sp_w.eps[s], sp_w.dip_mo[s], arr, d_i, sign_val) for s in range(2)],
                            axis=0,
                        )
                        for arr, d_i in [
                            (ef_i, dt_macro),
                            (ef_i[: q_half_e + 1], 0.5 * dt_macro),
                            (ef_i[q_half_e:], 0.5 * dt_macro),
                            (ec1_i, GL_C1 * dt_macro),
                            (ec12_i, (GL_C2 - GL_C1) * dt_macro),
                        ]
                    )

                def _zr(_):
                    z = jnp.zeros((cfg.n_spin, cfg.r_dim, cfg.r_dim), dtype=jnp.complex128)
                    return z, z, z, z, z

                return jax.lax.cond(has_e, _nz, _zr, None)

            ef_b = ef_a.reshape((n_saved, n_mull_per_frame, mull_stride) + ef_a.shape[1:])
            ec1_b = ec1_a.reshape((n_saved, n_mull_per_frame, mull_stride) + ec1_a.shape[1:])
            ec12_b = ec12_a.reshape((n_saved, n_mull_per_frame, mull_stride) + ec12_a.shape[1:])

            def _sub_step(c, inp):
                psi_c, mem_c, q_c, p_c, f_c, df_c = c
                ef_i, ec1_i, ec12_i = inp
                p_half = p_c + (0.5 * dt_macro) * f_c
                q_mid = q_c + (0.5 * dt_macro) * p_half
                qm_w = q_mid.astype(work_rdtype)
                ph_w = p_half.astype(work_rdtype)
                hv_re = jnp.einsum("k,ksab->sab", qm_w, g_mo_w)
                hv_dot = jnp.einsum("k,ksab->sab", ph_w, g_mo_w)
                if has_g2:
                    hv_re = hv_re + jnp.asarray(0.5, dtype=work_rdtype) * jnp.einsum("k,ksab->sab", qm_w * qm_w, g2_mo_w)
                    hv_dot = hv_dot + jnp.einsum("k,ksab->sab", ph_w * qm_w, g2_mo_w)
                hv_im = jnp.einsum("k,ksab->sab", ph_w, d_mo_w)
                h_vib = hv_re.astype(cdt_w) + jnp.asarray(1j * sign_val, dtype=cdt_w) * hv_im
                vp = _vpack(ef_i, ec1_i, ec12_i)
                (psi_n, mem_n), (dip_el, _, rho_re_n) = unitary_step_orbital(
                    p_dict, cfg, sp_w, b_sym, occ_mask_dev, (psi_c, mem_c), vp,
                    h_extra=h_vib, h_extra_dot=hv_dot, df0_cached=df_c, is_hole=use_hole,
                )
                q_n = q_c + dt_macro * p_half
                f_n, e_el_n, _, df_n = _ehr_force_energy(sp_w, b_sym, rho_re_n, q_n, p_half, ef_i[-1, :])
                p_n = p_half + (0.5 * dt_macro) * f_n
                e_nuc_n = _ehr_nuc_energy(q_n, p_n)
                dip_n = dip_el + jnp.einsum("k,kd->d", q_n, z_eff_64) * DEBYE_LIO
                return (psi_n, mem_n, q_n, p_n, f_n, df_n), (dip_n, q_n, e_el_n, e_nuc_n)

            def _mull_blk(c, blk):
                cn, (dips_s, qs_s, eels_s, enucs_s) = jax.lax.scan(_sub_step, c, blk)
                dr_s = (sp_w.rho_real_from_orbitals(cn[0], is_hole=use_hole) - rho_init_re_64).astype(jnp.float32) if use_fp64_mull else (
                    sp_w.rho_real_from_orbitals(cn[0].astype(jnp.complex64), is_hole=use_hole) - rho_init_re_f32
                )
                dn_s = _mull_from_dr(dr_s)
                return cn, (dips_s, dn_s, qs_s, eels_s, enucs_s)

            def _frame_blk(carry, fblk):
                psi_c, mem_c, q_c, p_c, f_c, df_c, m_tr, m_id = carry
                (psi_n, mem_n, q_n, p_n, f_n, df_n), (dips_f, dn_f, qs_f, eels_f, enucs_f) = jax.lax.scan(
                    _mull_blk, (psi_c, mem_c, q_c, p_c, f_c, df_c), fblk
                )
                dr_f32 = (sp_w.rho_real_from_orbitals(psi_n, is_hole=use_hole) - rho_init_re_64).astype(jnp.float32) if use_fp64_mull else (
                    sp_w.rho_real_from_orbitals(psi_n.astype(jnp.complex64), is_hole=use_hole) - rho_init_re_f32
                )
                tr_e, idem_e = _orb_invariants(psi_n)
                return (psi_n, mem_n, q_n, p_n, f_n, df_n, jnp.maximum(m_tr, tr_e), jnp.maximum(m_id, idem_e)), (
                    dips_f, dn_f, dr_f32, qs_f, eels_f, enucs_f
                )

            (_, _, _, _, _, _, max_tr, max_idem), (dips_all, dn_all, dr_f, qs_all, eels_all, enucs_all) = jax.lax.scan(
                _frame_blk,
                (psi_init_64, mem0, q0_vis, p0_vis, f0_vis, df0_vis, jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64)),
                (ef_b, ec1_b, ec12_b),
            )
            return dips_all, dn_all, dr_f, qs_all, eels_all, enucs_all, max_tr, max_idem

        print(f"    [Ehrenfest] Running live moving-nuclei trajectory ({temp_k:.0f} K, {vib.n_modes} modes) + clamped & {n_ens_traj}-traj ensemble...", flush=True)
        t_r0 = time.perf_counter()
        dips_all, dn_all, dr_f, qs_all, eels_all, enucs_all, max_tr, max_idem = jax.jit(_rollout_ehrenfest_vis)(
            params, heavy_dev, ef_all, ec1_all, ec12_all
        )
        dips_all.block_until_ready()
        t_roll_s = time.perf_counter() - t_r0

        dips_vis_full = np.vstack([dip0_vis[None, :], np.asarray(dips_all, dtype=np.float64).reshape((n_macro_exec, 3))])
        dn_full_np = np.concatenate(
            [np.zeros((1, space.n_spin, natom), dtype=np.float32), np.asarray(dn_all, dtype=np.float32).reshape((-1, space.n_spin, natom))],
            axis=0,
        )
        dr_frames_np = np.concatenate(
            [np.zeros((1, space.n_spin, space.r_dim, space.r_dim), dtype=np.float32), np.asarray(dr_f, dtype=np.float32)],
            axis=0,
        )
        q_full_np = np.vstack([np.asarray(q0_vis)[None, :], np.asarray(qs_all, dtype=np.float64).reshape((n_macro_exec, vib.n_modes))])
        e_el_full = np.concatenate([[float(e_el0_v)], np.asarray(eels_all, dtype=np.float64).reshape((-1,))])
        e_nuc_full = np.concatenate([[float(e_nuc0_v)], np.asarray(enucs_all, dtype=np.float64).reshape((-1,))])
        e_tot_full = e_el_full + e_nuc_full
        t_pulse_off = max(
            float(np.max(pulse.t_end)),
            float(np.max(pulse.t0 + 8.0 * pulse.sigma)),
        )
        t_end_e_idx = min(len(e_tot_full) - 2, max(25, int(np.ceil((t_pulse_off + 2.0) / dt_macro))))
        e_tot_drift_ha = float(np.max(np.abs(e_tot_full[t_end_e_idx:] - e_tot_full[t_end_e_idx])))
        tr_max_v = float(max_tr)
        idem_max_v = float(max_idem)
        del dips_all, dn_all, dr_f, qs_all, eels_all, enucs_all

        # Compute exact per-frame 3D moving nuclear positions & real-pm key bond trace!
        q_frames_np = q_full_np[::frame_stride]
        rqm_frames_bohr = vib.coords0_bohr[None, :, :] + np.einsum("fk,kac->fac", q_frames_np, vib.modes_cart)
        # Instantaneous RMS nuclear displacement (pm) across all atoms
        # Avoid allocating (n_macro, N_atom, 3) for 642 atoms: ||sum_k q_k v_k||^2 = sum_{j,k} q_j q_k G_{jk}!
        v_gram = np.einsum("jac,kac->jk", vib.modes_cart, vib.modes_cart) / float(natom)  # (K, K)
        rms_nuc_disp_pm = np.sqrt(np.maximum(np.einsum("tj,jk,tk->t", q_full_np, v_gram, q_full_np), 0.0)) * (BOHR_TO_ANG * 100.0)

        # Pick chemically prominent active bond (automatically from covalent/coordination bonds!)
        meta_b = detect_bonds_and_fragments(rqm_bohr * BOHR_TO_ANG, iz, case)
        cand_bonds = [tuple(map(int, b)) for b in meta_b["coord_bonds"]] + [tuple(map(int, b)) for b in meta_b["cov_bonds"]]
        best_pair = (0, 1)
        best_amp = -1.0
        for bi, bj in cand_bonds:
            dv_pair = vib.modes_cart[:, bi, :] - vib.modes_cart[:, bj, :]  # (K, 3)
            r0_ij = rqm_bohr[bi] - rqm_bohr[bj]
            r0_nrm = max(float(np.linalg.norm(r0_ij)), 1e-8)
            u_ij = r0_ij / r0_nrm
            proj_k = dv_pair @ u_ij  # (K,)
            amp_b = float(np.max(np.abs(q_frames_np @ proj_k)))
            if amp_b > best_amp:
                best_amp = amp_b
                best_pair = (bi, bj)
        bi, bj = best_pair
        r0_ij = rqm_bohr[bi] - rqm_bohr[bj]
        dv_pair = vib.modes_cart[:, bi, :] - vib.modes_cart[:, bj, :]
        r_ij_t = r0_ij[None, :] + q_full_np @ dv_pair  # (T, 3)
        bond_trace_pm = (np.linalg.norm(r_ij_t, axis=-1) - float(np.linalg.norm(r0_ij))) * (BOHR_TO_ANG * 100.0)
        bond_trace_label = f"{Z_TO_SYM.get(int(iz[bi]), str(iz[bi]))}{bi+1}–{Z_TO_SYM.get(int(iz[bj]), str(iz[bj]))}{bj+1} ΔR"
        if case == "hcl":
            bond_trace_label = "H–Cl Bond ΔR"

        # Run Clamped-Nuclei baseline & 300 K Wigner Thermal Ensemble for Panel 1 & Panel 2!
        sp_clamped = space
        cl_res = jax.jit(lambda: rollout_unitary_streaming_field(params, cfg, sp_clamped, ef_all, ec1_all, ec12_all))()
        dips_clamped_full = np.asarray(cl_res["dipoles"], dtype=np.float64)
        del cl_res
        ens_bs = 4 if case == "crambin" else min(8, n_ens_traj)
        ens_res = rollout_vibronic_thermal_ensemble(
            params, cfg, space, vib, pulse, n_macro_exec,
            n_traj=n_ens_traj, temp_k=temp_k, sampling="wigner", seed=42,
            include_g0=False, include_nac=True, subtract_thermal_bg=True,
            batch_size=ens_bs, q_sub=max(k_roll, 16),
        )
        dips_ens300_full = np.asarray(ens_res["dipoles_induced_mean"], dtype=np.float64)
        tr_max_v = max(tr_max_v, float(ens_res["trace_err_max"]))
        idem_max_v = max(idem_max_v, float(ens_res["idempotency_max"]))
        print(
            f"    [Ehrenfest] Single live={t_roll_s:.2f}s | 300K ensemble ({n_ens_traj}x2 traj)={ens_res['wall_s']:.1f}s | "
            f"ΔE_tot={e_tot_drift_ha:.2e} Ha | {bond_trace_label} max={np.max(np.abs(bond_trace_pm)):.2f} pm | "
            f"RMS disp={np.mean(rms_nuc_disp_pm):.2f} pm",
            flush=True,
        )
        # Use ensemble-averaged induced dipole as primary dipole signal for crisp 300 K spectrum & dephasing!
        dips_full_np = dips_ens300_full
        dips_np = dips_full_np[::frame_stride]
        dn_spin_np = dn_full_np[::n_mull_per_frame]
        ehr_extra = {
            "ehrenfest_mode": 1,
            "temp_k": float(temp_k),
            "n_vib_modes": int(vib.n_modes),
            "bo_freqs_cm1": np.asarray(vib.freqs_bo_cm1, dtype=np.float64),
            "vib_vis_amp": float(vis_amp),
            "rqm_frames_bohr": rqm_frames_bohr.astype(np.float64),
            "dips_clamped_full": dips_clamped_full.astype(np.float64),
            "dips_vis_full": dips_vis_full.astype(np.float64),
            "bond_trace_pm": bond_trace_pm.astype(np.float64),
            "bond_trace_label": bond_trace_label,
            "rms_nuc_disp_pm": rms_nuc_disp_pm.astype(np.float64),
            "e_tot_drift_ha": float(e_tot_drift_ha),
            "e_nuc_full": e_nuc_full.astype(np.float64),
            "n_ens_traj": int(n_ens_traj),
        }
        del ens_res
    elif use_two_phase:
        # Phase 1: Laser-on frames with exact Filon quadrature; Phase 2: Chunked field-free (v_pack=None) fast path!
        t_end_p_au = float(np.asarray(pulse.t_end)[0])
        n_pump_frames = min(n_saved, max(1, int(np.ceil((t_end_p_au + 1.0) / (frame_stride * dt_macro)))))
        n_pump_macro = n_pump_frames * frame_stride
        n_free_frames = n_saved - n_pump_frames
        ef_p, ec1_p, ec12_p = build_streaming_field_nodes(pulse, n_pump_macro, dt_macro, q_sub=max(k_roll, 25))
        q_half = (ef_p.shape[1] - 1) // 2

        def _run_pump_phase(p_dict, hv, ef_a, ec1_a, ec12_a):
            sp_w = _rehydrate_space(hv)
            b_sym = build_sym_modes(p_dict, cfg).astype(work_rdtype)
            mem0 = jnp.zeros((max(1, cfg.d_mem),), dtype=jnp.float64)

            def _vpack(ef_i, ec1_i, ec12_i):
                has_e = jnp.max(jnp.abs(ef_i)) > 1e-15

                def _nz(_):
                    if not sp_w.open_shell:
                        return (
                            compute_filon_field_matrix(sp_w.eps[0], sp_w.dip_mo[0], ef_i, dt_macro, sign_val)[None],
                            compute_filon_field_matrix(sp_w.eps[0], sp_w.dip_mo[0], ef_i[: q_half + 1], 0.5 * dt_macro, sign_val)[None],
                            compute_filon_field_matrix(sp_w.eps[0], sp_w.dip_mo[0], ef_i[q_half:], 0.5 * dt_macro, sign_val)[None],
                            compute_filon_field_matrix(sp_w.eps[0], sp_w.dip_mo[0], ec1_i, GL_C1 * dt_macro, sign_val)[None],
                            compute_filon_field_matrix(sp_w.eps[0], sp_w.dip_mo[0], ec12_i, (GL_C2 - GL_C1) * dt_macro, sign_val)[None],
                        )
                    return tuple(
                        jnp.stack(
                            [compute_filon_field_matrix(sp_w.eps[s], sp_w.dip_mo[s], arr, d_i, sign_val) for s in range(2)],
                            axis=0,
                        )
                        for arr, d_i in [
                            (ef_i, dt_macro),
                            (ef_i[: q_half + 1], 0.5 * dt_macro),
                            (ef_i[q_half:], 0.5 * dt_macro),
                            (ec1_i, GL_C1 * dt_macro),
                            (ec12_i, (GL_C2 - GL_C1) * dt_macro),
                        ]
                    )

                def _zr(_):
                    z = jnp.zeros((cfg.n_spin, cfg.r_dim, cfg.r_dim), dtype=jnp.complex128)
                    return z, z, z, z, z

                return jax.lax.cond(has_e, _nz, _zr, None)

            ef_b = ef_a.reshape((n_pump_frames, n_mull_per_frame, mull_stride) + ef_a.shape[1:])
            ec1_b = ec1_a.reshape((n_pump_frames, n_mull_per_frame, mull_stride) + ec1_a.shape[1:])
            ec12_b = ec12_a.reshape((n_pump_frames, n_mull_per_frame, mull_stride) + ec12_a.shape[1:])

            def _sub_step(c, inp):
                vp = _vpack(inp[0], inp[1], inp[2])
                cn, (dip, _, _) = unitary_step_orbital(p_dict, cfg, sp_w, b_sym, occ_mask_dev, c, vp, is_hole=use_hole)
                return cn, dip

            def _mull_blk(c, blk):
                cn, dips_s = jax.lax.scan(_sub_step, c, blk)
                dr_s = _dr_from_psi_vis(sp_w, cn[0])
                dn_s = _mull_from_dr(dr_s)
                return cn, (dips_s, dn_s)

            def _frame_blk(carry, fblk):
                psi_c, mem, m_tr, m_id = carry
                (psi_n, mem_n), (dips_f, dn_f) = jax.lax.scan(_mull_blk, (psi_c, mem), fblk)
                dr_f32 = _dr_from_psi_vis(sp_w, psi_n)
                tr_e, idem_e = _orb_invariants(psi_n)
                return (psi_n, mem_n, jnp.maximum(m_tr, tr_e), jnp.maximum(m_id, idem_e)), (dips_f, dn_f, dr_f32)

            (psi_e, mem_e, max_tr, max_idem), (dips_p, dn_p, dr_p) = jax.lax.scan(
                _frame_blk,
                (psi0_dev, mem0, jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64)),
                (ef_b, ec1_b, ec12_b),
            )
            return psi_e, mem_e, dips_p, dn_p, dr_p, max_tr, max_idem

        def _make_free_chunk_fn(n_chunk_f: int):
            def _run_free_chunk(p_dict, hv, psi_in, mem_in):
                sp_w = _rehydrate_space(hv)
                b_sym = build_sym_modes(p_dict, cfg).astype(work_rdtype)

                def _sub_step(c, _):
                    cn, (dip, _, _) = unitary_step_orbital(p_dict, cfg, sp_w, b_sym, occ_mask_dev, c, None, is_hole=use_hole)
                    return cn, dip

                def _mull_blk(c, _):
                    cn, dips_s = jax.lax.scan(_sub_step, c, None, length=mull_stride)
                    dr_s = _dr_from_psi_vis(sp_w, cn[0])
                    dn_s = _mull_from_dr(dr_s)
                    return cn, (dips_s, dn_s)

                def _frame_blk(carry, _):
                    psi_c, mem, m_tr, m_id = carry
                    (psi_n, mem_n), (dips_f, dn_f) = jax.lax.scan(_mull_blk, (psi_c, mem), None, length=n_mull_per_frame)
                    dr_f32 = _dr_from_psi_vis(sp_w, psi_n)
                    tr_e, idem_e = _orb_invariants(psi_n)
                    return (psi_n, mem_n, jnp.maximum(m_tr, tr_e), jnp.maximum(m_id, idem_e)), (dips_f, dn_f, dr_f32)

                (psi_e, mem_e, max_tr, max_idem), (dips_c, dn_c, dr_c) = jax.lax.scan(
                    _frame_blk,
                    (psi_in, mem_in, jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64)),
                    None,
                    length=n_chunk_f,
                )
                return psi_e, mem_e, dips_c, dn_c, dr_c, max_tr, max_idem

            return jax.jit(_run_free_chunk)

        # Pick clean chunk size in [20, 50] frames (ideally dividing n_free_frames evenly!)
        exact_divs = [d for d in range(50, 19, -1) if (n_free_frames % d) == 0]
        chunk_f = exact_divs[0] if exact_divs else min(40, max(1, n_free_frames))
        n_full_chunks = n_free_frames // chunk_f
        rem_f = n_free_frames - n_full_chunks * chunk_f
        print(
            f"    Two-phase chunked orbital mode: pump={n_pump_frames} frames ({n_pump_macro} macro) + "
            f"free={n_free_frames} frames ({n_full_chunks}x{chunk_f}" + (f"+{rem_f}" if rem_f else "") +
            f", v_pack=None, mull_stride={mull_stride})",
            flush=True,
        )

        t_r0 = time.perf_counter()
        psi_cur, mem_cur, dips_p, dn_p, dr_p, tr_p, id_p = jax.jit(_run_pump_phase)(
            params, heavy_dev, ef_p, ec1_p, ec12_p
        )
        dips_p.block_until_ready()
        tr_max_v = float(tr_p)
        idem_max_v = float(id_p)

        dips_chunks = [np.asarray(dips_p, dtype=np.float64).reshape((-1, 3))]
        dn_chunks = [np.asarray(dn_p, dtype=np.float32).reshape((-1, space.n_spin, natom))]
        dr_chunks = [np.asarray(dr_p, dtype=np.float32)]
        del dips_p, dn_p, dr_p
        print(
            f"      [pump] done in {time.perf_counter() - t_r0:.1f}s | t={n_pump_macro * dt_macro * FS_PER_AU:.2f} fs | "
            f"tr={tr_max_v:.1e}, idem={idem_max_v:.1e}",
            flush=True,
        )

        free_jit = _make_free_chunk_fn(chunk_f)
        t_free0 = time.perf_counter()
        frames_done = n_pump_frames
        for ci in range(n_full_chunks):
            psi_cur, mem_cur, d_c, dn_c, dr_c, tr_c, id_c = free_jit(params, heavy_dev, psi_cur, mem_cur)
            d_c.block_until_ready()
            tr_max_v = max(tr_max_v, float(tr_c))
            idem_max_v = max(idem_max_v, float(id_c))
            dips_chunks.append(np.asarray(d_c, dtype=np.float64).reshape((-1, 3)))
            dn_chunks.append(np.asarray(dn_c, dtype=np.float32).reshape((-1, space.n_spin, natom)))
            dr_chunks.append(np.asarray(dr_c, dtype=np.float32))
            del d_c, dn_c, dr_c
            frames_done += chunk_f
            el_f = time.perf_counter() - t_free0
            eta_m = (el_f / (ci + 1)) * (n_full_chunks - ci - 1) / 60.0
            print(
                f"      [free {ci + 1}/{n_full_chunks}] t={frames_done * frame_stride * dt_macro * FS_PER_AU:6.2f} fs | "
                f"steps={frames_done * frame_stride * k_roll:,d}/{n_macro_exec * k_roll:,d} | "
                f"tr={tr_max_v:.1e}, idem={idem_max_v:.1e} | elapsed={el_f / 60.0:.1f}m | ETA={eta_m:.1f}m",
                flush=True,
            )
        if rem_f > 0:
            rem_jit = _make_free_chunk_fn(rem_f)
            psi_cur, mem_cur, d_c, dn_c, dr_c, tr_c, id_c = rem_jit(params, heavy_dev, psi_cur, mem_cur)
            d_c.block_until_ready()
            tr_max_v = max(tr_max_v, float(tr_c))
            idem_max_v = max(idem_max_v, float(id_c))
            dips_chunks.append(np.asarray(d_c, dtype=np.float64).reshape((-1, 3)))
            dn_chunks.append(np.asarray(dn_c, dtype=np.float32).reshape((-1, space.n_spin, natom)))
            dr_chunks.append(np.asarray(dr_c, dtype=np.float32))
            del d_c, dn_c, dr_c, rem_jit

        t_roll_s = time.perf_counter() - t_r0
        dips_full_np = np.vstack([dip0_np[None, :]] + dips_chunks)
        dn_full_np = np.concatenate([np.zeros((1, space.n_spin, natom), dtype=np.float32)] + dn_chunks, axis=0)
        dr_frames_np = np.concatenate(
            [np.zeros((1, space.n_spin, space.r_dim, space.r_dim), dtype=np.float32)] + dr_chunks, axis=0
        )
        dips_np = dips_full_np[::frame_stride]
        dn_spin_np = dn_full_np[::n_mull_per_frame]
        del dips_chunks, dn_chunks, dr_chunks, free_jit, psi_cur, mem_cur
    else:
        ef, ec1, ec12 = build_streaming_field_nodes(pulse, n_macro, dt_macro, q_sub=max(k_roll, 25))

        def _rollout_with_mulliken(p_dict, hv, ef_a, ec1_a, ec12_a):
            sp_w = _rehydrate_space(hv)
            b_sym = build_sym_modes(p_dict, cfg).astype(work_rdtype)
            mem0 = jnp.zeros((max(1, cfg.d_mem),), dtype=jnp.float64)
            q_half = (ef_a.shape[1] - 1) // 2

            def _vpack(ef_i, ec1_i, ec12_i):
                has_e = jnp.max(jnp.abs(ef_i)) > 1e-15

                def _nz(_):
                    if not sp_w.open_shell:
                        return (
                            compute_filon_field_matrix(sp_w.eps[0], sp_w.dip_mo[0], ef_i, dt_macro, sign_val)[None],
                            compute_filon_field_matrix(sp_w.eps[0], sp_w.dip_mo[0], ef_i[: q_half + 1], 0.5 * dt_macro, sign_val)[None],
                            compute_filon_field_matrix(sp_w.eps[0], sp_w.dip_mo[0], ef_i[q_half:], 0.5 * dt_macro, sign_val)[None],
                            compute_filon_field_matrix(sp_w.eps[0], sp_w.dip_mo[0], ec1_i, GL_C1 * dt_macro, sign_val)[None],
                            compute_filon_field_matrix(sp_w.eps[0], sp_w.dip_mo[0], ec12_i, (GL_C2 - GL_C1) * dt_macro, sign_val)[None],
                        )
                    return tuple(
                        jnp.stack(
                            [compute_filon_field_matrix(sp_w.eps[s], sp_w.dip_mo[s], arr, d_i, sign_val) for s in range(2)],
                            axis=0,
                        )
                        for arr, d_i in [
                            (ef_i, dt_macro),
                            (ef_i[: q_half + 1], 0.5 * dt_macro),
                            (ef_i[q_half:], 0.5 * dt_macro),
                            (ec1_i, GL_C1 * dt_macro),
                            (ec12_i, (GL_C2 - GL_C1) * dt_macro),
                        ]
                    )

                def _zr(_):
                    z = jnp.zeros((cfg.n_spin, cfg.r_dim, cfg.r_dim), dtype=jnp.complex128)
                    return z, z, z, z, z

                return jax.lax.cond(has_e, _nz, _zr, None)

            ef_b = ef_a[:n_macro_exec].reshape((n_saved, frame_stride) + ef_a.shape[1:])
            ec1_b = ec1_a[:n_macro_exec].reshape((n_saved, frame_stride) + ec1_a.shape[1:])
            ec12_b = ec12_a[:n_macro_exec].reshape((n_saved, frame_stride) + ec12_a.shape[1:])

            def _inner(carry, inp):
                psi_c, mem = carry
                ef_i, ec1_i, ec12_i = inp
                vp = _vpack(ef_i, ec1_i, ec12_i)
                (psi_n, mem_n), (dip, _, rho_re_64) = unitary_step_orbital(
                    p_dict, cfg, sp_w, b_sym, occ_mask_dev, (psi_c, mem), vp, is_hole=use_hole
                )
                dr_i = (rho_re_64 - rho0_re_64).astype(jnp.float32) if use_fp64_mull else (rho_re_64.astype(jnp.float32) - rho0_re_f32)
                dn_i = _mull_from_dr(dr_i)
                return (psi_n, mem_n), (dip, dn_i)

            def _outer(carry, blk):
                psi_c, mem, max_tr, max_idem = carry
                (psi_n, mem_n), (dips_blk, dn_blk) = jax.lax.scan(_inner, (psi_c, mem), blk)
                dr_f32 = _dr_from_psi_vis(sp_w, psi_n)
                tr_e, idem_e = _orb_invariants(psi_n)
                return (psi_n, mem_n, jnp.maximum(max_tr, tr_e), jnp.maximum(max_idem, idem_e)), (dips_blk, dn_blk, dr_f32)

            (_, _, max_tr, max_idem), (dips_all, dn_all, dr_f) = jax.lax.scan(
                _outer,
                (psi0_dev, mem0, jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64)),
                (ef_b, ec1_b, ec12_b),
            )
            return dips_all, dn_all, dr_f, max_tr, max_idem

        roll_jit = jax.jit(_rollout_with_mulliken)
        t_r0 = time.perf_counter()
        dips_all, dn_all, dr_f, max_tr, max_idem = roll_jit(params, heavy_dev, ef, ec1, ec12)
        dips_all.block_until_ready()
        t_roll_s = time.perf_counter() - t_r0

        dips_full_np = np.vstack([dip0_np[None, :], np.asarray(dips_all, dtype=np.float64).reshape((n_macro_exec, 3))])
        dn_full_np = np.concatenate(
            [
                np.zeros((1, space.n_spin, natom), dtype=np.float32),
                np.asarray(dn_all, dtype=np.float32).reshape((n_macro_exec, space.n_spin, natom)),
            ],
            axis=0,
        )
        dips_np = dips_full_np[::frame_stride]
        dn_spin_np = dn_full_np[::frame_stride]
        dr_frames_np = np.concatenate(
            [np.zeros((1, space.n_spin, space.r_dim, space.r_dim), dtype=np.float32), np.asarray(dr_f, dtype=np.float32)],
            axis=0,
        )
        tr_max_v = float(max_tr)
        idem_max_v = float(max_idem)
        del dips_all, dn_all, dr_f, roll_jit

    # Free heavy operator tensors before real-space electron density plane evaluation
    del heavy_dev, space, space_noheavy
    jax.clear_caches()
    gc.collect()

    # Exact Mulliken atomic charge shifts Delta q_A(t) = -sum_s dn_A^(s) (both frame-strided & full-rate!)
    dq_mull = -np.sum(dn_spin_np, axis=1)
    ds_mull = (dn_spin_np[:, 0, :] - dn_spin_np[:, 1, :]) if dn_spin_np.shape[1] == 2 else np.zeros_like(dq_mull)
    dq_full = -np.sum(dn_full_np, axis=1)
    ds_full = (dn_full_np[:, 0, :] - dn_full_np[:, 1, :]) if dn_full_np.shape[1] == 2 else np.zeros_like(dq_full)
    max_neutrality_err = float(np.max(np.abs(np.sum(dq_full, axis=1))))
    print(f"    Rollout + Mulliken done in {t_roll_s:.2f}s (incl. JIT) | exact_steps={n_macro_exec * k_roll:,d} | "
          f"frames={n_saved + 1} (full macro pts={n_macro_exec + 1}) | "
          f"charge neutrality err={max_neutrality_err:.2e} | max|dq|={np.max(np.abs(dq_full)):.4f} e | "
          f"tr={tr_max_v:.1e}, idem={idem_max_v:.1e}", flush=True)

    # 5. Evaluate column-integrated real-space quantum electron density difference Delta Sigma(u, v, t)!
    print("  [4/4] Evaluating column-integrated quantum Delta rho(u, v, t) from exact Gaussian AOs...", flush=True)
    t_d0 = time.perf_counter()
    rel_bohr = rqm_bohr - origin_bohr[None, :]
    u_coords = rel_bohr @ u_vec
    v_coords = rel_bohr @ v_vec
    w_coords = rel_bohr @ w_vec
    pad_bohr = 4.2 if case == "hcl" else 3.2
    half_span = max(
        float(np.max(np.abs(u_coords))) + pad_bohr,
        float(np.max(np.abs(v_coords))) + pad_bohr,
    )
    ngrid = int(args.grid_res)
    u_lin = np.linspace(-half_span, half_span, ngrid, dtype=np.float32)
    v_lin = np.linspace(-half_span, half_span, ngrid, dtype=np.float32)
    gu, gv = np.meshgrid(u_lin, v_lin, indexing="xy")  # (ngrid, ngrid)
    # Column integration slices: full globular depth (13 planes) for 3D protein Crambin; 7 planes for planar/compact systems
    if case == "crambin":
        w_half = float(np.max(np.abs(w_coords))) + 1.5
        w_slices = np.linspace(-w_half, w_half, 13, dtype=np.float32)
    else:
        w_slices = np.linspace(-1.8, 1.8, 7, dtype=np.float32)
    dw_bohr = float(w_slices[1] - w_slices[0])

    n_f_tot = dr_frames_np.shape[0]
    rho_diff_2d = np.zeros((n_f_tot, ngrid, ngrid), dtype=np.float32)

    @jax.jit
    def _eval_density_batch(psi_s, dr_b):
        # psi_s: (S, P, R), dr_b: (B, S, R, R) -> (B, P)
        # For each spin: sum_{a,b} psi[p,a] dr[b,a,c] psi[p,c]
        def _one(dr_i):
            tmp = jnp.matmul(psi_s, dr_i)  # (S, P, R)
            return jnp.sum(tmp * psi_s, axis=(0, 2))
        return jax.vmap(_one)(dr_b)

    batch_f = 16
    pt_chunk = 2048 if ao_basis.num_functions > 1000 else (ngrid * ngrid)
    for w_val in w_slices:
        pts_3d = (
            origin_bohr[None, :]
            + gu.ravel()[:, None] * u_vec[None, :]
            + gv.ravel()[:, None] * v_vec[None, :]
            + float(w_val) * w_vec[None, :]
        ).astype(np.float32)
        if pt_chunk < pts_3d.shape[0]:
            psi_parts = []
            for p0 in range(0, pts_3d.shape[0], pt_chunk):
                p1 = min(pts_3d.shape[0], p0 + pt_chunk)
                phi_sub = _eval_ao_basis_at_points_gpu(jnp.asarray(pts_3d[p0:p1]), ao_basis, rqm_bohr, normalize_flag)
                psi_parts.append(jnp.einsum("pm,smr->spr", phi_sub, c_act_j))
                del phi_sub
            psi_s = jnp.concatenate(psi_parts, axis=1)
            del psi_parts
        else:
            phi_blk = _eval_ao_basis_at_points_gpu(jnp.asarray(pts_3d), ao_basis, rqm_bohr, normalize_flag)  # (P, M)
            psi_s = jnp.einsum("pm,smr->spr", phi_blk, c_act_j)  # (S, P, R)
            del phi_blk
        for i0 in range(0, n_f_tot, batch_f):
            i1 = min(n_f_tot, i0 + batch_f)
            dr_b = jnp.asarray(dr_frames_np[i0:i1], dtype=jnp.float32)
            dens_b = np.asarray(_eval_density_batch(psi_s, dr_b), dtype=np.float32)
            rho_diff_2d[i0:i1] += (dw_bohr * dens_b).reshape((i1 - i0, ngrid, ngrid))
        del psi_s
    print(f"    Evaluated {n_f_tot} frames x {ngrid}x{ngrid}x{len(w_slices)} voxels in {time.perf_counter() - t_d0:.2f}s "
          f"(max |Delta Sigma|={np.max(np.abs(rho_diff_2d)):.4e} e/Bohr^2)", flush=True)

    # Time & electric field series at frame timestamps, Mulliken timestamps, AND full macro-step timestamps
    t_au_frames = np.arange(n_f_tot, dtype=np.float64) * (frame_stride * dt_macro)
    t_fs_frames = t_au_frames * FS_PER_AU
    t_au_full = np.arange(n_macro_exec + 1, dtype=np.float64) * dt_macro
    t_fs_full = t_au_full * FS_PER_AU
    t_fs_mull = np.arange(dq_full.shape[0], dtype=np.float64) * (mull_stride * dt_macro * FS_PER_AU)
    e_frames = np.asarray(eval_pulse_waveform(pulse, jnp.asarray(t_au_frames)), dtype=np.float64)
    # Fine waveform for smooth plotting on telemetry panels
    t_au_fine = np.linspace(0.0, t_au_frames[-1], 4000, dtype=np.float64)
    e_fine = np.asarray(eval_pulse_waveform(pulse, jnp.asarray(t_au_fine)), dtype=np.float64)

    # Optional exact ground-truth reference spectrum (from raw dipole file OR precomputed .npz!)
    ev_ref_exact = np.zeros((0,), dtype=np.float64)
    spec_ref_exact = np.zeros((0,), dtype=np.float64)
    ref_label = str(getattr(args, "ref_label", "Exact 1M JAX"))
    if getattr(args, "ref_spectrum", ""):
        rs_p = Path(args.ref_spectrum)
        if rs_p.is_file():
            rs_d = np.load(rs_p, allow_pickle=False)
            ev_ref_exact = np.asarray(rs_d["ev_ref_exact"], dtype=np.float64)
            spec_ref_exact = np.asarray(rs_d["spec_ref_exact"], dtype=np.float64)
            print(f"    Embedded precomputed reference spectrum from {rs_p.name} ({len(ev_ref_exact)} pts)", flush=True)
    elif getattr(args, "ref_dipole", ""):
        ref_p = Path(args.ref_dipole)
        if ref_p.is_file():
            arr_r = np.loadtxt(ref_p, comments="#", dtype=np.float64)
            d_ref = arr_r[:, 1:4] - arr_r[0:1, 1:4]
            # Subsample to 0.10 a.u. for crisp 131k-pt FFT
            stride_r = max(1, int(round(0.10 / dt_fine)))
            e_hi = 24.0 if case == "hcl" else 10.0
            e_lo = 1.5 if case == "hcl" else 0.3
            ev_r, sp_r = _compute_uvvis_np(d_ref[::stride_r], stride_r * dt_fine, n_fft=131072, e_min_ev=e_lo, e_max_ev=e_hi)
            if np.max(sp_r) > 1e-12:
                ev_ref_exact = ev_r
                spec_ref_exact = sp_r / float(np.max(sp_r))
                print(f"    Embedded exact ground-truth reference spectrum from {ref_p.name}", flush=True)

    base_name = args.out_name if args.out_name else f"anim_{case}_data"
    bundle_path = out_dir / f"{base_name}.npz"
    np.savez_compressed(
        bundle_path,
        case=case,
        title=title,
        pulse_desc=pulse_desc,
        method_label=method_label,
        xc_mode=xc_mode_eff,
        use_crpa=int(cfg.use_crpa_screening),
        setup_wall_s=float(setup_wall_s),
        ref_label=ref_label,
        iz=iz,
        rqm_bohr=rqm_bohr,
        origin_bohr=origin_bohr,
        u_vec=u_vec,
        v_vec=v_vec,
        w_vec=w_vec,
        u_lin_ang=u_lin * BOHR_TO_ANG,
        v_lin_ang=v_lin * BOHR_TO_ANG,
        rho_diff_2d=rho_diff_2d,
        dq_mull=dq_mull,
        ds_mull=ds_mull,
        dq_full=dq_full,
        ds_full=ds_full,
        q0_mull=q0_mull,
        dipoles=dips_np,
        dipoles_full=dips_full_np,
        frame_stride=int(frame_stride),
        mull_stride=int(mull_stride),
        e_frames=e_frames,
        t_au_frames=t_au_frames,
        t_fs_frames=t_fs_frames,
        t_au_full=t_au_full,
        t_fs_full=t_fs_full,
        t_fs_mull=t_fs_mull,
        t_au_fine=t_au_fine,
        t_fs_fine=t_au_fine * FS_PER_AU,
        e_fine=e_fine,
        ev_ref_exact=ev_ref_exact,
        spec_ref_exact=spec_ref_exact,
        open_shell=int(dn_spin_np.shape[1] == 2),
        n_exact_steps=int(n_macro_exec * k_roll),
        k_roll=int(k_roll),
        dt_fine=float(dt_fine),
        dt_macro=float(dt_macro),
        roll_wall_s=float(t_roll_s),
        fort_ms_per_step=float(fort_ms_per_step),
        trace_err_max=float(tr_max_v),
        idempotency_max=float(idem_max_v),
        precision_label=f"{cfg.precision} q={q_dtype_eff}",
        **ehr_extra,
    )
    print(f"  Saved animation data bundle -> {bundle_path} ({bundle_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return bundle_path


# ---------------------------------------------------------------------------
# Stage 2: Cinema-Grade Multiprocess Matplotlib + FFmpeg Renderer (Zero JAX!)
# ---------------------------------------------------------------------------

_RENDER_STATE: dict[str, Any] = {}


def _init_render_worker(state: dict[str, Any]) -> None:
    global _RENDER_STATE
    _RENDER_STATE = state
    import matplotlib
    matplotlib.use("Agg")


def _make_diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "quantum_charge_dark",
        [
            (0.00, "#E0F2FE"),  # bright cyan-white (strong electron loss / +q)
            (0.16, "#38BDF8"),  # electric sky cyan
            (0.34, "#1D4ED8"),  # deep cobalt blue
            (0.46, "#0B1120"),  # dark obsidian zero
            (0.50, "#090D16"),  # exact canvas zero
            (0.54, "#1C1018"),  # dark obsidian zero
            (0.66, "#B91C1C"),  # deep crimson
            (0.84, "#F97316"),  # vivid amber-orange (electron gain / -q)
            (1.00, "#FEF08A"),  # luminous gold-white peak
        ],
    )


def _compute_uvvis_np(
    d_dip_sub: np.ndarray,
    dt_au: float,
    *,
    n_fft: int = 0,
    e_min_ev: float = 0.3,
    e_max_ev: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute damped optical absorption strength `S(omega) ~ omega * |FFT(Delta mu)|` in [e_min_ev, e_max_ev]."""
    n = d_dip_sub.shape[0]
    if n_fft <= 0:
        n_fft = 131072 if n > 8000 else 16384
    if n < 8:
        freqs = np.fft.rfftfreq(n_fft, d=dt_au) * (2.0 * np.pi * 27.211386245988)
        m = (freqs >= e_min_ev) & (freqs <= e_max_ev)
        return freqs[m], np.zeros(int(np.sum(m)), dtype=np.float64)
    # Cosine-tapered window (Hann right-half) for clean sidelobe suppression
    t_idx = np.arange(n, dtype=np.float64)
    win = np.cos(0.5 * np.pi * t_idx / max(1.0, float(n - 1))) ** 2
    sig = d_dip_sub * win[:, None]
    spec_c = np.fft.rfft(sig, n=n_fft, axis=0)
    freqs_ev = np.fft.rfftfreq(n_fft, d=dt_au) * (2.0 * np.pi * 27.211386245988)
    s_raw = freqs_ev * np.sqrt(np.sum(np.abs(spec_c) ** 2, axis=1))
    mask = (freqs_ev >= e_min_ev) & (freqs_ev <= e_max_ev)
    return freqs_ev[mask], s_raw[mask]


def _fmt_duration(seconds: float) -> str:
    if seconds >= 48.0 * 3600.0:
        return f"{seconds / 86400.0:.1f} days"
    if seconds >= 3600.0:
        return f"{seconds / 3600.0:.1f} hr"
    if seconds >= 120.0:
        return f"{seconds / 60.0:.1f} min"
    return f"{seconds:.1f} s"


def _render_single_frame(frame_idx: int) -> bytes:
    """Render one 1280x720 RGB frame as raw bytes for direct piping to ffmpeg."""
    from matplotlib.collections import LineCollection
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import FancyArrowPatch
    import matplotlib.pyplot as plt

    st = _RENDER_STATE
    case = st["case"]
    iz = st["iz"]
    ehrenfest_mode = bool(st.get("ehrenfest_mode", False))
    u_at_eq, v_at_eq, w_at_eq = st["u_at"], st["v_at"], st["w_at"]
    if ehrenfest_mode and st.get("u_at_frames") is not None:
        u_at = st["u_at_frames"][frame_idx]
        v_at = st["v_at_frames"][frame_idx]
        w_at = st["w_at_frames"][frame_idx]
    else:
        u_at, v_at, w_at = u_at_eq, v_at_eq, w_at_eq
    u_lin, v_lin = st["u_lin_ang"], st["v_lin_ang"]
    rho_2d = st["rho_diff_2d"][frame_idx]
    dq = st["dq_mull"][frame_idx]
    t_fs = st["t_fs_frames"]
    t_now = float(t_fs[frame_idx])
    t_fs_plot = st["t_fs_plot"]
    t_fs_mull = st["t_fs_mull"]
    d_dip = st["d_dip"]
    d_dip_plot = st["d_dip_plot"]
    k_plot_now = min(len(t_fs_plot) - 1, frame_idx * st["plot_stride"])
    k_mull_now = min(len(t_fs_mull) - 1, frame_idx * st["mull_frame_stride"])
    e_fine = st["e_fine"]
    t_fs_fine = st["t_fs_fine"]
    e_now = st["e_frames"][frame_idx]
    frag_dq = st["frag_dq"]  # list of (name, color, series_me) at t_fs_mull resolution
    fe_spin_me = st["fe_spin_me"]
    cov_bonds = st["cov_bonds"]
    coord_bonds = st["coord_bonds"]
    is_long_mode = st["is_long_mode"]
    is_ultra_long = st["is_ultra_long"]
    cmap = _make_diverging_cmap()

    # Smooth power-law compression so both strong core peaks & delicate ring ripples shine
    vmax_rho = st["vmax_rho"]
    x_norm = np.clip(rho_2d / vmax_rho, -1.0, 1.0)
    rho_vis = np.sign(x_norm) * (np.abs(x_norm) ** 0.72)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#090D16")
    gs = GridSpec(
        3, 2, figure=fig,
        width_ratios=[1.52, 1.0],
        left=0.035, right=0.975, top=(0.868 if is_long_mode else 0.880), bottom=0.075,
        wspace=0.18, hspace=(0.48 if is_long_mode else 0.36),
    )

    # ---------------- Top HUD Banner ----------------
    n_ex_tot = st["n_exact_steps"]
    step_now = int(round(frame_idx / max(1, len(t_fs) - 1) * n_ex_tot))
    fig.text(
        0.035, 0.949, st["title"],
        color="#F8FAFC", fontsize=13.2, fontweight="bold", family="DejaVu Sans",
    )
    p_desc_hud = st["pulse_desc"].replace(" (inputfield.fld)", "").replace(" Free Evolution", " Free") if case == "crambin" else st["pulse_desc"]
    fig.text(
        0.035, 0.914,
        f"{p_desc_hud}  ·  {st['method_label']} {st['precision_label']} (K={st['k_roll']}x)  ·  "
        f"ΔTr={st['trace_err_max']:.1e} · Idem={st['idempotency_max']:.1e}",
        color="#94A3B8", fontsize=(7.3 if case == "crambin" else 7.8), family="DejaVu Sans",
    )
    time_lbl = (
        f"t = {t_now:6.2f} fs  ({t_now / 1000.0:.3f} ps)"
        if is_ultra_long
        else f"t = {t_now:6.3f} fs  ({t_now * 1000:7.1f} as)"
    )
    fig.text(
        0.975, 0.949,
        time_lbl,
        color="#38BDF8", fontsize=13.2, fontweight="bold", ha="right", family="DejaVu Sans Mono",
    )
    ref_lbl = "Exact" if case == "crambin" else "Fort"
    fig.text(
        0.975, 0.914,
        f"Step {step_now:,d} / {n_ex_tot:,d}  ·  {ref_lbl} {st['fort_str']} → Fast {st['neural_str']}",
        color="#A7F3D0", fontsize=(7.5 if case == "crambin" else 8.0), ha="right", family="DejaVu Sans Mono",
    )

    # ---------------- Left Main Panel: Molecular Electron Density + Mulliken Charges ----------------
    ax_m = fig.add_subplot(gs[:, 0])
    ax_m.set_facecolor("#090D16")
    extent = [float(u_lin[0]), float(u_lin[-1]), float(v_lin[0]), float(v_lin[-1])]
    im = ax_m.imshow(
        rho_vis,
        origin="lower",
        extent=extent,
        cmap=cmap,
        vmin=-1.0,
        vmax=1.0,
        interpolation="bicubic",
        zorder=1,
    )
    # Crisp iso-contours on electron gain / loss clouds (only for levels inside current range)
    r_min_v, r_max_v = float(np.min(rho_vis)), float(np.max(rho_vis))
    c_levels = [lv for lv in (-0.65, -0.35, 0.35, 0.65) if r_min_v < lv < r_max_v]
    if c_levels:
        col_map = {-0.65: "#7DD3FC", -0.35: "#38BDF8", 0.35: "#FB923C", 0.65: "#FEF08A"}
        lw_map = {-0.65: 0.9, -0.35: 0.55, 0.35: 0.55, 0.65: 0.9}
        ax_m.contour(
            u_lin, v_lin, rho_vis,
            levels=c_levels,
            colors=[col_map[lv] for lv in c_levels],
            linewidths=[lw_map[lv] for lv in c_levels],
            alpha=0.55,
            zorder=2,
        )

    # Depth-sorted bonds (normalize w in [0, 1])
    w_min, w_max = float(np.min(w_at)), float(np.max(w_at))
    w_span = max(w_max - w_min, 1e-3)
    depth_norm = (w_at - w_min) / w_span

    # In Ehrenfest mode, draw faint equilibrium ghost skeleton underneath moving bonds/atoms!
    if ehrenfest_mode and len(cov_bonds) > 0:
        segs_eq = np.stack(
            [
                np.column_stack([u_at_eq[cov_bonds[:, 0]], v_at_eq[cov_bonds[:, 0]]]),
                np.column_stack([u_at_eq[cov_bonds[:, 1]], v_at_eq[cov_bonds[:, 1]]]),
            ],
            axis=1,
        )
        ax_m.add_collection(
            LineCollection(segs_eq, colors="#64748B", linewidths=(0.6 if case == "crambin" else 1.2), linestyles="dotted", alpha=0.28, zorder=2.6)
        )

    if len(cov_bonds) > 0:
        b_depth = 0.5 * (depth_norm[cov_bonds[:, 0]] + depth_norm[cov_bonds[:, 1]])
        order_b = np.argsort(b_depth)
        segs = np.stack(
            [
                np.column_stack([u_at[cov_bonds[order_b, 0]], v_at[cov_bonds[order_b, 0]]]),
                np.column_stack([u_at[cov_bonds[order_b, 1]], v_at[cov_bonds[order_b, 1]]]),
            ],
            axis=1,
        )
        alphas_b = (0.20 + 0.48 * b_depth[order_b]) if case == "crambin" else (0.32 + 0.50 * b_depth[order_b])
        cols_b = [(0.80, 0.85, 0.92, float(a)) for a in alphas_b]
        ax_m.add_collection(LineCollection(segs, colors=cols_b, linewidths=(0.72 if case == "crambin" else 1.55), zorder=3))

    if len(coord_bonds) > 0:
        segs_c = np.stack(
            [
                np.column_stack([u_at[coord_bonds[:, 0]], v_at[coord_bonds[:, 0]]]),
                np.column_stack([u_at[coord_bonds[:, 1]], v_at[coord_bonds[:, 1]]]),
            ],
            axis=1,
        )
        ax_m.add_collection(
            LineCollection(
                segs_c,
                colors="#FACC15" if case == "crambin" else ("#34D399" if case == "chlorophyll" else "#FBBF24"),
                linewidths=2.1 if case == "crambin" else 1.6,
                linestyles="solid" if case == "crambin" else "dashed",
                alpha=0.92 if case == "crambin" else 0.72,
                zorder=3.5,
            )
        )

    # Depth-sorted atoms + pulsing Mulliken charge halos!
    vmax_q = st["vmax_q"]
    order_a = np.argsort(w_at)
    for idx_a in order_a:
        z = int(iz[idx_a])
        ua, va = float(u_at[idx_a]), float(v_at[idx_a])
        dq_a = float(dq[idx_a])  # positive = +charge (electron loss, cyan); negative = -charge (electron gain, amber)
        q_mag = min(1.0, abs(dq_a) / vmax_q)
        if q_mag > 0.04:
            halo_col = "#38BDF8" if dq_a > 0 else "#FB923C"
            h_scale = 0.36 if case == "crambin" else (1.25 if z in (12, 26) else 1.0)
            halo_sz = (120.0 + 950.0 * (q_mag ** 1.15)) * h_scale
            ax_m.scatter(
                [ua], [va], s=halo_sz, color=halo_col,
                alpha=0.14 + 0.42 * (q_mag ** 0.85), edgecolors="none", zorder=4,
            )
            if q_mag > 0.20:
                ax_m.scatter(
                    [ua], [va], s=halo_sz * 0.48, facecolor="none",
                    edgecolors=halo_col, linewidths=(0.75 if case == "crambin" else 1.1), alpha=0.65 * q_mag, zorder=4.2,
                )
        d_scale = 0.78 + 0.34 * float(depth_norm[idx_a])
        if case == "crambin":
            c_mult = 0.56 if z == 16 else (0.18 if z == 1 else 0.28)
            sz = ATOM_SIZE_BASE.get(z, 65.0) * d_scale * c_mult
        else:
            sz = ATOM_SIZE_BASE.get(z, 65.0) * d_scale * (2.2 if case == "hcl" else 1.0)
        ax_m.scatter(
            [ua], [va], s=sz, color=CPK_COLOR.get(z, "#CBD5E1"),
            edgecolors="#090D16", linewidths=(0.35 if case == "crambin" else 0.9), alpha=0.92, zorder=5 + 0.001 * float(w_at[idx_a]),
        )

    # Subtle key atom/fragment callouts for Heme and HCl (with dark halo for readability)
    if case == "hcl":
        import matplotlib.patheffects as pe
        halo_pe = [pe.withStroke(linewidth=2.8, foreground="#090D16", alpha=0.92)]
        for idx_a in range(len(iz)):
            z = int(iz[idx_a])
            lbl = "Cl" if z == 17 else "H"
            col_l = "#86EFAC" if z == 17 else "#F8FAFC"
            ax_m.text(
                u_at[idx_a], v_at[idx_a] + (0.34 if z == 17 else 0.28), lbl,
                color=col_l, fontsize=11.0, fontweight="bold", ha="center", path_effects=halo_pe, zorder=7,
            )
    elif case == "chlorophyll" and st["fe_idx"] >= 0:
        import matplotlib.patheffects as pe
        halo_pe = [pe.withStroke(linewidth=2.6, foreground="#090D16", alpha=0.92)]
        mi = st["fe_idx"]
        ax_m.text(
            u_at[mi] + 0.50, v_at[mi] - 0.56, "Mg²⁺",
            color="#86EFAC", fontsize=9.8, fontweight="bold", path_effects=halo_pe, zorder=7,
        )
    elif case == "heme" and st["fe_idx"] >= 0:
        import matplotlib.patheffects as pe
        halo_pe = [pe.withStroke(linewidth=2.6, foreground="#090D16", alpha=0.9)]
        fi = st["fe_idx"]
        ax_m.text(
            u_at[fi] + 0.48, v_at[fi] - 0.55, "Fe",
            color="#FDE68A", fontsize=9.5, fontweight="bold", path_effects=halo_pe, zorder=7,
        )
        for nm, idx_list, _col_f in st["fragments"]:
            if "NO" in nm:
                um, vm = float(np.mean(u_at[idx_list])), float(np.mean(v_at[idx_list]))
                ax_m.text(um + 0.42, vm + 0.36, "NO", color="#7DD3FC", fontsize=8.8, fontweight="bold", path_effects=halo_pe, zorder=7)
            elif "His" in nm:
                um, vm = float(np.mean(u_at[idx_list])), float(np.mean(v_at[idx_list]))
                ax_m.text(um - 1.15, vm - 0.72, "His", color="#C4B5FD", fontsize=8.5, fontweight="bold", path_effects=halo_pe, zorder=7)

    # Live electric field vector E(t) in bottom-left inset compass
    u_lim = float(u_lin[-1])
    v_lim = float(v_lin[-1])
    eu = float(np.dot(e_now, st["u_vec"]))
    ev = float(np.dot(e_now, st["v_vec"]))
    e_max = st["e_max"]
    cx_e, cy_e = -0.76 * u_lim, -0.74 * v_lim
    r_comp = 0.14 * u_lim
    circ = plt.Circle((cx_e, cy_e), r_comp, facecolor="#111827", edgecolor="#334155", linewidth=1.0, alpha=0.85, zorder=6)
    ax_m.add_patch(circ)
    if np.hypot(eu, ev) > 0.02 * e_max:
        ax_m.add_patch(
            FancyArrowPatch(
                (cx_e, cy_e),
                (cx_e + r_comp * eu / e_max, cy_e + r_comp * ev / e_max),
                arrowstyle="-|>,head_length=5,head_width=3.2",
                color="#A3E635", linewidth=2.0, zorder=7,
            )
        )
    elif is_long_mode and t_now > st["pump_end_fs"]:
        ax_m.text(cx_e, cy_e, "FREE", color="#64748B", fontsize=7.5, ha="center", va="center", fontweight="bold", zorder=7)
    ax_m.text(cx_e, cy_e - r_comp - 0.068 * v_lim, "Laser E(t)", color="#A3E635", fontsize=8.0, ha="center", fontweight="bold", zorder=7)

    # Live induced dipole vector Delta mu(t) anchored near origin
    du = float(np.dot(d_dip[frame_idx], st["u_vec"]))
    dv = float(np.dot(d_dip[frame_idx], st["v_vec"]))
    d_max = st["d_max"]
    if np.hypot(du, dv) > 0.03 * d_max:
        arrow_len = 0.36 * u_lim
        ax_m.add_patch(
            FancyArrowPatch(
                (0.0, 0.0),
                (arrow_len * du / d_max, arrow_len * dv / d_max),
                arrowstyle="-|>,head_length=7,head_width=4.5",
                color="#F472B6", linewidth=2.5, alpha=0.92, zorder=7.5,
            )
        )

    # Scale bar (1 Å for HCl, 5 Å for 642-atom Crambin, 2 Å for other biomolecules) in bottom-right
    bar_ang = 1.0 if case == "hcl" else (5.0 if case == "crambin" else 2.0)
    sx0 = 0.56 * u_lim
    sy0 = -0.84 * v_lim
    ax_m.plot([sx0, sx0 + bar_ang], [sy0, sy0], color="#E2E8F0", linewidth=2.2, zorder=7)
    ax_m.text(sx0 + 0.5 * bar_ang, sy0 + 0.042 * v_lim, f"{bar_ang:.1f} Å", color="#E2E8F0", fontsize=8.2, ha="center", zorder=7)

    if ehrenfest_mode:
        rms_now = float(st["rms_nuc_disp_pm"][k_plot_now])
        b_now = float(st["bond_trace_pm"][k_plot_now])
        n_vm = int(st["n_vib_modes"])
        m_lbl = "mode" if n_vm == 1 else "modes"
        ax_m.text(
            0.982, 0.905,
            f"Ehrenfest {st['temp_k']:.0f} K · {n_vm} DFT {m_lbl} · ×{st['vib_vis_amp']:.0f} visual\n"
            f"{st['bond_trace_label']}: {b_now:+.2f} pm · RMS disp: {rms_now:.2f} pm",
            transform=ax_m.transAxes, ha="right", va="top",
            color="#A7F3D0", fontsize=7.5, fontweight="bold", family="DejaVu Sans Mono",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#0B1324", edgecolor="#10B981", alpha=0.88, linewidth=1.0),
            zorder=8.5,
        )

    # Color-coded legend pill at top of molecular canvas
    from matplotlib.lines import Line2D
    leg_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FB923C", markersize=7.5, label="e⁻ gain (−Δq)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#38BDF8", markersize=7.5, label="e⁻ loss (+Δq)"),
        Line2D([0], [0], color="#F472B6", lw=2.4, label="Dipole Δμ(t)"),
    ]
    leg = ax_m.legend(
        handles=leg_handles, loc="upper left", ncol=3, fontsize=8.0,
        frameon=True, facecolor="#111827", edgecolor="#334155", framealpha=0.88,
        labelcolor="#E2E8F0", handletextpad=0.45, columnspacing=1.0,
    )
    leg.set_zorder(8)

    ax_m.set_xlim(extent[0], extent[1])
    ax_m.set_ylim(extent[2], extent[3])
    ax_m.set_aspect("equal")
    ax_m.set_xticks([])
    ax_m.set_yticks([])
    for sp in ax_m.spines.values():
        sp.set_edgecolor("#1E293B")
        sp.set_linewidth(1.2)

    # Horizontal slim colorbar below molecular panel
    cax = fig.add_axes([0.055, 0.035, 0.51, 0.016])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([-1.0, 0.0, 1.0])
    cb.set_ticklabels([f"−{vmax_rho:.2g} (e⁻ loss)", "0", f"+{vmax_rho:.2g} e⁻/Bohr² (e⁻ gain)"])
    cb.ax.tick_params(colors="#94A3B8", labelsize=7.8, length=2)
    cb.outline.set_edgecolor("#334155")

    # ---------------- Right Telemetry Panel 1: Live Sharpening UV-Vis Spectrum (long mode) OR Laser E(t) ----------------
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_facecolor("#111827")
    if ehrenfest_mode:
        e_lo, e_hi = st["e_min_ev"], st["e_max_ev"]
        ev_grid, spec_cur = _compute_uvvis_np(
            d_dip_plot[: max(12, k_plot_now + 1)], st["dt_macro"], e_min_ev=e_lo, e_max_ev=e_hi
        )
        s_peak_cur = float(np.max(spec_cur))
        spec_norm = (spec_cur / s_peak_cur) if s_peak_cur > 1e-12 else spec_cur
        ax1.plot(
            st["ev_clamped_full"], st["spec_clamped_full"], color="#F59E0B", lw=1.15, ls="--", alpha=0.86,
            label="Clamped Nuclei",
        )
        ax1.fill_between(ev_grid, 0.0, spec_norm, color="#34D399", alpha=0.24)
        ax1.plot(ev_grid, spec_norm, color="#34D399", lw=1.40, label=f"Ehrenfest {st['temp_k']:.0f}K ({t_now:.1f} fs)")
        ax1.set_title(
            f"Clamped vs {st['temp_k']:.0f} K Ehrenfest Spectrum (Vibronic Broadening)",
            color="#E2E8F0", fontsize=8.7, fontweight="bold", pad=4,
        )
        ax1.set_xlabel("Excitation Energy [eV]", color="#94A3B8", fontsize=7.5, labelpad=1)
        ax1.set_xlim(e_lo, e_hi)
        ax1.set_ylim(0.0, 1.24)
        ax1.set_yticks([0.0, 0.5, 1.0])
        ax1.legend(
            loc="upper right", fontsize=6.9, frameon=True, facecolor="#111827",
            edgecolor="none", framealpha=0.82, labelcolor="#CBD5E1", ncol=2,
        )
    elif is_long_mode:
        e_lo, e_hi = st["e_min_ev"], st["e_max_ev"]
        ev_grid, spec_cur = _compute_uvvis_np(
            d_dip_plot[: max(12, k_plot_now + 1)], st["dt_macro"], e_min_ev=e_lo, e_max_ev=e_hi
        )
        s_peak_cur = float(np.max(spec_cur))
        spec_norm = (spec_cur / s_peak_cur) if s_peak_cur > 1e-12 else spec_cur
        has_exact_ref = len(st["ev_ref_exact"]) > 0
        if has_exact_ref:
            ax1.plot(
                st["ev_ref_exact"], st["spec_ref_exact"], color="#F59E0B", lw=1.15, ls="--", alpha=0.88,
                label=st["ref_label"],
            )
            ax1.fill_between(ev_grid, 0.0, spec_norm, color="#38BDF8", alpha=0.22)
            ax1.plot(ev_grid, spec_norm, color="#38BDF8", lw=1.35, label=f"Fast {t_now:.1f} fs")
        elif is_ultra_long:
            # 3-tier resolution comparison: 1x (blurry) vs 10x (bands) vs live ->100x (lines)!
            lbl_1x = "1.0 fs (1x)" if case == "crambin" else "2.4 fs (1x)"
            lbl_10x = "9.7 fs (10x)" if case == "crambin" else "24 fs (10x)"
            ax1.plot(
                st["ev_short"], st["spec_short"], color="#475569", lw=0.95, ls=":",
                label=lbl_1x,
            )
            ax1.plot(
                st["ev_mid"], st["spec_mid"], color="#F59E0B", lw=1.05, ls="--", alpha=0.82,
                label=lbl_10x,
            )
            ax1.fill_between(ev_grid, 0.0, spec_norm, color="#38BDF8", alpha=0.22)
            ax1.plot(ev_grid, spec_norm, color="#38BDF8", lw=1.25, label=f"Live {t_now:.0f} fs")
        else:
            lbl_sh = "1.0 fs res (blurry)" if case == "crambin" else "2.4 fs res (blurry)"
            ax1.plot(
                st["ev_short"], st["spec_short"], color="#64748B", lw=1.1, ls="--",
                label=lbl_sh,
            )
            ax1.fill_between(ev_grid, 0.0, spec_norm, color="#38BDF8", alpha=0.22)
            ax1.plot(ev_grid, spec_norm, color="#38BDF8", lw=1.45, label=f"Live {t_now:.1f} fs UV-Vis")
        res_ev = (2.0 * np.pi * 27.211386) / max(10.0, float(k_plot_now) * st["dt_macro"])
        res_str = f"{res_ev * 1000.0:.0f} meV" if res_ev < 0.10 else f"{min(res_ev, 9.9):.2f} eV"
        ax1.set_title(
            f"Live Sharpening UV-Vis Spectrum S(ω) [ΔE ≈ {res_str}]",
            color="#E2E8F0", fontsize=9.0, fontweight="bold", pad=4,
        )
        ax1.set_xlabel("Excitation Energy [eV]", color="#94A3B8", fontsize=7.5, labelpad=1)
        ax1.set_xlim(e_lo, e_hi)
        ax1.set_ylim(0.0, 1.24)
        ax1.set_yticks([0.0, 0.5, 1.0])
        ax1.legend(
            loc="upper right", fontsize=6.8 if (is_ultra_long and not has_exact_ref) else 7.0, frameon=True, facecolor="#111827",
            edgecolor="none", framealpha=0.80, labelcolor="#CBD5E1", ncol=3 if (is_ultra_long and not has_exact_ref) else 2,
        )
    else:
        e_mag_f = np.linalg.norm(e_fine, axis=1)
        eu_f = e_fine @ st["u_vec"]
        ev_f = e_fine @ st["v_vec"]
        ax1.fill_between(t_fs_fine, -e_mag_f, e_mag_f, color="#84CC16", alpha=0.14)
        ax1.plot(t_fs_fine, eu_f, color="#A3E635", lw=1.25, label="E_u (in-plane)")
        ax1.plot(t_fs_fine, ev_f, color="#4ADE80", lw=1.0, alpha=0.75, label="E_v (in-plane)")
        ax1.axvline(t_now, color="#F8FAFC", lw=1.2, ls="--", alpha=0.85)
        ax1.scatter([t_now], [eu], color="#A3E635", s=26, zorder=5)
        ax1.set_title("Applied Laser Electric Field E(t) [a.u.]", color="#E2E8F0", fontsize=9.2, fontweight="bold", pad=4)
        ax1.set_xlim(0.0, float(t_fs[-1]))
        ax1.set_ylim(-1.18 * e_max, 1.18 * e_max)
        ax1.legend(loc="upper right", fontsize=7.2, frameon=False, labelcolor="#CBD5E1", ncol=2)

    # ---------------- Right Telemetry Panel 2: Induced Dipole Delta mu(t) ----------------
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.set_facecolor("#111827")
    if is_long_mode and st["pump_end_fs"] > 0.0:
        ax2.axvspan(0.0, st["pump_end_fs"], color="#84CC16", alpha=0.14, label="Pump")
    d_mag_p = st["d_mag_plot"]
    lw_c = 0.45 if is_ultra_long else 0.85
    al_c = 0.52 if is_ultra_long else 0.75
    step_d = st["dip_draw_step"]
    if ehrenfest_mode and st.get("d_clamped_env") is not None:
        cl_env = st["d_clamped_env"]
        ehr_env = st["d_env_plot"]
        ax2.plot(t_fs_plot[::step_d], cl_env[::step_d], color="#F59E0B", lw=0.95, ls="--", alpha=0.68, label="Clamped |Δμ|")
        ax2.plot(t_fs_plot[::step_d], d_dip_plot[::step_d, 0], color="#38BDF8", lw=0.65, alpha=0.55, label="Ehr Δμ_x")
        ax2.plot(t_fs_plot[::step_d], d_dip_plot[::step_d, 1], color="#F472B6", lw=0.65, alpha=0.50, label="Ehr Δμ_y")
        ax2.plot(t_fs_plot[: k_plot_now + 1 : step_d], ehr_env[: k_plot_now + 1 : step_d], color="#34D399", lw=1.45, alpha=0.96, label="300K Env.")
        ax2.scatter([t_now], [ehr_env[k_plot_now]], color="#34D399", s=28, zorder=5)
        ax2.axvline(t_now, color="#F8FAFC", lw=1.2, ls="--", alpha=0.85)
        ax2.set_title(f"Dipole Vibronic Decoherence: Clamped vs {st['temp_k']:.0f} K Ensemble [Debye]", color="#E2E8F0", fontsize=8.6, fontweight="bold", pad=4)
        ax2.set_xlim(0.0, float(t_fs[-1]))
        ax2.set_ylim(-1.15 * d_max, 1.15 * d_max)
        ax2.legend(loc="upper right", fontsize=6.6, frameon=True, facecolor="#111827", edgecolor="none", framealpha=0.80, labelcolor="#CBD5E1", ncol=4)
    else:
        ax2.plot(t_fs_plot[::step_d], d_dip_plot[::step_d, 0], color="#38BDF8", lw=lw_c, alpha=al_c, label="Δμ_x")
        ax2.plot(t_fs_plot[::step_d], d_dip_plot[::step_d, 1], color="#F472B6", lw=lw_c, alpha=al_c, label="Δμ_y")
        ax2.plot(t_fs_plot[::step_d], d_dip_plot[::step_d, 2], color="#FBBF24", lw=lw_c, alpha=al_c, label="Δμ_z")
        if is_ultra_long:
            env_p = st["d_env_plot"]
            ax2.plot(t_fs_plot[: k_plot_now + 1 : step_d], env_p[: k_plot_now + 1 : step_d], color="#F8FAFC", lw=1.35, alpha=0.95, label="Beat Env.")
            ax2.scatter([t_now], [env_p[k_plot_now]], color="#F472B6", s=28, zorder=5)
        else:
            ax2.plot(t_fs_plot[: k_plot_now + 1], d_mag_p[: k_plot_now + 1], color="#F8FAFC", lw=1.25, alpha=0.92, label="|Δμ|")
            ax2.scatter([t_now], [d_mag_p[k_plot_now]], color="#F472B6", s=28, zorder=5)
        ax2.axvline(t_now, color="#F8FAFC", lw=1.2, ls="--", alpha=0.85)
        ax2.set_title("Induced Molecular Dipole Δμ(t) [Debye]", color="#E2E8F0", fontsize=9.2, fontweight="bold", pad=4)
        ax2.set_xlim(0.0, float(t_fs[-1]))
        ax2.set_ylim(-1.15 * d_max, 1.15 * d_max)
        ax2.legend(
            loc="upper right", fontsize=6.7, frameon=True, facecolor="#111827",
            edgecolor="none", framealpha=0.78, labelcolor="#CBD5E1", ncol=5 if is_long_mode else 4,
        )

    # ---------------- Right Telemetry Panel 3: Nuclear Vibrational Motion (Ehrenfest) OR Fragment Charge Transfer ----------------
    ax3 = fig.add_subplot(gs[2, 1])
    ax3.set_facecolor("#111827")
    ax3.axhline(0.0, color="#334155", lw=0.8)
    if ehrenfest_mode:
        b_tr = st["bond_trace_pm"]
        r_tr = st["rms_nuc_disp_pm"]
        ax3.plot(t_fs_plot[::step_d], b_tr[::step_d], color="#34D399", lw=0.75, alpha=0.28)
        ax3.plot(t_fs_plot[: k_plot_now + 1 : step_d], b_tr[: k_plot_now + 1 : step_d], color="#34D399", lw=1.45, label=st["bond_trace_label"])
        ax3.scatter([t_now], [b_tr[k_plot_now]], color="#34D399", s=28, zorder=5)
        ax3.plot(t_fs_plot[: k_plot_now + 1 : step_d], r_tr[: k_plot_now + 1 : step_d], color="#A78BFA", lw=1.15, ls="--", label="All-atom RMS disp")
        ax3.scatter([t_now], [r_tr[k_plot_now]], color="#A78BFA", s=22, zorder=5)
        ax3.axvline(t_now, color="#F8FAFC", lw=1.2, ls="--", alpha=0.85)
        y_lim_pm = max(0.5, 1.25 * max(float(np.max(np.abs(b_tr))), float(np.max(r_tr))))
        ax3.set_title(
            f"Live Nuclear Motion [pm]  (Symplectic ΔE_tot = {st['e_tot_drift_ha']:.1e} Ha)",
            color="#E2E8F0", fontsize=8.6, fontweight="bold", pad=4,
        )
        ax3.set_xlabel("Time [fs]", color="#94A3B8", fontsize=8.5)
        ax3.set_xlim(0.0, float(t_fs[-1]))
        ax3.set_ylim(-y_lim_pm, 1.15 * y_lim_pm)
        ax3.legend(loc="upper right", fontsize=6.9, frameon=True, facecolor="#111827", edgecolor="none", framealpha=0.82, labelcolor="#CBD5E1", ncol=2)
    else:
        if is_long_mode and st["pump_end_fs"] > 0.0:
            ax3.axvspan(0.0, st["pump_end_fs"], color="#84CC16", alpha=0.12)
        lw_f_bg = 0.55 if is_ultra_long else 0.9
        lw_f_fg = 0.85 if is_ultra_long else 1.35
        for f_name, f_col, f_ser in frag_dq:
            ax3.plot(t_fs_mull, f_ser, color=f_col, lw=lw_f_bg, alpha=0.25)
            ax3.plot(t_fs_mull[: k_mull_now + 1], f_ser[: k_mull_now + 1], color=f_col, lw=lw_f_fg, label=f_name)
            ax3.scatter([t_now], [f_ser[k_mull_now]], color=f_col, s=24, zorder=5)
        if fe_spin_me is not None:
            ax3.plot(t_fs_mull[: k_mull_now + 1], fe_spin_me[: k_mull_now + 1], color="#FDE047", lw=0.95 if is_ultra_long else 1.1, ls=":", label="Fe ΔSpin")
        ax3.axvline(t_now, color="#F8FAFC", lw=1.2, ls="--", alpha=0.85)
        ax3.set_title("Fragment Mulliken Charge Transfer ΔQ(t) [me⁻]", color="#E2E8F0", fontsize=9.2, fontweight="bold", pad=4)
        ax3.set_xlabel("Time [fs]", color="#94A3B8", fontsize=8.5)
        ax3.set_xlim(0.0, float(t_fs[-1]))
        ax3.set_ylim(-1.20 * st["frag_max_me"], 1.48 * st["frag_max_me"])
        ax3.legend(
            loc="upper right", fontsize=6.8, frameon=True, facecolor="#111827",
            edgecolor="none", framealpha=0.80, labelcolor="#CBD5E1", ncol=2,
        )

    for ax in (ax1, ax2, ax3):
        ax.tick_params(colors="#94A3B8", labelsize=7.6)
        ax.grid(color="#1E293B", linewidth=0.6, alpha=0.8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#1F2937")

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf.tobytes()


def run_render(args: argparse.Namespace) -> None:
    """Render `.mp4`, `.gif`, and keyframe preview `.png`s from an `.npz` animation bundle."""
    import multiprocessing as mp
    import subprocess
    import time

    from PIL import Image

    data_path = Path(args.data)
    d = np.load(data_path, allow_pickle=False)
    case = str(d["case"])
    iz = np.asarray(d["iz"], dtype=np.int32)
    rqm_bohr = np.asarray(d["rqm_bohr"], dtype=np.float64)
    origin_bohr = np.asarray(d["origin_bohr"], dtype=np.float64)
    u_vec = np.asarray(d["u_vec"], dtype=np.float64)
    v_vec = np.asarray(d["v_vec"], dtype=np.float64)
    w_vec = np.asarray(d["w_vec"], dtype=np.float64)
    rho_diff_2d = np.asarray(d["rho_diff_2d"], dtype=np.float32)
    dq_mull = np.asarray(d["dq_mull"], dtype=np.float32)
    ds_mull = np.asarray(d["ds_mull"], dtype=np.float32)
    dipoles = np.asarray(d["dipoles"], dtype=np.float64)
    d_dip = dipoles - dipoles[0:1]
    has_full = "dipoles_full" in d.files
    if has_full:
        dips_full = np.asarray(d["dipoles_full"], dtype=np.float64)
        d_dip_plot = dips_full - dips_full[0:1]
        dq_plot = np.asarray(d["dq_full"], dtype=np.float32)
        ds_plot = np.asarray(d["ds_full"], dtype=np.float32)
        t_fs_plot = np.asarray(d["t_fs_full"], dtype=np.float64)
        plot_stride = int(d["frame_stride"])
        mull_stride = int(d["mull_stride"]) if "mull_stride" in d.files else 1
        t_fs_mull = np.asarray(d["t_fs_mull"], dtype=np.float64) if "t_fs_mull" in d.files else t_fs_plot
        mull_frame_stride = max(1, plot_stride // mull_stride)
    else:
        d_dip_plot = d_dip
        dq_plot = dq_mull
        ds_plot = ds_mull
        t_fs_plot = np.asarray(d["t_fs_frames"], dtype=np.float64)
        t_fs_mull = t_fs_plot
        plot_stride = 1
        mull_frame_stride = 1

    e_frames = np.asarray(d["e_frames"], dtype=np.float64)
    e_fine = np.asarray(d["e_fine"], dtype=np.float64)
    t_fs_frames = np.asarray(d["t_fs_frames"], dtype=np.float64)
    t_fs_fine = np.asarray(d["t_fs_fine"], dtype=np.float64)
    dt_macro = float(d["dt_macro"])
    ev_ref_exact = np.asarray(d["ev_ref_exact"], dtype=np.float64) if "ev_ref_exact" in d.files else np.zeros((0,), dtype=np.float64)
    spec_ref_exact = np.asarray(d["spec_ref_exact"], dtype=np.float64) if "spec_ref_exact" in d.files else np.zeros((0,), dtype=np.float64)
    is_long_mode = (float(t_fs_frames[-1]) >= 8.0) or (case in ("hcl", "crambin"))
    is_ultra_long = float(t_fs_frames[-1]) >= 80.0
    e_min_ev = 1.5 if case == "hcl" else (0.5 if case == "crambin" else 0.3)
    e_max_ev = 24.0 if case == "hcl" else (11.0 if case == "crambin" else 10.0)

    # Precompute 1x and 10x reference spectra for live sharpening comparison!
    ev_short = spec_short = np.zeros((0,), dtype=np.float64)
    ev_mid = spec_mid = np.zeros((0,), dtype=np.float64)
    pump_end_fs = 0.0
    if is_long_mode:
        t_sh_fs = 0.97 if case == "crambin" else 2.4
        t_md_fs = 9.68 if case == "crambin" else 24.0
        n_short = min(len(d_dip_plot), max(32, int(round(t_sh_fs / (dt_macro * FS_PER_AU)))))
        ev_short, s_sh = _compute_uvvis_np(d_dip_plot[:n_short], dt_macro, e_min_ev=e_min_ev, e_max_ev=e_max_ev)
        if np.max(s_sh) > 1e-12:
            spec_short = s_sh / float(np.max(s_sh))
        if is_ultra_long:
            n_mid = min(len(d_dip_plot), max(64, int(round(t_md_fs / (dt_macro * FS_PER_AU)))))
            ev_mid, s_md = _compute_uvvis_np(d_dip_plot[:n_mid], dt_macro, e_min_ev=e_min_ev, e_max_ev=e_max_ev)
            if np.max(s_md) > 1e-12:
                spec_mid = s_md / float(np.max(s_md))
        e_norm_f = np.linalg.norm(e_fine, axis=1)
        nz = np.where(e_norm_f > 0.02 * float(np.max(e_norm_f)))[0]
        pump_end_fs = float(t_fs_fine[nz[-1]]) if len(nz) > 0 else 0.0

    d_mag_plot = np.linalg.norm(d_dip_plot, axis=1)
    dip_draw_step = max(1, len(d_dip_plot) // 6000)
    # Smooth sliding RMS beat envelope for 100x (~240 fs) dipole panel
    if is_ultra_long:
        win_pts = max(11, int(round(2.5 / (dt_macro * FS_PER_AU))))
        kern = np.ones(win_pts, dtype=np.float64) / float(win_pts)
        d_env_plot = np.sqrt(np.convolve(d_mag_plot ** 2, kern, mode="same")) * np.sqrt(2.0)
        # Preserve sharp initial pump spike accurately
        n_p_env = min(len(d_env_plot), int(round(3.0 / (dt_macro * FS_PER_AU))))
        d_env_plot[:n_p_env] = np.maximum(d_env_plot[:n_p_env], d_mag_plot[:n_p_env])
    else:
        d_env_plot = d_mag_plot

    coords_ang = rqm_bohr * BOHR_TO_ANG
    rel_ang = (rqm_bohr - origin_bohr[None, :]) * BOHR_TO_ANG
    u_at = rel_ang @ u_vec
    v_at = rel_ang @ v_vec
    w_at = rel_ang @ w_vec
    meta = detect_bonds_and_fragments(coords_ang, iz, case)

    # Fragment charge trajectories in millielectrons (me-) at full plot resolution
    frag_dq = []
    frag_max_me = 1e-3
    for nm, idx_list, col_f in meta["fragments"]:
        ser = np.sum(dq_plot[:, idx_list], axis=1) * 1000.0
        frag_dq.append((nm, col_f, ser))
        frag_max_me = max(frag_max_me, float(np.max(np.abs(ser))))

    fe_spin_me = None
    if int(d["open_shell"]) == 1 and meta["fe_idx"] >= 0:
        fe_spin_me = ds_plot[:, meta["fe_idx"]] * 1000.0
        frag_max_me = max(frag_max_me, float(np.max(np.abs(fe_spin_me))))

    n_exact_steps = int(d["n_exact_steps"])
    est_fort_s = (n_exact_steps if case == "crambin" else (n_exact_steps + 180)) * float(d["fort_ms_per_step"]) / 1000.0
    est_neural_s = float(d["roll_wall_s"])

    # Unpack optional Ehrenfest moving-nuclei & Clamped-vs-300K comparison arrays
    ehrenfest_mode = int(d["ehrenfest_mode"]) == 1 if "ehrenfest_mode" in d.files else False
    u_at_frames = v_at_frames = w_at_frames = None
    ev_clamped_full = spec_clamped_full = np.zeros((0,), dtype=np.float64)
    d_clamped_env = None
    bond_trace_pm = rms_nuc_disp_pm = np.zeros_like(t_fs_plot)
    bond_trace_label = ""
    temp_k_r = 0.0
    n_vib_modes_r = 0
    vib_vis_amp_r = 1.0
    e_tot_drift_ha_r = 0.0
    if ehrenfest_mode:
        temp_k_r = float(d["temp_k"])
        n_vib_modes_r = int(d["n_vib_modes"])
        vib_vis_amp_r = float(d["vib_vis_amp"])
        e_tot_drift_ha_r = float(d["e_tot_drift_ha"])
        bond_trace_pm = np.asarray(d["bond_trace_pm"], dtype=np.float64)
        bond_trace_label = str(d["bond_trace_label"])
        rms_nuc_disp_pm = np.asarray(d["rms_nuc_disp_pm"], dtype=np.float64)
        rqm_f = np.asarray(d["rqm_frames_bohr"], dtype=np.float64)  # (N_frames, N_atom, 3)
        rqm_vis = rqm_bohr[None, :, :] + vib_vis_amp_r * (rqm_f - rqm_bohr[None, :, :])
        rel_f_ang = (rqm_vis - origin_bohr[None, None, :]) * BOHR_TO_ANG
        u_at_frames = np.einsum("fac,c->fa", rel_f_ang, u_vec)
        v_at_frames = np.einsum("fac,c->fa", rel_f_ang, v_vec)
        w_at_frames = np.einsum("fac,c->fa", rel_f_ang, w_vec)
        dips_cl = np.asarray(d["dips_clamped_full"], dtype=np.float64)
        d_cl = dips_cl - dips_cl[0:1]
        ev_c_f, s_c_f = _compute_uvvis_np(d_cl, dt_macro, e_min_ev=e_min_ev, e_max_ev=e_max_ev)
        if np.max(s_c_f) > 1e-12:
            ev_clamped_full = ev_c_f
            spec_clamped_full = s_c_f / float(np.max(s_c_f))
        win_e = max(11, int(round(1.5 / (dt_macro * FS_PER_AU))))
        kern_e = np.ones(win_e, dtype=np.float64) / float(win_e)
        d_cl_mag = np.linalg.norm(d_cl, axis=1)
        d_clamped_env = np.sqrt(np.convolve(d_cl_mag ** 2, kern_e, mode="same")) * np.sqrt(2.0)
        d_env_plot = np.sqrt(np.convolve(d_mag_plot ** 2, kern_e, mode="same")) * np.sqrt(2.0)
        n_p_e = min(len(d_env_plot), int(round(1.0 / (dt_macro * FS_PER_AU))))
        d_clamped_env[:n_p_e] = np.maximum(d_clamped_env[:n_p_e], d_cl_mag[:n_p_e])
        d_env_plot[:n_p_e] = np.maximum(d_env_plot[:n_p_e], d_mag_plot[:n_p_e])

    state = {
        "case": case,
        "title": str(d["title"]),
        "pulse_desc": str(d["pulse_desc"]),
        "iz": iz,
        "u_at": u_at,
        "v_at": v_at,
        "w_at": w_at,
        "u_at_frames": u_at_frames,
        "v_at_frames": v_at_frames,
        "w_at_frames": w_at_frames,
        "ehrenfest_mode": ehrenfest_mode,
        "temp_k": temp_k_r,
        "n_vib_modes": n_vib_modes_r,
        "vib_vis_amp": vib_vis_amp_r,
        "ev_clamped_full": ev_clamped_full,
        "spec_clamped_full": spec_clamped_full,
        "d_clamped_env": d_clamped_env,
        "bond_trace_pm": bond_trace_pm,
        "bond_trace_label": bond_trace_label,
        "rms_nuc_disp_pm": rms_nuc_disp_pm,
        "e_tot_drift_ha": e_tot_drift_ha_r,
        "u_vec": u_vec,
        "v_vec": v_vec,
        "u_lin_ang": np.asarray(d["u_lin_ang"], dtype=np.float32),
        "v_lin_ang": np.asarray(d["v_lin_ang"], dtype=np.float32),
        "rho_diff_2d": rho_diff_2d,
        "dq_mull": dq_mull,
        "d_dip": d_dip,
        "d_dip_plot": d_dip_plot,
        "d_mag_plot": d_mag_plot,
        "d_env_plot": d_env_plot,
        "dip_draw_step": dip_draw_step,
        "t_fs_plot": t_fs_plot,
        "t_fs_mull": t_fs_mull,
        "plot_stride": plot_stride,
        "mull_frame_stride": mull_frame_stride,
        "dt_macro": dt_macro,
        "is_long_mode": is_long_mode,
        "is_ultra_long": is_ultra_long,
        "e_min_ev": e_min_ev,
        "e_max_ev": e_max_ev,
        "ev_ref_exact": ev_ref_exact,
        "spec_ref_exact": spec_ref_exact,
        "ev_short": ev_short,
        "spec_short": spec_short,
        "ev_mid": ev_mid,
        "spec_mid": spec_mid,
        "pump_end_fs": pump_end_fs,
        "e_frames": e_frames,
        "e_fine": e_fine,
        "t_fs_frames": t_fs_frames,
        "t_fs_fine": t_fs_fine,
        "cov_bonds": meta["cov_bonds"],
        "coord_bonds": meta["coord_bonds"],
        "fragments": meta["fragments"],
        "fe_idx": meta["fe_idx"],
        "frag_dq": frag_dq,
        "fe_spin_me": fe_spin_me,
        "frag_max_me": frag_max_me,
        "vmax_rho": float(np.percentile(np.abs(rho_diff_2d), 99.85)) + 1e-8,
        "vmax_q": float(np.percentile(np.abs(dq_mull), 99.6)) + 1e-6,
        "e_max": float(np.max(np.linalg.norm(e_fine, axis=1))) + 1e-6,
        "d_max": float(np.max(np.linalg.norm(d_dip_plot, axis=1))) + 1e-6,
        "n_exact_steps": n_exact_steps,
        "k_roll": int(d["k_roll"]),
        "trace_err_max": float(d["trace_err_max"]),
        "idempotency_max": float(d["idempotency_max"]),
        "fort_str": _fmt_duration(est_fort_s),
        "neural_str": _fmt_duration(est_neural_s),
        "precision_label": str(d["precision_label"]) if "precision_label" in d.files else "fp32_ns64",
        "method_label": str(d["method_label"]) if "method_label" in d.files else "GL4-HybridRIJ-XC",
        "ref_label": str(d["ref_label"]) if "ref_label" in d.files else "Exact 1M JAX",
    }

    out_prefix = Path(args.out)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    mp4_path = out_prefix.with_suffix(".mp4")
    gif_path = out_prefix.with_suffix(".gif")
    n_frames = rho_diff_2d.shape[0]
    fps = int(args.fps)
    n_workers = max(1, min(int(args.workers), n_frames))

    print(f"\nRendering {n_frames} frames (1280x720 @ {fps} fps, {n_workers} workers) -> {mp4_path} ...", flush=True)
    t0 = time.perf_counter()

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", "1280x720", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    # Save 3 keyframe PNGs (peak excitation, peak dipole, free coherent ringing / resolved spectrum)
    idx_laser = int(np.argmax(np.linalg.norm(e_frames, axis=1)))
    if case in ("hcl", "crambin") and idx_laser == 0:
        idx_laser = min(2, n_frames - 1)
    idx_dip = int(np.argmax(np.linalg.norm(d_dip, axis=1)))
    idx_ring = (n_frames - 1) if is_long_mode else int(0.82 * (n_frames - 1))
    key_map: dict[int, list[str]] = {}
    for k_idx, k_name in [(idx_laser, "peak_laser"), (idx_dip, "peak_dipole"), (idx_ring, "coherent_ringing")]:
        key_map.setdefault(k_idx, []).append(k_name)
    gif_stride = max(1, n_frames // 90)
    gif_imgs: list[Image.Image] = []

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers, initializer=_init_render_worker, initargs=(state,)) as pool:
        for idx, raw_rgb in enumerate(pool.imap(_render_single_frame, range(n_frames), chunksize=4)):
            proc.stdin.write(raw_rgb)
            if idx in key_map:
                img = Image.frombytes("RGB", (1280, 720), raw_rgb)
                for k_name in key_map[idx]:
                    png_p = out_prefix.parent / f"{out_prefix.name}_{k_name}.png"
                    img.save(png_p)
            if (idx % gif_stride) == 0:
                img_s = Image.frombytes("RGB", (1280, 720), raw_rgb).resize((768, 432), Image.LANCZOS)
                gif_imgs.append(img_s)

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc}")

    # Save smooth looping GIF
    if gif_imgs:
        dur_ms = int(round(1000.0 * gif_stride / fps))
        gif_imgs[0].save(
            gif_path,
            save_all=True,
            append_images=gif_imgs[1:],
            duration=dur_ms,
            loop=0,
            optimize=True,
        )

    print(
        f"  Rendered in {time.perf_counter() - t0:.1f}s -> "
        f"MP4: {mp4_path} ({mp4_path.stat().st_size / 1e6:.2f} MB), "
        f"GIF: {gif_path} ({gif_path.stat().st_size / 1e6:.2f} MB)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulate & render real-time neural TD-DFT charge animations.")
    ap.add_argument("--mode", choices=["simulate", "render"], required=True)
    # Simulate options
    ap.add_argument("--case", choices=["heme", "gfp77", "hcl", "crambin", "chlorophyll"], default="heme")
    ap.add_argument("--pulse", choices=["soret_laser", "long_pump", "kick"], default="soret_laser")
    ap.add_argument("--n-exact-steps", type=int, default=0)
    ap.add_argument("--macro-k", type=int, default=0)
    ap.add_argument("--n-frames", type=int, default=240)
    ap.add_argument("--grid-res", type=int, default=144)
    ap.add_argument("--out-dir", default="py/neural_tddft_artifacts")
    ap.add_argument("--out-name", default="")
    ap.add_argument("--ref-dipole", default="")
    ap.add_argument("--ref-spectrum", default="")
    ap.add_argument("--ref-label", default="Exact 1M JAX")
    ap.add_argument("--xc-mode", choices=["auto", "exact_mo", "aux_kernel", "none"], default="auto")
    ap.add_argument("--use-crpa", action="store_true")
    ap.add_argument("--no-crpa-dress-dipole", action="store_true")
    ap.add_argument("--q-dtype", choices=["auto", "fp64", "fp32", "fp16"], default="auto")
    ap.add_argument("--active-window", default="", help="Optional 'lo,hi' active MO window")
    # Ehrenfest moving-nuclei & thermal ensemble options
    ap.add_argument("--ehrenfest", action="store_true")
    ap.add_argument("--vib-cache", default="")
    ap.add_argument("--n-vib-modes", type=int, default=8)
    ap.add_argument("--temp-k", type=float, default=300.0)
    ap.add_argument("--n-ens-traj", type=int, default=16)
    ap.add_argument("--vib-vis-amp", type=float, default=0.0)
    # Render options
    ap.add_argument("--data", default="py/neural_tddft_artifacts/anim_heme_data.npz")
    ap.add_argument("--out", default="py/neural_tddft_artifacts/anim_heme_tddft")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    if args.mode == "simulate":
        run_simulation(args)
    else:
        run_render(args)


if __name__ == "__main__":
    main()
