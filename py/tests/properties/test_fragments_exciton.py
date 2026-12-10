"""Tests for fragment-localized Plasser-Lischka exciton/CT analysis and diabatization."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def test_fragment_localization_plasser_lischka_and_diabatization(h2o_system):
    import json

    from lio_jax.dynamics.nonadiabatic import solve_active_tda_states
    from lio_jax.ml.model import prepare_fast_tddft_propagator
    from lio_jax.properties.fragments import (
        analyze_rt_fragment_populations,
        analyze_tda_fragments,
        build_fragment_spec,
        diabatize_fragment_states,
        pipek_mezey_localize_active,
    )

    sp, cfg, par, _ = prepare_fast_tddft_propagator(h2o_system, dt_macro=0.10)
    # Partition H2O into O (atom 0) vs H2 (atoms 1, 2)
    frag = build_fragment_spec(h2o_system, sp, {"O": [0], "H2": [1, 2]})
    # Exact Lowdin partition of unity: sum_F Q^{(F)} == I_R
    q_sum = np.sum(frag.q_proj[:, 0], axis=0)
    assert float(np.max(np.abs(q_sum - np.eye(sp.r_dim)))) < 1e-12

    # Pipek-Mezey localization strictly increases or preserves locality & stays orthogonal
    pm = pipek_mezey_localize_active(frag)
    u = pm["u_loc"][0]
    assert float(np.max(np.abs(u.T @ u - np.eye(sp.r_dim)))) < 1e-12
    assert 0.5 < pm["mean_purity"] <= 1.0 + 1e-12

    # Plasser-Lischka 1-TDM charge-transfer numbers sum strictly to 1.0 per state
    cas = solve_active_tda_states(sp, cfg, par, n_states=6, full_casida=True)
    fa = analyze_tda_fragments(cas, frag)
    assert np.allclose(np.sum(fa["omega"], axis=(1, 2)), 1.0, atol=1e-12)
    assert np.all(fa["omega"] >= -1e-14)
    assert np.allclose(fa["le_tot"] + fa["ct_tot"], 1.0, atol=1e-12)

    # Fragment diabatization preserves exact Hamiltonian trace & orthogonality
    diab = diabatize_fragment_states(cas, frag, [0, 1, 2])
    w = diab["w_rot"]
    assert float(np.max(np.abs(w.T @ w - np.eye(3)))) < 1e-12
    assert abs(float(np.trace(diab["h_diab_ha"])) - float(np.sum(cas.energies_ha[:3]))) < 1e-12

    # Real-time fragment electron transfer sums strictly to 0.0 on any trace-conserving density
    rng = np.random.default_rng(5)
    a_r = rng.normal(scale=0.05, size=(sp.r_dim, sp.r_dim))
    u_r = np.linalg.qr(np.eye(sp.r_dim) + 0.1 * (a_r - a_r.T))[0]
    rho_rot = (u_r @ np.asarray(sp.rho0[0]) @ u_r.T)[None, :, :]
    dn = analyze_rt_fragment_populations(frag, sp, rho_rot)
    assert abs(float(np.sum(dn))) < 1e-12

    # Verify PSII P680 dimer test case metadata if present locally
    psii_meta = Path(__file__).resolve().parents[3] / "test/LIO_test/26_PSII_Dimer_TDDFT/fragments.json"
    if psii_meta.is_file():
        m = json.loads(psii_meta.read_text())
        assert m["n_atom"] == 164 and m["n_elec"] == 664
        assert len(m["fragments"]["P_D1"]) == 82 and len(m["fragments"]["P_D2"]) == 82

