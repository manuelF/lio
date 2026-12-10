"""Tests for differentiable RT-TDDFT laser-pulse Quantum Optimal Control (QOC)."""

from __future__ import annotations

from lio_jax.workflows.optimal_control import optimize_laser_pulse


def test_quantum_optimal_control_improves_excitation(h2o_system):
    q = optimize_laser_pulse(
        h2o_system, objective="homo_lumo_excitation", n_steps=40, dt_au=0.02,
        n_basis=8, max_amp=0.06, fluence_weight=0.02, n_iters=12, lr=0.02, chunk_size=10,
    )
    assert q.final_metric > 10.0 * q.initial_metric
    assert q.final_loss < q.initial_loss

