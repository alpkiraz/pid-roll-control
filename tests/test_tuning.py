import numpy as np
import pytest

from src.metrics import disturbance_metrics
from src.tuning import Scenario, evaluate, grid_search_pid, itae, jitter, pid_cost

HAND = dict(kp=2.5, ki=6.0, kd=0.2)


# ---- itae -------------------------------------------------------------------

def test_itae_constant_error():
    # |e| = 1 for 2 s:  integral of t dt from 0 to 2 = 2
    t = np.arange(0, 2, 0.001)
    assert itae(t, np.ones_like(t)) == pytest.approx(2.0, rel=1e-3)


def test_itae_measures_time_from_first_sample_and_ignores_sign():
    t = np.arange(5, 7, 0.001)                     # starts at t = 5, not 0
    assert itae(t, -np.ones_like(t)) == pytest.approx(2.0, rel=1e-3)


def test_itae_punishes_late_errors_more():
    t = np.arange(0, 2, 0.001)
    early = np.where(t < 0.5, 1.0, 0.0)
    late = np.where(t >= 1.5, 1.0, 0.0)
    assert itae(t, late) > 5 * itae(t, early)


def test_itae_zero_error_is_zero():
    t = np.arange(0, 1, 0.001)
    assert itae(t, np.zeros_like(t)) == 0.0


# ---- jitter -------------------------------------------------------------------

def test_jitter_of_smooth_ramp_is_zero():
    assert jitter(np.linspace(0, 1, 100)) == pytest.approx(0.0, abs=1e-12)


def test_jitter_of_alternating_signal():
    # changes are +1, -1, +1, ... -> std of the changes = 1
    u = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=float)
    assert jitter(u) == pytest.approx(1.0)


# ---- cost -------------------------------------------------------------------

def test_cost_is_itae_when_requirements_are_met():
    sc = Scenario()
    m = evaluate(6.0, 4.0, 0.3, sc)
    assert pid_cost(6.0, 4.0, 0.3, sc) == pytest.approx(m["itae"])


def test_too_jittery_gains_are_rejected():
    # Huge kd amplifies sensor noise into the motor command.
    assert pid_cost(16.0, 8.0, 0.6, Scenario()) == float("inf")


def test_too_much_overshoot_is_rejected():
    # Hand gains overshoot 13.8 % > 10 % on this scenario.
    assert evaluate(**HAND, sc=Scenario())["overshoot_pct"] > 10
    assert pid_cost(**HAND, sc=Scenario()) == float("inf")


def test_limits_can_be_relaxed():
    m = evaluate(**HAND, sc=Scenario())
    assert pid_cost(**HAND, sc=Scenario(), overshoot_limit=20.0) == pytest.approx(m["itae"])


# ---- grid search --------------------------------------------------------------

def test_grid_search_returns_the_minimum():
    sc = Scenario()
    best, score, results = grid_search_pid([4.0, 6.0], [4.0], [0.2, 0.3], sc)
    assert len(results) == 4
    assert score == min(r[3] for r in results)
    assert pid_cost(**best, sc=sc) == score


def test_grid_search_skips_rejected_gains():
    sc = Scenario()
    best, score, _ = grid_search_pid([6.0, 16.0], [4.0], [0.3, 0.6], sc)
    assert best == {"kp": 6.0, "ki": 4.0, "kd": 0.3}
    assert np.isfinite(score)


# ---- disturbance metrics ------------------------------------------------------

def test_disturbance_metrics_on_known_signal():
    t = np.arange(0, 3, 0.001)
    # Sits at 1, is knocked to 1.5 at t = 1, then decays back with tau = 0.1 s.
    y = np.where(t < 1, 1.0, 1.0 + 0.5 * np.exp(-(t - 1) / 0.1))
    m = disturbance_metrics(t, y, setpoint=1.0, t_start=1.0, band=0.01)
    assert m["peak_deviation"] == pytest.approx(0.5)
    assert m["recovery_time"] == pytest.approx(0.1 * np.log(50), abs=2e-3)
