import numpy as np
import pytest

from src.controllers import CascadeController, PIDController
from src.metrics import disturbance_metrics, step_metrics
from src.sim import run_closed_loop
from src.tuning import (JITTER_LIMIT, Scenario, evaluate, evaluate_controller,
                        grid_search_cascade, make_cascade, make_pid, run_scenario)

TUNED_PID = dict(kp=6.0, ki=4.0, kd=0.3)          # result of Step 4
CASCADE = dict(angle_kp=24.0, rate_kp=2.0, rate_ki=2.0)


# ---- unit tests -------------------------------------------------------------

def test_needs_rate_flag():
    assert CascadeController(1.0, 1.0).needs_rate is True
    assert getattr(PIDController(1.0), "needs_rate", False) is False


def test_outer_loop_makes_rate_setpoint():
    c = CascadeController(angle_kp=4.0, rate_kp=1.0)
    c.update(setpoint=0.5, measurement=0.3, dt=0.001, rate=0.0)
    assert c.rate_setpoint == pytest.approx(4.0 * 0.2)


def test_rate_setpoint_is_limited():
    c = CascadeController(angle_kp=100.0, rate_kp=1.0, max_rate=2.0)
    c.update(setpoint=1.0, measurement=0.0, dt=0.001, rate=0.0)
    assert c.rate_setpoint == pytest.approx(2.0)
    c.update(setpoint=-1.0, measurement=0.0, dt=0.001, rate=0.0)
    assert c.rate_setpoint == pytest.approx(-2.0)


def test_inner_loop_acts_on_rate_error():
    # P-only inner loop: torque = rate_kp * (rate_setpoint - rate)
    c = CascadeController(angle_kp=4.0, rate_kp=0.5)
    u = c.update(setpoint=0.5, measurement=0.3, dt=0.001, rate=0.1)
    assert u == pytest.approx(0.5 * (0.8 - 0.1))


def test_reset_clears_inner_integral():
    c = CascadeController(angle_kp=1.0, rate_kp=0.0, rate_ki=1.0)
    for _ in range(100):
        c.update(1.0, 0.0, 0.01, rate=0.0)
    c.reset()
    assert c.update(0.0, 0.0, 0.01, rate=0.0) == 0.0


# ---- simulator ------------------------------------------------------------------

def test_gyro_noise_does_not_change_single_loop_results():
    sc = Scenario()
    a = run_scenario(make_pid(**TUNED_PID), sc)
    b = run_scenario(make_pid(**TUNED_PID), Scenario(gyro_noise_dps=5.0))
    assert np.array_equal(a.theta, b.theta)


def test_cascade_reaches_setpoint():
    sp = np.deg2rad(10)
    r = run_closed_loop(make_cascade(**CASCADE), lambda t: sp if t >= 0.5 else 0.0,
                        duration_s=2.5)
    m = step_metrics(r.t[500:], r.theta[500:], sp)
    assert abs(m["ss_error"]) < np.deg2rad(0.01)


def test_rate_limit_caps_rotation_speed():
    sp = np.deg2rad(60)
    c = make_cascade(**CASCADE)
    r = run_closed_loop(c, lambda t: sp if t >= 0.5 else 0.0, duration_s=2.0)
    assert np.abs(r.omega).max() < 1.1 * c.max_rate


# ---- cascade vs single loop -----------------------------------------------------

def test_cascade_beats_tuned_single_loop():
    sc = Scenario()
    single = evaluate(**TUNED_PID, sc=sc)
    casc = evaluate_controller(make_cascade(**CASCADE), sc)
    assert casc["itae"] < single["itae"] / 3
    assert casc["jitter"] < JITTER_LIMIT
    assert casc["overshoot_pct"] < 10


def test_cascade_rejects_gust_better():
    sc = Scenario()
    sp = np.deg2rad(sc.step_deg)
    peaks = []
    for ctrl in (make_pid(**TUNED_PID), make_cascade(**CASCADE)):
        r = run_scenario(ctrl, sc)
        peaks.append(disturbance_metrics(r.t, r.theta, sp, sc.gust_time,
                                         band=np.deg2rad(0.5))["peak_deviation"])
    assert peaks[1] < peaks[0] / 2


def test_grid_search_cascade_small():
    best, score, results = grid_search_cascade([16.0, 24.0], [2.0], [2.0], Scenario())
    assert len(results) == 2
    assert score == min(r[3] for r in results)
