import numpy as np
import pytest

from src.controllers import PIDController
from src.metrics import step_metrics
from src.plant import PlantConfig
from src.sim import run_closed_loop

U_MAX = PlantConfig().u_max
GAINS = dict(kp=2.5, ki=6.0, kd=0.2, d_filter_tau=0.005)


def step_to(deg):
    sp = np.deg2rad(deg)
    return sp, (lambda t: sp if t >= 0.5 else 0.0)


# ---- unit tests ------------------------------------------------------------

def test_output_is_clipped_to_limit():
    c = PIDController(kp=10.0, output_limit=0.5)
    assert c.update(1.0, 0.0, 0.01) == pytest.approx(0.5)
    assert c.update(-1.0, 0.0, 0.01) == pytest.approx(-0.5)


def test_without_limit_output_is_not_clipped():
    c = PIDController(kp=10.0)
    assert c.update(1.0, 0.0, 0.01) == pytest.approx(10.0)


def test_without_anti_windup_integral_keeps_growing_while_saturated():
    c = PIDController(kp=10.0, ki=1.0, output_limit=0.5, anti_windup=False)
    for _ in range(100):
        c.update(1.0, 0.0, 0.01)
    assert c.integral == pytest.approx(1.0)      # 100 * 1.0 * 0.01


def test_anti_windup_freezes_integral_while_saturated():
    c = PIDController(kp=10.0, ki=1.0, output_limit=0.5, anti_windup=True)
    for _ in range(100):
        c.update(1.0, 0.0, 0.01)
    assert c.integral == 0.0


def test_anti_windup_still_integrates_when_not_saturated():
    c = PIDController(kp=0.1, ki=1.0, output_limit=0.5, anti_windup=True)
    for _ in range(10):
        c.update(1.0, 0.0, 0.01)
    assert c.integral == pytest.approx(0.1)


def test_anti_windup_lets_integral_unwind():
    # Saturated high, but the error is now negative: integrating would pull
    # the output back out of saturation, so it must be allowed.
    c = PIDController(kp=0.1, ki=1.0, output_limit=0.5, anti_windup=True)
    c.integral = 10.0
    c.update(setpoint=0.0, measurement=0.2, dt=0.01)
    assert c.integral == pytest.approx(10.0 - 0.2 * 0.01)


# ---- closed loop -----------------------------------------------------------

def test_small_step_never_saturates_so_anti_windup_changes_nothing():
    sp, fn = step_to(10)
    a = run_closed_loop(PIDController(**GAINS, output_limit=U_MAX), fn)
    b = run_closed_loop(PIDController(**GAINS, output_limit=U_MAX, anti_windup=True), fn)
    assert np.array_equal(a.theta, b.theta)


def test_anti_windup_cuts_overshoot_on_large_step():
    sp, fn = step_to(45)
    wound = run_closed_loop(PIDController(**GAINS, output_limit=U_MAX), fn, duration_s=4.0)
    clamp = run_closed_loop(PIDController(**GAINS, output_limit=U_MAX, anti_windup=True),
                            fn, duration_s=4.0)
    mw = step_metrics(wound.t[500:], wound.theta[500:], sp)
    mc = step_metrics(clamp.t[500:], clamp.theta[500:], sp)
    assert mc["overshoot_pct"] < mw["overshoot_pct"] / 2
    assert mc["settling_time"] < mw["settling_time"]
    assert abs(mc["ss_error"]) < np.deg2rad(0.01)     # the integral still works
