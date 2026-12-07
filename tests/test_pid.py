import numpy as np
import pytest

from src.controllers import PController, PIDController
from src.metrics import step_metrics
from src.sim import run_closed_loop

SP = np.deg2rad(10)
GAINS = dict(kp=2.5, ki=6.0, kd=0.2, d_filter_tau=0.005)


def step_at_half_second(t):
    return SP if t >= 0.5 else 0.0


# ---- unit tests: one update() at a time ---------------------------------

def test_pid_with_only_kp_matches_p_controller():
    pid, p = PIDController(kp=1.7), PController(kp=1.7)
    for sp, y in [(1.0, 0.2), (0.5, 0.6), (-0.3, 0.1)]:
        assert pid.update(sp, y, 0.01) == pytest.approx(p.update(sp, y, 0.01))


def test_integral_accumulates_error_times_dt():
    c = PIDController(kp=0.0, ki=2.0)
    for _ in range(5):
        u = c.update(setpoint=1.0, measurement=0.0, dt=0.1)
    # integral = 5 * (1.0 * 0.1) = 0.5  ->  u = ki * 0.5 = 1.0
    assert u == pytest.approx(1.0)


def test_first_call_has_no_derivative():
    c = PIDController(kp=0.0, kd=1.0)
    assert c.update(setpoint=0.0, measurement=5.0, dt=0.01) == 0.0


def test_derivative_on_measurement():
    c = PIDController(kp=0.0, kd=0.5)
    c.update(setpoint=0.0, measurement=0.0, dt=0.1)
    # measurement rose by 0.1 in 0.1 s -> rate +1 -> D term = -kd * 1
    assert c.update(setpoint=0.0, measurement=0.1, dt=0.1) == pytest.approx(-0.5)


def test_derivative_on_measurement_ignores_setpoint_jump():
    c = PIDController(kp=0.0, kd=1.0)
    c.update(setpoint=0.0, measurement=0.0, dt=0.01)
    assert c.update(setpoint=1.0, measurement=0.0, dt=0.01) == 0.0


def test_derivative_on_error_sees_setpoint_jump():
    c = PIDController(kp=0.0, kd=1.0, derivative_on="error")
    c.update(setpoint=0.0, measurement=0.0, dt=0.01)
    assert c.update(setpoint=1.0, measurement=0.0, dt=0.01) == pytest.approx(100.0)


def test_derivative_filter_first_order_lowpass():
    # alpha = dt / (tau + dt) = 0.1 / (0.3 + 0.1) = 0.25
    c = PIDController(kp=0.0, kd=1.0, d_filter_tau=0.3)
    c.update(0.0, 0.0, 0.1)
    u1 = c.update(0.0, -0.1, 0.1)       # raw derivative = +1
    u2 = c.update(0.0, -0.2, 0.1)       # raw derivative = +1 again
    assert u1 == pytest.approx(0.25)
    assert u2 == pytest.approx(0.25 + 0.25 * (1 - 0.25))


def test_reset_clears_memory():
    c = PIDController(kp=0.0, ki=1.0, kd=1.0)
    for _ in range(10):
        c.update(1.0, 0.0, 0.1)
    c.reset()
    assert c.update(0.0, 0.0, 0.1) == 0.0


def test_bad_derivative_mode_rejected():
    with pytest.raises(ValueError):
        PIDController(kp=1.0, derivative_on="banana")


# ---- closed-loop tests: PID steering the plant ---------------------------

def test_integral_removes_steady_state_error():
    r = run_closed_loop(PIDController(**GAINS), step_at_half_second, duration_s=3.5)
    m = step_metrics(r.t[500:], r.theta[500:], SP)
    assert abs(m["ss_error"]) < np.deg2rad(0.01)


def test_pid_beats_p_on_accuracy_and_settling():
    rp = run_closed_loop(PController(2.0), step_at_half_second, duration_s=3.5)
    rpid = run_closed_loop(PIDController(**GAINS), step_at_half_second, duration_s=3.5)
    mp = step_metrics(rp.t[500:], rp.theta[500:], SP)
    mpid = step_metrics(rpid.t[500:], rpid.theta[500:], SP)
    assert abs(mpid["ss_error"]) < abs(mp["ss_error"]) / 100
    assert mpid["settling_time"] < mp["settling_time"]


def test_derivative_on_error_kicks_the_motor():
    meas = run_closed_loop(PIDController(**GAINS), step_at_half_second, duration_s=1.0)
    err = run_closed_loop(PIDController(**GAINS, derivative_on="error"),
                          step_at_half_second, duration_s=1.0)
    assert np.abs(err.u_cmd).max() > 4 * np.abs(meas.u_cmd).max()


def test_derivative_filter_reduces_noise_in_motor_command():
    noise = np.deg2rad(0.2)
    raw = run_closed_loop(PIDController(2.5, 6.0, 0.2, d_filter_tau=0.0),
                          step_at_half_second, duration_s=3.5, noise_std=noise)
    filt = run_closed_loop(PIDController(**GAINS),
                           step_at_half_second, duration_s=3.5, noise_std=noise)
    assert filt.u_cmd[-1000:].std() < raw.u_cmd[-1000:].std() / 4
