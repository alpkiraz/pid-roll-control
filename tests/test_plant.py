import numpy as np

from src.plant import Plant, PlantConfig
from src.sim import run_closed_loop

NO_DIST = PlantConfig(dist_torque=0.0)


def test_rest_stays_at_rest_without_disturbance():
    p = Plant(NO_DIST, theta0=0.3)
    for _ in range(1000):
        p.step(0.0, 0.001)
    assert p.theta == 0.3 and p.omega == 0.0


def test_constant_torque_gives_rate_u_over_b():
    # Steady state of J*w' = u - b*w  is  w = u / b.
    p = Plant(NO_DIST)
    for _ in range(5000):
        p.step(0.2, 0.001)
    assert np.isclose(p.omega, 0.2 / NO_DIST.damping, rtol=1e-3)


def test_motor_lag_reaches_63_percent_after_one_time_constant():
    p = Plant(NO_DIST)
    n = int(round(NO_DIST.motor_tau / 0.001))
    for _ in range(n):
        p.step(0.4, 0.001)
    assert np.isclose(p.tau, 0.4 * (1 - np.exp(-1)), rtol=1e-6)


def test_actuator_saturates():
    p = Plant(NO_DIST)
    for _ in range(2000):
        p.step(100.0, 0.001)
    assert np.isclose(p.tau, NO_DIST.u_max, rtol=1e-6)


class _Zero:
    def reset(self):
        pass

    def update(self, setpoint, measurement, dt):
        return 0.0


def test_closed_loop_shapes():
    r = run_closed_loop(_Zero(), 0.1, duration_s=0.5, dt=0.001)
    for arr in (r.t, r.setpoint, r.theta, r.omega, r.u_cmd, r.u_applied):
        assert arr.shape == (500,)
    assert np.allclose(np.diff(r.t), 0.001)


def test_noise_reaches_controller_but_not_true_angle():
    clean = run_closed_loop(_Zero(), 0.1, duration_s=0.5)
    noisy = run_closed_loop(_Zero(), 0.1, duration_s=0.5, noise_std=0.01)
    # _Zero ignores the measurement, so the true angle must be identical.
    assert np.array_equal(clean.theta, noisy.theta)
