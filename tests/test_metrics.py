import numpy as np
import pytest

from src.metrics import step_metrics

T = np.arange(0, 10, 0.001)


def test_first_order_response():
    # y = 1 - exp(-t/tau): no overshoot, rise = tau*ln(9), 2% settling = tau*ln(50)
    tau = 0.5
    y = 1 - np.exp(-T / tau)
    m = step_metrics(T, y, setpoint=1.0)
    assert m["overshoot_pct"] == pytest.approx(0.0, abs=1e-3)
    assert m["rise_time"] == pytest.approx(tau * np.log(9), abs=2e-3)
    assert m["settling_time"] == pytest.approx(tau * np.log(50), abs=2e-3)
    assert m["ss_error"] == pytest.approx(0.0, abs=1e-6)


def test_second_order_overshoot_matches_theory():
    zeta, wn = 0.5, 5.0
    wd = wn * np.sqrt(1 - zeta**2)
    phi = np.arccos(zeta)
    y = 1 - np.exp(-zeta * wn * T) * np.sin(wd * T + phi) / np.sqrt(1 - zeta**2)
    expected = 100 * np.exp(-np.pi * zeta / np.sqrt(1 - zeta**2))  # 16.3 %
    m = step_metrics(T, y, setpoint=1.0)
    assert m["overshoot_pct"] == pytest.approx(expected, abs=0.05)


def test_offset_start_scale_and_steady_state_error():
    # Starts at 1, settles at 2.9 while the setpoint is 3.
    y = 1 + 1.9 * (1 - np.exp(-T / 0.5))
    m = step_metrics(T, y, setpoint=3.0)
    assert m["overshoot_pct"] == pytest.approx(0.0, abs=1e-3)
    assert m["rise_time"] == pytest.approx(0.5 * np.log(9), abs=2e-3)
    assert m["ss_error"] == pytest.approx(0.1, abs=1e-6)


def test_negative_step():
    y = -(1 - np.exp(-T / 0.5))
    m = step_metrics(T, y, setpoint=-1.0)
    assert m["overshoot_pct"] == pytest.approx(0.0, abs=1e-3)
    assert m["rise_time"] == pytest.approx(0.5 * np.log(9), abs=2e-3)


def test_still_oscillating_has_no_settling_time():
    y = 1 - np.exp(-0.05 * T) * np.cos(2 * np.pi * T)  # barely damped
    m = step_metrics(T, y, setpoint=1.0)
    assert np.isnan(m["settling_time"])
