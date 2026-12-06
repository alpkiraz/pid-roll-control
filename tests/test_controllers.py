import numpy as np
import pytest

from src.controllers import PController
from src.metrics import step_metrics
from src.plant import PlantConfig
from src.sim import run_closed_loop


def test_p_output_is_kp_times_error():
    c = PController(kp=2.0)
    assert c.update(setpoint=1.0, measurement=0.25, dt=0.001) == pytest.approx(1.5)
    assert c.update(setpoint=0.0, measurement=0.5, dt=0.001) == pytest.approx(-1.0)


def test_p_steady_state_error_is_disturbance_over_kp():
    # At rest: kp * e + d = 0  ->  e = -d / kp. P alone can never remove it.
    kp, sp = 2.0, np.deg2rad(10)
    d = PlantConfig().dist_torque
    r = run_closed_loop(PController(kp), sp, duration_s=3.0)
    m = step_metrics(r.t, r.theta, sp)
    assert m["ss_error"] == pytest.approx(-d / kp, rel=1e-2)


def test_higher_kp_more_overshoot_less_error():
    sp = np.deg2rad(10)
    lo = step_metrics(*_run(0.5, sp), sp)
    hi = step_metrics(*_run(2.0, sp), sp)
    assert hi["overshoot_pct"] > lo["overshoot_pct"]
    assert abs(hi["ss_error"]) < abs(lo["ss_error"])


def _run(kp, sp):
    r = run_closed_loop(PController(kp), sp, duration_s=3.0)
    return r.t, r.theta
