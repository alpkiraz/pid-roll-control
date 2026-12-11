"""The C++ PID must give the same numbers as the Python one.

Both controllers get the same input sequence (setpoint, noisy measurement)
and their torque commands are compared sample by sample.

Build the C++ code first (see README), otherwise this test is skipped.
On CI (where the CI environment variable is set) a missing build is a
failure instead, so the check can never be skipped silently.
"""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.controllers import PIDController
from src.tuning import Scenario, make_pid, run_scenario

BUILD = Path(__file__).resolve().parent.parent / "cpp" / "build"
CLI = next((p for p in (BUILD / "pid_cli.exe", BUILD / "pid_cli") if p.exists()), None)
DT = 0.001


def input_sequence():
    """A 45 deg step and a gust: long enough saturation to exercise anti-windup."""
    r = run_scenario(make_pid(6, 4, 0.3), Scenario(step_deg=45))
    noise = np.random.default_rng(7).normal(0.0, np.deg2rad(0.1), r.theta.shape)
    return r.setpoint, r.theta + noise


def run_cpp(setpoint, measurement, kp, ki, kd, tau, limit, anti_windup):
    lines = "\n".join(f"{s:.17g},{m:.17g}" for s, m in zip(setpoint, measurement))
    args = [str(CLI), repr(DT), repr(kp), repr(ki), repr(kd), repr(tau),
            "inf" if limit is None else repr(limit), "1" if anti_windup else "0"]
    out = subprocess.run(args, input=lines, capture_output=True, text=True, check=True).stdout
    return np.loadtxt(out.splitlines())


@pytest.mark.skipif(CLI is None and not os.environ.get("CI"),
                    reason="C++ not built: cmake --build cpp/build")
@pytest.mark.parametrize("kp, ki, kd, tau, limit, anti_windup", [
    (6.0, 4.0, 0.3, 0.005, 0.5, True),     # tuned gains from Step 4, as used in flight
    (2.5, 6.0, 0.2, 0.005, 0.5, False),    # hand gains, limit but no anti-windup
    (2.5, 6.0, 0.2, 0.0, None, False),     # no filter, no limit
])
def test_cpp_matches_python(kp, ki, kd, tau, limit, anti_windup):
    assert CLI is not None, "C++ CLI not built: run cmake --build cpp/build"
    setpoint, measurement = input_sequence()

    py = PIDController(kp, ki, kd, d_filter_tau=tau, output_limit=limit, anti_windup=anti_windup)
    u_py = np.array([py.update(s, m, DT) for s, m in zip(setpoint, measurement)])
    u_cpp = run_cpp(setpoint, measurement, kp, ki, kd, tau, limit, anti_windup)

    assert u_cpp.shape == u_py.shape
    if limit is not None:
        assert np.any(np.abs(u_py) >= limit), "sequence should hit the limit"
    assert np.max(np.abs(u_cpp - u_py)) < 1e-9
