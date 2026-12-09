"""PID tuning: a test scenario, a cost function and a grid search.

The scenario is what a real test flight would check: a step command, then a
wind gust, with a noisy sensor. The cost is ITAE (integral of time-weighted
absolute error), minimised under two requirements:
  - overshoot at most OVERSHOOT_LIMIT %
  - motor jitter at most JITTER_LIMIT: the std of the sample-to-sample change
    of the torque command. Without this the search always picks huge gains,
    which turn sensor noise into a shaking, overheating motor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.controllers import CascadeController, PIDController
from src.metrics import step_metrics
from src.plant import PlantConfig
from src.sim import SimResult, run_closed_loop

U_MAX = PlantConfig().u_max
JITTER_LIMIT = 0.15     # N*m, max std of the sample-to-sample torque command change
OVERSHOOT_LIMIT = 10.0  # %


@dataclass
class Scenario:
    step_deg: float = 20.0       # setpoint step size
    step_time: float = 0.5       # s
    gust_time: float = 2.5       # s, start of the wind gust
    gust_torque: float = 0.15    # N*m
    gust_duration: float = 0.2   # s
    noise_deg: float = 0.1       # angle sensor noise std
    gyro_noise_dps: float = 0.5  # gyroscope noise std, deg/s (cascade only)
    seed: int = 0
    duration_s: float = 4.0


def run_scenario(ctrl, sc: Scenario) -> SimResult:
    sp = np.deg2rad(sc.step_deg)

    def setpoint(t):
        return sp if t >= sc.step_time else 0.0

    def gust(t):
        return sc.gust_torque if sc.gust_time <= t < sc.gust_time + sc.gust_duration else 0.0

    return run_closed_loop(ctrl, setpoint, duration_s=sc.duration_s, dist_fn=gust,
                           noise_std=np.deg2rad(sc.noise_deg), seed=sc.seed,
                           rate_noise_std=np.deg2rad(sc.gyro_noise_dps))


def make_pid(kp: float, ki: float, kd: float) -> PIDController:
    """The PID used everywhere from now on: filtered D, motor limit, anti-windup."""
    return PIDController(kp, ki, kd, d_filter_tau=0.005,
                         output_limit=U_MAX, anti_windup=True)


def itae(t, error) -> float:
    """Integral of Time-weighted Absolute Error:  sum of (t - t0) * |e| * dt.

    Time is measured from the FIRST sample (t0 = t[0]), so an error right
    after the step costs little and an error that lingers costs a lot.
    """
    t = np.asarray(t, dtype=float)
    e = np.asarray(error, dtype=float)
    dt = t[1] - t[0]
    # BOŞLUK 1
    return float(np.sum((t-t[0]) * np.abs(e)) * dt)


def jitter(u_cmd) -> float:
    """How much the motor command shakes: std of its sample-to-sample change.

    A smooth command changes a little each step in the same direction (low
    jitter). Sensor noise amplified by D makes it jump up and down (high jitter).
    """
    u = np.asarray(u_cmd, dtype=float)
    # BOŞLUK 2   (hint: np.diff gives the sample-to-sample changes)
    return float(np.std(np.diff(u)))


def evaluate(kp: float, ki: float, kd: float, sc: Scenario) -> dict:
    """Run the scenario once with a PID and measure everything the cost needs."""
    return evaluate_controller(make_pid(kp, ki, kd), sc)


def evaluate_controller(ctrl, sc: Scenario) -> dict:
    """Same measurements for any controller (PID, cascade, ...)."""
    r = run_scenario(ctrl, sc)
    dt = r.t[1] - r.t[0]
    k0 = int(round(sc.step_time / dt))     # first sample after the step
    kg = int(round(sc.gust_time / dt))     # first sample of the gust
    step = step_metrics(r.t[k0:kg], r.theta[k0:kg], np.deg2rad(sc.step_deg))
    return dict(itae=itae(r.t[k0:], r.setpoint[k0:] - r.theta[k0:]),
                jitter=jitter(r.u_cmd),
                overshoot_pct=step["overshoot_pct"])


def pid_cost(kp, ki, kd, sc: Scenario, jitter_limit: float = JITTER_LIMIT,
             overshoot_limit: float = OVERSHOOT_LIMIT) -> float:
    """ITAE if both requirements are met, otherwise infinity (= rejected)."""
    m = evaluate(kp, ki, kd, sc)
    # BOŞLUK 3: reject if the jitter OR the overshoot is above its limit.
    if   m["jitter"] > jitter_limit or m["overshoot_pct"] > overshoot_limit:
        return float("inf")
    # BOŞLUK 4
    return m["itae"]


def grid_search_pid(kps, kis, kds, sc: Scenario):
    """Try every (kp, ki, kd) combination on the scenario sc.

    Returns:
        best_gains: dict with keys "kp", "ki", "kd"
        best_score: the lowest cost found
        results:    list of (kp, ki, kd, cost), one per combination
    Same pattern as grid_search_kalman in Project 1.
    """
    results = []
    best_gains = None
    best_score = float("inf")
    # BOŞLUK 5: three nested loops; compute the cost, append to results,
    # and keep the best one.
    for kp in kps:
        for ki in kis:
            for kd in kds:
                score = pid_cost(kp,ki,kd,sc)
                results.append((kp,ki,kd,score))

                if score < best_score:
                    best_score = score
                    best_gains = {"kp": kp, "ki": ki, "kd": kd}

    return best_gains, best_score, results


# ---- Step 5: cascade controller ----------------------------------------------

def make_cascade(angle_kp: float, rate_kp: float, rate_ki: float) -> CascadeController:
    """Cascade with the same motor limit and anti-windup as make_pid."""
    return CascadeController(angle_kp, rate_kp, rate_ki, output_limit=U_MAX)


def cascade_cost(angle_kp, rate_kp, rate_ki, sc: Scenario,
                 jitter_limit: float = JITTER_LIMIT,
                 overshoot_limit: float = OVERSHOOT_LIMIT) -> float:
    """Same cost and the same requirements as pid_cost, for the cascade."""
    m = evaluate_controller(make_cascade(angle_kp, rate_kp, rate_ki), sc)
    if m["jitter"] > jitter_limit or m["overshoot_pct"] > overshoot_limit:
        return float("inf")
    return m["itae"]


def grid_search_cascade(angle_kps, rate_kps, rate_kis, sc: Scenario):
    """Grid search for the cascade, same pattern as grid_search_pid."""
    results = []
    best_gains, best_score = None, float("inf")
    for a in angle_kps:
        for p in rate_kps:
            for i in rate_kis:
                score = cascade_cost(a, p, i, sc)
                results.append((a, p, i, score))
                if score < best_score:
                    best_score = score
                    best_gains = {"angle_kp": a, "rate_kp": p, "rate_ki": i}
    return best_gains, best_score, results
