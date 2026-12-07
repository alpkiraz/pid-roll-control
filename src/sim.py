"""Closed-loop simulation: a controller steering the plant.

Any controller works as long as it has
    update(setpoint, measurement, dt) -> commanded torque
    reset()
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.plant import Plant, PlantConfig


@dataclass
class SimResult:
    t: np.ndarray          # s
    setpoint: np.ndarray   # rad
    theta: np.ndarray      # rad, true angle
    omega: np.ndarray      # rad/s
    u_cmd: np.ndarray      # N*m, what the controller asked for
    u_applied: np.ndarray  # N*m, after the actuator limit


def run_closed_loop(
    controller,
    setpoint: float | Callable[[float], float],
    duration_s: float = 3.0,
    dt: float = 0.001,
    plant_cfg: PlantConfig | None = None,
    dist_fn: Callable[[float], float] | None = None,
    theta0: float = 0.0,
    noise_std: float = 0.0,
    seed: int = 0,
) -> SimResult:
    """Run controller + plant for duration_s seconds at a fixed time step dt.

    setpoint: a constant angle (rad) or a function of time.
    dist_fn:  optional extra disturbance torque as a function of time.
    noise_std: white noise (rad) added to the angle the controller sees, like
               a real sensor. The recorded theta stays the TRUE angle.
    """
    plant = Plant(plant_cfg, theta0)
    rng = np.random.default_rng(seed)
    controller.reset()
    n = int(round(duration_s / dt))
    t = np.arange(n) * dt
    sp = np.empty(n)
    theta = np.empty(n)
    omega = np.empty(n)
    u_cmd = np.empty(n)
    u_app = np.empty(n)
    for k in range(n):
        sp[k] = setpoint(t[k]) if callable(setpoint) else setpoint
        theta[k] = plant.theta
        omega[k] = plant.omega
        measured = plant.theta + (rng.normal(0.0, noise_std) if noise_std > 0 else 0.0)
        u_cmd[k] = controller.update(sp[k], measured, dt)
        u_app[k] = np.clip(u_cmd[k], -plant.cfg.u_max, plant.cfg.u_max)
        plant.step(u_cmd[k], dt, dist_fn(t[k]) if dist_fn else 0.0)
    return SimResult(t, sp, theta, omega, u_cmd, u_app)
