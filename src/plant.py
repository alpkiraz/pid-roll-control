"""Single-axis rotational plant: one roll axis of a small multirotor on a test rig.

The model the controllers in this project try to steer:

    J * theta''  = tau - b * theta' + tau_dist
    tau'         = (sat(u) - tau) / tau_motor

- theta    : angle, rad (state)
- omega    : angular rate theta', rad/s (state)
- tau      : torque the motors actually produce, N*m (state)
- u        : torque the controller asks for, N*m (input)
- sat(u)   : u clipped to +-u_max, because motors have a maximum thrust
- tau_motor: motors/ESCs need time to spin up, modelled as a first-order lag
- tau_dist : disturbance torque, e.g. a constant offset from an off-centre load

Integrated with semi-implicit (symplectic) Euler, which is stable for the
small time steps used here (1 kHz, a typical rate-loop frequency).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PlantConfig:
    inertia: float = 0.01        # J, kg*m^2
    damping: float = 0.1         # b, N*m*s/rad (air drag + friction, linearised)
    motor_tau: float = 0.02      # s, motor/ESC time constant
    u_max: float = 0.5           # N*m, actuator limit
    dist_torque: float = 0.02    # N*m, constant disturbance (off-centre load)


class Plant:
    def __init__(self, cfg: PlantConfig | None = None, theta0: float = 0.0):
        self.cfg = cfg or PlantConfig()
        self.reset(theta0)

    def reset(self, theta0: float = 0.0) -> None:
        self.theta = float(theta0)
        self.omega = 0.0
        self.tau = 0.0

    def step(self, u_cmd: float, dt: float, extra_dist: float = 0.0) -> float:
        """Advance the plant by dt with commanded torque u_cmd. Returns theta."""
        c = self.cfg
        u = float(np.clip(u_cmd, -c.u_max, c.u_max))
        # Exact discretisation of the first-order motor lag.
        alpha = 1.0 - np.exp(-dt / c.motor_tau)
        self.tau += alpha * (u - self.tau)
        acc = (self.tau - c.damping * self.omega + c.dist_torque + extra_dist) / c.inertia
        self.omega += acc * dt
        self.theta += self.omega * dt
        return self.theta
