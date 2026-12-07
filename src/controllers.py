"""Controllers. Each one has update(setpoint, measurement, dt) -> torque and reset()."""

from __future__ import annotations


class PController:
    """Proportional controller: u = kp * error."""

    def __init__(self, kp: float):
        self.kp = kp

    def reset(self) -> None:
        pass  # P has no memory, nothing to reset

    def update(self, setpoint: float, measurement: float, dt: float) -> float:
        # BOŞLUK 7: error and output.
        error = setpoint - measurement
        return self.kp * error
