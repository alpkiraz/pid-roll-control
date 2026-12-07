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


class PIDController:
    """PID controller with two practical fixes used in real flight controllers.

        u = kp * e  +  ki * integral(e dt)  +  kd * D

    D (the derivative part) is computed in one of two ways:
      derivative_on="measurement" (default):  D = -d(measurement)/dt
          Same as d(error)/dt while the setpoint is constant, but ignores
          setpoint jumps, so the motor gets no sudden kick.
      derivative_on="error":  D = d(error)/dt   (textbook form, for comparison)

    D is then smoothed by a first-order low-pass filter with time constant
    d_filter_tau (seconds), because differentiating amplifies sensor noise.
    d_filter_tau = 0 means no filtering.
    """

    def __init__(self, kp: float, ki: float = 0.0, kd: float = 0.0,
                 d_filter_tau: float = 0.0, derivative_on: str = "measurement"):
        if derivative_on not in ("measurement", "error"):
            raise ValueError("derivative_on must be 'measurement' or 'error'")
        self.kp, self.ki, self.kd = kp, ki, kd
        self.d_filter_tau = d_filter_tau
        self.derivative_on = derivative_on
        self.reset()

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error = None        # None = no previous sample yet
        self.prev_measurement = None
        self.d_filtered = 0.0

    def update(self, setpoint: float, measurement: float, dt: float) -> float:
        error = setpoint - measurement

        # BOŞLUK 1: add this step's contribution to the integral (rectangle rule).
        self.integral += error * dt

        if self.prev_measurement is None:
            raw_d = 0.0                # first call: nothing to differentiate yet
        elif self.derivative_on == "measurement":
            # BOŞLUK 2: minus the rate of change of the measurement.
            raw_d = -(measurement - self.prev_measurement) / dt
        else:
            # BOŞLUK 3: rate of change of the error.
            raw_d = (error - self.prev_error) / dt

        # BOŞLUK 4: low-pass filter. alpha = dt / (tau + dt); move d_filtered
        # a fraction alpha of the way towards raw_d.
        alpha = dt / (self.d_filter_tau + dt)
        self.d_filtered += alpha * (raw_d - self.d_filtered)

        # BOŞLUK 5: remember this sample for the next call.
        self.prev_error = error
        self.prev_measurement = measurement

        # BOŞLUK 6: the PID output.
        return self.kp * error + self.ki * self.integral + self.kd * self.d_filtered
