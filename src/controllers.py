"""Controllers. Each one has update(setpoint, measurement, dt) -> torque and reset()."""

from __future__ import annotations

import numpy as np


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

    Actuator limit and anti-windup (Step 3):
      output_limit: if given, the output is clipped to +-output_limit, the
          same limit the motors have.
      anti_windup=True: "clamping" (conditional integration). While the output
          is saturated AND the error pushes it further into saturation, the
          integral is frozen, because integrating would only store up torque
          the motors cannot deliver.
    """

    def __init__(self, kp: float, ki: float = 0.0, kd: float = 0.0,
                 d_filter_tau: float = 0.0, derivative_on: str = "measurement",
                 output_limit: float | None = None, anti_windup: bool = False):
        if derivative_on not in ("measurement", "error"):
            raise ValueError("derivative_on must be 'measurement' or 'error'")
        self.kp, self.ki, self.kd = kp, ki, kd
        self.d_filter_tau = d_filter_tau
        self.derivative_on = derivative_on
        self.output_limit = output_limit
        self.anti_windup = anti_windup
        self.reset()

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error = None        # None = no previous sample yet
        self.prev_measurement = None
        self.d_filtered = 0.0

    def update(self, setpoint: float, measurement: float, dt: float) -> float:
        error = setpoint - measurement

        # Integral candidate: it is only stored at the end, if anti-windup allows.
        new_integral = self.integral + error * dt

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

        # ---- Step 3: actuator limit and anti-windup --------------------------
        # BOŞLUK A: the PID output computed with new_integral (not yet limited).
        u_unsat =  self.kp * error + self.ki * new_integral + self.kd * self.d_filtered

        if self.output_limit is None:
            self.integral = new_integral
            return u_unsat

        # BOŞLUK B: clip u_unsat to the range [-output_limit, +output_limit].
        u = min(max(u_unsat, -self.output_limit), self.output_limit)

        # BOŞLUK C: True if clipping changed the output.
        saturated = u != u_unsat

        # BOŞLUK D: True if the error has the same sign as u_unsat, i.e.
        # integrating would push the output even further into saturation.
        pushing_further = error * u_unsat > 0

        # BOŞLUK E: store new_integral UNLESS anti-windup is on, the output is
        # saturated and the error is pushing further.
        if not (self.anti_windup and saturated and pushing_further):
            self.integral = new_integral
        return u
    
    
    


class CascadeController:
    """Two loops in series, the structure used by PX4 and ArduPilot.

        outer loop (angle, P):   rate_setpoint = angle_kp * (angle_setpoint - angle)
                                 limited to +-max_rate
        inner loop (rate, PID):  torque = rate_pid(rate_setpoint, measured rate)

    The inner loop reads the angular rate straight from the gyroscope, so it
    does not have to differentiate a noisy angle. max_rate caps how fast the
    vehicle is allowed to rotate, which keeps large manoeuvres smooth.
    """

    needs_rate = True   # tells the simulator to pass rate=... to update()

    def __init__(self, angle_kp: float, rate_kp: float, rate_ki: float = 0.0,
                 rate_kd: float = 0.0, max_rate: float = np.deg2rad(200.0),
                 d_filter_tau: float = 0.005, output_limit: float | None = None,
                 anti_windup: bool = True):
        self.angle_kp = angle_kp
        self.max_rate = max_rate
        # The inner loop is simply the PIDController you already wrote.
        self.rate_pid = PIDController(rate_kp, rate_ki, rate_kd, d_filter_tau=d_filter_tau,
                                      output_limit=output_limit, anti_windup=anti_windup)
        self.reset()

    def reset(self) -> None:
        self.rate_pid.reset()
        self.rate_setpoint = 0.0   # last rate setpoint, kept for tests and plots

    def update(self, setpoint: float, measurement: float, dt: float, rate: float) -> float:
        # BOŞLUK 1: outer loop. Angle error times angle_kp = desired rate (rad/s).
        rate_sp = self.angle_kp * (setpoint - measurement)

        # BOŞLUK 2: limit rate_sp to [-max_rate, +max_rate] (same trick as Step 3).
        rate_sp = min(max(rate_sp, -self.max_rate), self.max_rate)
    
        self.rate_setpoint = rate_sp

        # BOŞLUK 3: inner loop. Ask the rate PID to make the MEASURED rate follow
        # rate_sp. Its update() takes (setpoint, measurement, dt).
        return self.rate_pid.update(rate_sp, rate, dt)

    
