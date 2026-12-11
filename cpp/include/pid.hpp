// PID controller with derivative on measurement, a low-pass filter on the
// derivative, an output limit and clamping anti-windup.
// C++ port of PIDController in src/controllers.py (derivative_on="measurement").
// Like on a flight controller, it runs one sample at a time: call update()
// once per control cycle. No heap allocation, no exceptions, no dependencies,
// so the same code can later run on a microcontroller (Project 3).
#pragma once

#include <limits>

class Pid {
public:
    // output_limit = infinity means "no limit" (same as None in Python).
    Pid(double kp, double ki, double kd, double d_filter_tau = 0.0,
        double output_limit = std::numeric_limits<double>::infinity(),
        bool anti_windup = false);

    // Forget the integral and the previous measurement.
    void reset();

    // One control cycle. Returns the (limited) torque command.
    double update(double setpoint, double measurement, double dt);

    double integral() const { return integral_; }

private:
    // Settings.
    double kp_, ki_, kd_;
    double d_filter_tau_;
    double output_limit_;
    bool anti_windup_;

    // Memory between calls.
    double integral_ = 0.0;
    double prev_measurement_ = 0.0;
    bool has_prev_ = false;      // false until the first update() call
    double d_filtered_ = 0.0;
};
