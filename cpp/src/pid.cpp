#include "pid.hpp"

#include <algorithm>

Pid::Pid(double kp, double ki, double kd, double d_filter_tau,
         double output_limit, bool anti_windup)
    : kp_(kp), ki_(ki), kd_(kd), d_filter_tau_(d_filter_tau),
      output_limit_(output_limit), anti_windup_(anti_windup) {}

void Pid::reset() {
    integral_ = 0.0;
    prev_measurement_ = 0.0;
    has_prev_ = false;
    d_filtered_ = 0.0;
}

// Same steps, in the same order, as PIDController.update in src/controllers.py.
// Keeping the order identical is what makes the two versions agree exactly.
// Members end with _ (integral_, kp_, ...): that is how this class marks them,
// instead of self. in Python.
double Pid::update(double setpoint, double measurement, double dt) {
    const double error = setpoint - measurement;

    // BOŞLUK 1: integral candidate (Python: new_integral = self.integral + error * dt)
    const double new_integral = integral_ + error * dt;

    // BOŞLUK 2: derivative on measurement. has_prev_ replaces "is None" in Python.
    double raw_d = 0.0;
    if (has_prev_) {
        raw_d = -(measurement - prev_measurement_) / dt;
    }

    // BOŞLUK 3: low-pass filter on the derivative.
    const double alpha = dt / (d_filter_tau_ + dt);
    d_filtered_ += alpha * (raw_d - d_filtered_);

    // Remember this sample for the next call.
    prev_measurement_ = measurement;
    has_prev_ = true;

    // BOŞLUK 4: output before the limit.
    const double u_unsat = kp_ * error + ki_ * new_integral + kd_ * d_filtered_;

    // BOŞLUK 5: clip to [-output_limit_, +output_limit_] with std::min / std::max.
    const double u = std::min(std::max(u_unsat, -output_limit_),output_limit_);

    // BOŞLUK 6: anti-windup, same three conditions as in Python.
    // In C++: && is "and", || is "or", ! is "not".
    const bool saturated = u != u_unsat;
    const bool pushing_further = error * u_unsat > 0;
    if (!(anti_windup_ && saturated && pushing_further)) {
        integral_ = new_integral;
    }
    return u;
}

