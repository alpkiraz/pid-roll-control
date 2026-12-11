// Minimal C++ tests, no framework. Exit code 0 = all passed.
// Each test mirrors a Python test in tests/test_pid.py or tests/test_antiwindup.py.
#include <cmath>
#include <cstdio>

#include "pid.hpp"

static int failures = 0;

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                 \
        }                                                               \
    } while (0)

static bool near(double a, double b, double tol = 1e-12) { return std::fabs(a - b) < tol; }

static void test_p_only() {
    Pid pid(2.0, 0.0, 0.0);
    CHECK(near(pid.update(1.0, 0.25, 0.001), 1.5));
}

static void test_integral_accumulates() {
    Pid pid(0.0, 2.0, 0.0);
    double u = 0.0;
    for (int k = 0; k < 5; ++k) u = pid.update(1.0, 0.0, 0.1);
    CHECK(near(u, 1.0));          // ki * (5 * 1.0 * 0.1)
}

static void test_first_call_has_no_derivative() {
    Pid pid(0.0, 0.0, 1.0);
    CHECK(pid.update(0.0, 5.0, 0.01) == 0.0);
}

static void test_derivative_on_measurement_ignores_setpoint_jump() {
    Pid pid(0.0, 0.0, 1.0);
    pid.update(0.0, 0.0, 0.01);
    CHECK(pid.update(1.0, 0.0, 0.01) == 0.0);
    CHECK(near(pid.update(1.0, 0.1, 0.1), -1.0));   // rate +1 -> D = -kd
}

static void test_output_limit() {
    Pid pid(10.0, 0.0, 0.0, 0.0, 0.5);
    CHECK(near(pid.update(1.0, 0.0, 0.01), 0.5));
    CHECK(near(pid.update(-1.0, 0.0, 0.01), -0.5));
}

static void test_anti_windup_freezes_integral() {
    Pid wound(10.0, 1.0, 0.0, 0.0, 0.5, false);
    Pid clamp(10.0, 1.0, 0.0, 0.0, 0.5, true);
    for (int k = 0; k < 100; ++k) {
        wound.update(1.0, 0.0, 0.01);
        clamp.update(1.0, 0.0, 0.01);
    }
    CHECK(near(wound.integral(), 1.0, 1e-9));
    CHECK(clamp.integral() == 0.0);
}

static void test_reset() {
    Pid pid(0.0, 1.0, 1.0);
    for (int k = 0; k < 10; ++k) pid.update(1.0, 0.0, 0.1);
    pid.reset();
    CHECK(pid.update(0.0, 0.0, 0.1) == 0.0);
}

int main() {
    test_p_only();
    test_integral_accumulates();
    test_first_call_has_no_derivative();
    test_derivative_on_measurement_ignores_setpoint_jump();
    test_output_limit();
    test_anti_windup_freezes_integral();
    test_reset();
    if (failures == 0) std::printf("All C++ tests passed\n");
    return failures == 0 ? 0 : 1;
}
