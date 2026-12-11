# PID Roll Control

[![tests](https://github.com/alpkiraz/pid-roll-control/actions/workflows/ci.yml/badge.svg)](https://github.com/alpkiraz/pid-roll-control/actions/workflows/ci.yml)

PID control of one roll axis of a small multirotor on a test rig, in simulation.
The model includes the three things that make real attitude control hard:
motor lag, actuator saturation and disturbance torques, plus sensor noise.
The controller is built up step by step (P, PID, anti-windup, tuning, cascade),
each step measured against the previous one, then ported to C++17.

## Plan

- [x] Plant model (inertia, damping, motor lag, saturation, disturbance) and closed-loop simulator
- [x] P controller and step-response metrics
- [x] PID with derivative on measurement and a derivative low-pass filter
- [x] Actuator limit and clamping anti-windup
- [x] Gain tuning by grid search on ITAE, with overshoot and motor-jitter limits
- [x] Cascade control (angle loop -> rate loop), compared with the single loop
- [x] C++ port of the PID, verified against the Python version

## Model

```
J * theta'' = tau - b * theta' + tau_dist        J = 0.01 kg*m^2, b = 0.1 N*m*s/rad
tau'        = (sat(u) - tau) / tau_motor          tau_motor = 20 ms, |u| <= 0.5 N*m
```

A constant 0.02 N*m disturbance (off-centre load) acts all the time. The loop
runs at 1 kHz. Angle sensor noise is 0.1 deg, gyro noise 0.5 deg/s (white).

## Results

### 1. P control: gain is a trade-off

10 deg step. A P controller can never remove the error caused by the constant
disturbance: at rest the motor must cancel it, and P only produces torque when
there is an error, so the error settles at `-tau_dist / kp`.

| kp | Overshoot | Settling (2 %) | Steady-state error |
|---|---|---|---|
| 0.5 | 7.5 % | 0.87 s | -2.29 deg |
| 1.0 | 25.0 % | 0.87 s | -1.15 deg |
| 2.0 | 48.0 % | 1.26 s | -0.57 deg |
| 4.0 | 69.1 % | 2.73 s | -0.29 deg (motor saturates) |

### 2. PID: integral removes the error, derivative damps it

| Controller | Overshoot | Settling | Steady-state error |
|---|---|---|---|
| P (kp=2) | 47.9 % | 1.26 s | -0.572 deg |
| PI (kp=2, ki=4) | 73.7 % | 2.00 s | 0.000 deg |
| PID (kp=2.5, ki=6, kd=0.2) | 20.8 % | 1.10 s | 0.000 deg |

- **Derivative kick:** differentiating the error turns the setpoint step into a
  6.23 N*m torque spike (12x the motor limit). Differentiating the measurement
  instead gives 0.42 N*m.
- **Derivative filter:** with 0.2 deg sensor noise, a first-order low-pass filter
  (5 ms) on the D term cuts the torque-command jitter from 1.02 to 0.13 N*m.

### 3. Anti-windup

On a 45 deg step the motor saturates for about 0.2 s. Without protection the
integral keeps growing during saturation and then drives the angle past the
target. Clamping (freeze the integral while saturated and pushing further into
saturation) fixes this and changes nothing when the motor never saturates:

| Step | Anti-windup | Overshoot | Settling |
|---|---|---|---|
| 10 deg | none | 20.8 % | 1.10 s |
| 10 deg | clamping | 20.8 % | 1.10 s |
| 45 deg | none | 33.6 % | 1.30 s |
| 45 deg | clamping | 9.1 % | 1.04 s |

### 4. Tuning

Scenario: 20 deg step, then a 0.15 N*m wind gust for 0.2 s, with sensor noise.
Cost: ITAE (integral of time-weighted absolute error). Minimising ITAE alone
drives the gains up without limit, turning sensor noise into a shaking motor,
so two requirements are enforced: overshoot <= 10 % and motor jitter
(std of the sample-to-sample torque change) <= 0.15 N*m. Grid search over
294 (kp, ki, kd) combinations; 275 fail the requirements. Best: kp=6, ki=4, kd=0.3.

| Gains | Overshoot | Settling | Gust peak | Gust recovery (0.5 deg) | ITAE |
|---|---|---|---|---|---|
| hand-picked (2.5, 6, 0.2) | 13.8 % | 1.05 s | 2.93 deg | 0.84 s | 0.0641 |
| tuned (6, 4, 0.3) | 1.8 % | 0.19 s | 1.63 deg | 0.26 s | 0.0253 |

Checked on 5 scenarios the search never saw (other step sizes, gusts and noise
seeds): mean ITAE 0.0656 -> 0.0266, mean overshoot 13.8 % -> 2.0 %.
`ki` matters least: the top 5 results all have kp=6, kd=0.3 and ki from 1 to 16.

### 5. Cascade control

The structure used by flight controllers such as PX4 and ArduPilot: an outer
P loop turns the angle error into a rate setpoint (limited to 200 deg/s), and an
inner PID loop turns the rate error into torque, reading the rate directly from
the gyroscope. Tuned with the same scenario, requirements and grid search
(108 combinations). Best: angle_kp=24, rate_kp=2, rate_ki=8.

| Controller | Overshoot | Settling | Gust peak | Gust recovery | Motor jitter | ITAE |
|---|---|---|---|---|---|---|
| single-loop PID (tuned) | 1.8 % | 0.19 s | 1.63 deg | 0.26 s | 0.148 N*m | 0.0253 |
| cascade (tuned) | 3.3 % | 0.22 s | 0.21 deg | 0 s | 0.119 N*m | 0.0052 |

On the 5 unseen scenarios: mean ITAE 0.0266 -> 0.0076. The cascade never leaves
the 0.5 deg band during the gust. Most of the gain comes from using the gyro:
the inner loop gets a clean rate signal instead of a differentiated, noisy angle,
so it can use much higher gain. (`rate_ki=8` is at the edge of its grid, but ITAE
barely depends on it: 0.0052 for 8, 0.0054 for 0.5 and 2.)

Reproduce every table: `python -m scripts.step_p`, `step_pid`, `step_windup`,
`tune_pid`, `compare_cascade` (each also saves a `results_*.png`).

**Limits.** Everything is simulated: one axis, a linear plant, white Gaussian
noise, no gyro bias and no motor mixing between axes. The controller sees the
true angle plus noise, not an estimate; feeding it the Kalman estimate from
[imu-attitude-estimation](https://github.com/alpkiraz/imu-attitude-estimation)
and running it on real hardware are the next steps.

## C++ port

`cpp/` holds the PID as a C++17 class (`Pid`) with derivative on measurement,
the derivative filter, the output limit and clamping anti-windup. It runs one
sample per `update()` call, with no heap allocation, no exceptions and no
dependencies, so it can move to a microcontroller unchanged.

`tests/test_cpp_port.py` feeds the same 4000 samples (a 45 deg step that
saturates the motor, then a gust) to both versions with three settings. The
torque commands are identical: the largest difference is 0.0, because both
versions do the same operations in the same order. The test requires below 1e-9.

```bash
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure
python -m pytest  # includes the C++ vs Python check
```

## Continuous integration

Every push runs `.github/workflows/ci.yml` on GitHub Actions (Ubuntu): it builds
the C++ code, runs the C++ tests, then all 62 Python tests, including the C++ vs
Python check.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
python -m pytest
python -m scripts.step_p
```

## Layout

| Path | Contents |
|---|---|
| `src/plant.py` | Plant model |
| `src/sim.py` | Closed-loop simulator (1 kHz, optional sensor and gyro noise) |
| `src/controllers.py` | P, PID (anti-windup) and cascade controllers |
| `src/metrics.py` | Step-response and disturbance metrics |
| `src/tuning.py` | Test scenario, ITAE cost with requirements, grid search |
| `scripts/` | One script per step, printing the tables above |
| `cpp/` | C++17 port of the PID, with its own tests |
| `tests/` | pytest suite |
