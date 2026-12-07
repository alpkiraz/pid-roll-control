"""Step 2: P vs PI vs PID, derivative kick, and the derivative filter.

Run from the project folder:  python -m scripts.step_pid
"""

import matplotlib.pyplot as plt
import numpy as np

from src.controllers import PController, PIDController
from src.metrics import step_metrics
from src.sim import run_closed_loop

SP = np.deg2rad(10.0)
NOISE = np.deg2rad(0.2)   # sensor noise for panel 3
START = 500               # the step happens at t = 0.5 s (sample 500)


def step(t):
    return SP if t >= 0.5 else 0.0


def run(ctrl, **kw):
    return run_closed_loop(ctrl, step, duration_s=3.5, **kw)


# ---- 1. P vs PI vs PID ---------------------------------------------------
controllers = {
    "P   (kp=2)": PController(2.0),
    "PI  (kp=2, ki=4)": PIDController(2.0, 4.0, 0.0),
    "PID (kp=2.5, ki=6, kd=0.2)": PIDController(2.5, 6.0, 0.2, d_filter_tau=0.005),
}
print("| controller | overshoot % | rise s | settling s | ss error deg |")
print("|---|---|---|---|---|")
fig, axes = plt.subplots(3, 1, figsize=(9, 10))
for name, c in controllers.items():
    r = run(c)
    m = step_metrics(r.t[START:], r.theta[START:], SP)
    print(f"| {name} | {m['overshoot_pct']:.1f} | {m['rise_time']:.3f} | "
          f"{m['settling_time']:.3f} | {np.rad2deg(m['ss_error']):.3f} |")
    axes[0].plot(r.t, np.rad2deg(r.theta), label=name)
axes[0].axhline(np.rad2deg(SP), color="k", ls="--", lw=1)
axes[0].set_ylabel("roll, deg")
axes[0].set_title("1. Integral removes the steady-state error")
axes[0].legend()

# ---- 2. Derivative kick --------------------------------------------------
print()
for mode in ("error", "measurement"):
    r = run(PIDController(2.5, 6.0, 0.2, d_filter_tau=0.005, derivative_on=mode))
    peak = np.abs(r.u_cmd).max()
    print(f"derivative on {mode:<11}: peak torque command {peak:.2f} N*m")
    axes[1].plot(r.t, r.u_cmd, label=f"derivative on {mode}")
axes[1].set_xlim(0.45, 0.8)
axes[1].set_ylabel("torque command, N*m")
axes[1].set_title("2. Derivative kick at the setpoint step (t = 0.5 s)")
axes[1].legend()

# ---- 3. Derivative filter under sensor noise -----------------------------
print()
for tau in (0.0, 0.005):
    r = run(PIDController(2.5, 6.0, 0.2, d_filter_tau=tau), noise_std=NOISE)
    jitter = r.u_cmd[-1000:].std()
    print(f"d_filter_tau={tau:<5}: torque command std in last 1 s = {jitter:.3f} N*m")
    axes[2].plot(r.t, r.u_cmd, lw=0.7, label=f"d_filter_tau = {tau} s")
axes[2].set_ylabel("torque command, N*m")
axes[2].set_xlabel("time, s")
axes[2].set_title("3. Sensor noise (0.2 deg) amplified by D, tamed by the filter")
axes[2].legend()

plt.tight_layout()
plt.savefig("results_step_pid.png", dpi=120)
print("\nSaved results_step_pid.png")
plt.show()
