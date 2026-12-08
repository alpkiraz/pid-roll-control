"""Step 3: integral windup on a large step, and the clamping fix.

Run from the project folder:  python -m scripts.step_windup
"""

import matplotlib.pyplot as plt
import numpy as np

from src.controllers import PIDController
from src.metrics import step_metrics
from src.plant import PlantConfig
from src.sim import run_closed_loop

U_MAX = PlantConfig().u_max
GAINS = dict(kp=2.5, ki=6.0, kd=0.2, d_filter_tau=0.005)
START = 500  # step at t = 0.5 s


class RecordIntegral:
    """Wraps a controller and remembers its integral after every update."""

    def __init__(self, ctrl):
        self.ctrl, self.history = ctrl, []

    def reset(self):
        self.ctrl.reset()
        self.history = []

    def update(self, setpoint, measurement, dt):
        u = self.ctrl.update(setpoint, measurement, dt)
        self.history.append(self.ctrl.integral)
        return u


print("| step | anti-windup | overshoot % | settling s | ss error deg | time saturated s |")
print("|---|---|---|---|---|---|")
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 9))
for deg in (10, 45):
    sp = np.deg2rad(deg)
    for aw in (False, True):
        rec = RecordIntegral(PIDController(**GAINS, output_limit=U_MAX, anti_windup=aw))
        r = run_closed_loop(rec, lambda t: sp if t >= 0.5 else 0.0, duration_s=4.0)
        m = step_metrics(r.t[START:], r.theta[START:], sp)
        sat = np.sum(np.abs(r.u_cmd) >= U_MAX) * (r.t[1] - r.t[0])
        print(f"| {deg} deg | {'clamp' if aw else 'none'} | {m['overshoot_pct']:.1f} | "
              f"{m['settling_time']:.3f} | {np.rad2deg(m['ss_error']):.3f} | {sat:.3f} |")
        if deg == 45:
            label = "with anti-windup (clamp)" if aw else "no anti-windup"
            axes[0].plot(r.t, np.rad2deg(r.theta), label=label)
            axes[1].plot(r.t, r.u_cmd, label=label)
            axes[2].plot(r.t, rec.history, label=label)

axes[0].axhline(45, color="k", ls="--", lw=1)
axes[0].set_ylabel("roll, deg")
axes[0].set_title("45 deg step: the wound-up integral pushes the angle far past the target")
axes[1].set_ylabel("torque command, N*m")
axes[2].set_ylabel("integral of error, rad*s")
axes[2].set_xlabel("time, s")
for ax in axes:
    ax.legend()
plt.tight_layout()
plt.savefig("results_step_windup.png", dpi=120)
print("\nSaved results_step_windup.png")
plt.show()
