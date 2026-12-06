"""Step 1: P controller on the roll axis for several gains.

Run from the project folder:  python -m scripts.step_p
"""

import matplotlib.pyplot as plt
import numpy as np

from src.controllers import PController
from src.metrics import step_metrics
from src.plant import PlantConfig
from src.sim import run_closed_loop

SETPOINT = np.deg2rad(10.0)
GAINS = [0.5, 1.0, 2.0, 4.0]
u_max = PlantConfig().u_max

print("| kp | overshoot % | rise s | settling s | ss error deg | saturated |")
print("|---|---|---|---|---|---|")
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
for kp in GAINS:
    r = run_closed_loop(PController(kp), SETPOINT, duration_s=3.0)
    m = step_metrics(r.t, r.theta, SETPOINT)
    sat = bool(np.any(np.abs(r.u_cmd) > u_max))
    print(f"| {kp} | {m['overshoot_pct']:.1f} | {m['rise_time']:.3f} | "
          f"{m['settling_time']:.3f} | {np.rad2deg(m['ss_error']):.2f} | {sat} |")
    ax1.plot(r.t, np.rad2deg(r.theta), label=f"kp={kp}")
    ax2.plot(r.t, r.u_applied, label=f"kp={kp}")

ax1.axhline(np.rad2deg(SETPOINT), color="k", ls="--", lw=1, label="setpoint")
ax1.set_ylabel("roll, deg")
ax1.legend()
ax2.set_ylabel("motor torque, N*m")
ax2.set_xlabel("time, s")
fig.suptitle("P control: higher gain = faster, less error, more overshoot")
plt.tight_layout()
plt.savefig("results_step_p.png", dpi=120)
print("Saved results_step_p.png")
plt.show()
