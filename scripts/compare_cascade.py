"""Step 5: cascade (angle -> rate) control vs the tuned single-loop PID.

1. Grid-search the cascade gains on the same scenario and requirements as Step 4.
2. Compare it with the tuned PID from Step 4 on that scenario.
3. Check both on the same 5 unseen scenarios.
4. Save results_cascade.png.

Run from the project folder:  python -m scripts.compare_cascade
"""

import matplotlib.pyplot as plt
import numpy as np

from src.metrics import disturbance_metrics, step_metrics
from src.tuning import (Scenario, evaluate_controller, grid_search_cascade, jitter,
                        make_cascade, make_pid, run_scenario)

TUNED_PID = dict(kp=6, ki=4, kd=0.3)          # best gains from Step 4
ANGLE_KPS = [8, 12, 16, 24, 32, 48]
RATE_KPS = [0.5, 0.8, 1.2, 1.6, 2, 3]
RATE_KIS = [0.5, 2, 8]
TUNE = Scenario()
VALIDATION = [
    Scenario(step_deg=10, gust_time=2.0, gust_torque=0.10, seed=1),
    Scenario(step_deg=30, gust_time=2.5, gust_torque=0.20, seed=2),
    Scenario(step_deg=45, gust_time=3.0, gust_torque=0.15, seed=3),
    Scenario(step_deg=-20, gust_time=2.2, gust_torque=-0.15, seed=4),
    Scenario(step_deg=15, gust_time=2.8, gust_torque=0.25, gust_duration=0.1, seed=5),
]

# ---- 1. Tune the cascade ----------------------------------------------------------
n = len(ANGLE_KPS) * len(RATE_KPS) * len(RATE_KIS)
print(f"Cascade grid search over {n} combinations (about 10 s)...")
best, best_score, results = grid_search_cascade(ANGLE_KPS, RATE_KPS, RATE_KIS, TUNE)
print(f"Best cascade gains: {best}  ITAE {best_score:.4f}")


def controllers():
    return {
        "single-loop PID (kp=6, ki=4, kd=0.3)": make_pid(**TUNED_PID),
        f"cascade (angle_kp={best['angle_kp']}, rate_kp={best['rate_kp']}, "
        f"rate_ki={best['rate_ki']})": make_cascade(**best),
    }


# ---- 2. Compare on the tuning scenario ----------------------------------------------
print("\n| controller | overshoot % | settling s | gust peak deg | gust recovery s | motor jitter N*m | ITAE |")
print("|---|---|---|---|---|---|---|")
runs = {}
sp = np.deg2rad(TUNE.step_deg)
for name, ctrl in controllers().items():
    r = run_scenario(ctrl, TUNE)
    runs[name] = r
    k0, kg = 500, int(round(TUNE.gust_time * 1000))
    m = step_metrics(r.t[k0:kg], r.theta[k0:kg], sp)
    d = disturbance_metrics(r.t, r.theta, sp, TUNE.gust_time, band=np.deg2rad(0.5))
    itae = evaluate_controller(ctrl, TUNE)["itae"]
    print(f"| {name} | {m['overshoot_pct']:.1f} | {m['settling_time']:.3f} | "
          f"{np.rad2deg(d['peak_deviation']):.2f} | {d['recovery_time']:.3f} | "
          f"{jitter(r.u_cmd):.3f} | {itae:.4f} |")

# ---- 3. Validation ----------------------------------------------------------------
print("\nValidation on 5 unseen scenarios (ITAE, lower is better):")
print("| scenario | single-loop PID | cascade |")
print("|---|---|---|")
single_all, casc_all = [], []
for i, sc in enumerate(VALIDATION, 1):
    s = evaluate_controller(make_pid(**TUNED_PID), sc)["itae"]
    c = evaluate_controller(make_cascade(**best), sc)["itae"]
    single_all.append(s)
    casc_all.append(c)
    print(f"| {i}: step {sc.step_deg} deg, gust {sc.gust_torque} N*m | {s:.4f} | {c:.4f} |")
print(f"| **mean** | **{np.mean(single_all):.4f}** | **{np.mean(casc_all):.4f}** |")

# ---- 4. Plot ------------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 9))
for name, r in runs.items():
    short = name.split(" (")[0]
    axes[0].plot(r.t, np.rad2deg(r.theta), label=short)
    axes[1].plot(r.t, np.rad2deg(r.omega), label=short)
    axes[2].plot(r.t, r.u_cmd, lw=0.7, label=short)
axes[0].plot(r.t, np.rad2deg(r.setpoint), "k--", lw=1, label="setpoint")
for ax in axes:
    ax.axvspan(TUNE.gust_time, TUNE.gust_time + TUNE.gust_duration, color="orange", alpha=0.2)
    ax.legend()
axes[0].set_ylabel("roll, deg")
axes[1].set_ylabel("roll rate, deg/s")
axes[1].axhline(200, color="gray", ls=":", lw=1)
axes[2].set_ylabel("torque command, N*m")
axes[2].set_xlabel("time, s")
fig.suptitle("Single-loop PID vs cascade: 20 deg step, then a wind gust (orange)")
plt.tight_layout()
plt.savefig("results_cascade.png", dpi=120)
print("\nSaved results_cascade.png")
plt.show()
