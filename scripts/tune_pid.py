"""Step 4: tune the PID by grid search, then test it on scenarios it never saw.

1. Grid-search kp, ki, kd on the tuning scenario (20 deg step + wind gust).
2. Compare the hand-picked and the tuned gains on that scenario.
3. Check both on 5 different scenarios (other steps, gusts, noise seeds).
4. Print markdown tables for the README and save results_tune.png.

Run from the project folder:  python -m scripts.tune_pid
"""

import matplotlib.pyplot as plt
import numpy as np

from src.metrics import disturbance_metrics, step_metrics
from src.tuning import (JITTER_LIMIT, OVERSHOOT_LIMIT, Scenario, evaluate, grid_search_pid,
                        jitter, make_pid, run_scenario)

KPS = [1, 2, 4, 6, 8, 12, 16]
KIS = [1, 2, 4, 8, 16, 32, 64]
KDS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.6]
HAND = dict(kp=2.5, ki=6.0, kd=0.2)
TUNE = Scenario()
VALIDATION = [
    Scenario(step_deg=10, gust_time=2.0, gust_torque=0.10, seed=1),
    Scenario(step_deg=30, gust_time=2.5, gust_torque=0.20, seed=2),
    Scenario(step_deg=45, gust_time=3.0, gust_torque=0.15, seed=3),
    Scenario(step_deg=-20, gust_time=2.2, gust_torque=-0.15, seed=4),
    Scenario(step_deg=15, gust_time=2.8, gust_torque=0.25, gust_duration=0.1, seed=5),
]

# ---- 1. Tune ------------------------------------------------------------------
n = len(KPS) * len(KIS) * len(KDS)
print(f"Grid search over {n} combinations (about 20-30 s)...")
best, best_score, results = grid_search_pid(KPS, KIS, KDS, TUNE)
rejected = sum(1 for r in results if r[3] == float("inf"))
print(f"Best gains: {best}  ITAE {best_score:.4f}")
print(f"{rejected} of {n} combinations rejected (overshoot > {OVERSHOOT_LIMIT} % "
      f"or motor jitter > {JITTER_LIMIT} N*m)")
print("Top 5:")
for kp, ki, kd, s in sorted(results, key=lambda r: r[3])[:5]:
    print(f"  kp={kp:<4} ki={ki:<4} kd={kd:<5} ITAE={s:.4f}")


# ---- 2. Hand vs tuned on the tuning scenario -------------------------------------
def describe(gains, sc):
    r = run_scenario(make_pid(**gains), sc)
    dt = r.t[1] - r.t[0]
    k0, kg = int(round(sc.step_time / dt)), int(round(sc.gust_time / dt))
    sp = np.deg2rad(sc.step_deg)
    m = step_metrics(r.t[k0:kg], r.theta[k0:kg], sp)
    d = disturbance_metrics(r.t, r.theta, sp, sc.gust_time, band=np.deg2rad(0.5))
    return r, dict(overshoot=m["overshoot_pct"], settling=m["settling_time"],
                   gust_peak=np.rad2deg(d["peak_deviation"]), recovery=d["recovery_time"],
                   jitter=jitter(r.u_cmd), itae=evaluate(**gains, sc=sc)["itae"])


print("\n| gains | overshoot % | settling s | gust peak deg | gust recovery s | motor jitter N*m | ITAE |")
print("|---|---|---|---|---|---|---|")
runs = {}
for name, g in [("hand", HAND), ("tuned", best)]:
    r, m = describe(g, TUNE)
    runs[name] = r
    label = f"{name} (kp={g['kp']}, ki={g['ki']}, kd={g['kd']})"
    print(f"| {label} | {m['overshoot']:.1f} | {m['settling']:.3f} | {m['gust_peak']:.2f} | "
          f"{m['recovery']:.3f} | {m['jitter']:.3f} | {m['itae']:.4f} |")

# ---- 3. Validation on unseen scenarios --------------------------------------------
print("\nValidation on 5 unseen scenarios:")
print("| scenario | ITAE hand | ITAE tuned | overshoot % hand | overshoot % tuned |")
print("|---|---|---|---|---|")
hand_all, tuned_all = [], []
for i, sc in enumerate(VALIDATION, 1):
    h, tu = evaluate(**HAND, sc=sc), evaluate(**best, sc=sc)
    hand_all.append(h)
    tuned_all.append(tu)
    print(f"| {i}: step {sc.step_deg} deg, gust {sc.gust_torque} N*m | {h['itae']:.4f} | "
          f"{tu['itae']:.4f} | {h['overshoot_pct']:.1f} | {tu['overshoot_pct']:.1f} |")


def mean(rows, key):
    return np.mean([m[key] for m in rows])


print(f"| **mean** | **{mean(hand_all, 'itae'):.4f}** | **{mean(tuned_all, 'itae'):.4f}** | "
      f"**{mean(hand_all, 'overshoot_pct'):.1f}** | **{mean(tuned_all, 'overshoot_pct'):.1f}** |")

# ---- 4. Plot ------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
for name, r in runs.items():
    ax1.plot(r.t, np.rad2deg(r.theta), label=name)
    ax2.plot(r.t, r.u_cmd, lw=0.7, label=name)
ax1.plot(r.t, np.rad2deg(r.setpoint), "k--", lw=1, label="setpoint")
ax1.axvspan(TUNE.gust_time, TUNE.gust_time + TUNE.gust_duration, color="orange", alpha=0.2, label="wind gust")
ax1.set_ylabel("roll, deg")
ax1.legend()
ax2.set_ylabel("torque command, N*m")
ax2.set_xlabel("time, s")
ax2.legend()
fig.suptitle("Hand-picked vs grid-searched PID: 20 deg step, then a wind gust")
plt.tight_layout()
plt.savefig("results_tune.png", dpi=120)
print("\nSaved results_tune.png")
plt.show()
