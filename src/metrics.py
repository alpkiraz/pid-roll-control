"""Step-response metrics: how fast, how much overshoot, how accurate.

All values are measured relative to the FINAL value the response settles at
(the same convention as MATLAB's stepinfo). The steady-state error then says
how far that final value is from the setpoint.
"""

from __future__ import annotations

import numpy as np


def step_metrics(t, y, setpoint: float, settle_band: float = 0.02) -> dict:
    """Metrics for a step response y(t) that starts at y[0].

    Returns a dict with:
      overshoot_pct  how far y goes past its final value, in % of the step
      rise_time      time from 10 % to 90 % of the step, s (nan if never reaches 90 %)
      settling_time  time after which y stays within +-settle_band of the
                     final value, s (nan if it is still outside at the end)
      ss_error       setpoint - final value
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    # Final value = mean of the last 10 % of the samples.
    n_tail = max(1, len(y) // 10)
    y0 = y[0]
    y_final = y[-n_tail:].mean()

    # BOŞLUK 1: normalised response, 0 at the start and 1 at the final value.
    # (Works for negative steps too, because we divide by a signed number.)
    yn = (y-y0) / (y_final-y0)

    # BOŞLUK 2: overshoot in percent; 0 if yn never goes above 1.
    overshoot = max(0.0, (yn.max() - 1.0) * 100)

    # BOŞLUK 3: boolean arrays, True where yn has reached 10 % / 90 %.
    above10 = yn>= 0.1
    above90 = yn>= 0.9
    if above90.any():
        # BOŞLUK 4: time of the FIRST True in above90 minus that in above10.
        # Hint: np.argmax on a boolean array gives the index of the first True.
        rise = t[np.argmax(above90)] - t[np.argmax(above10)]
    else:
        rise = np.nan

    # BOŞLUK 5: True where yn is outside the band around 1.
    outside = abs(yn-1) > settle_band
    if not outside.any():
        settling = 0.0
    else:
        last = np.flatnonzero(outside)[-1]   # index of the LAST sample outside
        settling = np.nan if last == len(y) - 1 else t[last + 1] - t[0]

    # BOŞLUK 6: steady-state error.
    ss_error = (setpoint - y_final)   

    return dict(overshoot_pct=float(overshoot), rise_time=float(rise),
                settling_time=float(settling), ss_error=float(ss_error))


def disturbance_metrics(t, y, setpoint: float, t_start: float, band: float) -> dict:
    """How badly a disturbance starting at t_start knocks y off the setpoint.

    Returns:
      peak_deviation  largest |y - setpoint| after t_start
      recovery_time   time from t_start until |y - setpoint| stays within band
                      (nan if it never does)
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    after = t >= t_start
    dev = np.abs(y[after] - setpoint)
    tt = t[after]
    outside = np.flatnonzero(dev > band)
    if len(outside) == 0:
        recovery = 0.0
    elif outside[-1] == len(dev) - 1:
        recovery = np.nan
    else:
        recovery = tt[outside[-1] + 1] - t_start
    return dict(peak_deviation=float(dev.max()), recovery_time=float(recovery))
