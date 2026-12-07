"""TGA curve handling: smoothing, DTG, scalar extraction, additive effect."""
import numpy as np, pandas as pd
from scipy.signal import savgol_filter


def _odd(n):
    n = int(n); return n if n % 2 else n + 1


def smooth(T, m, frac=0.06, order=3):
    """Wide default on purpose: differentiating TG amplifies noise badly."""
    n = len(m)
    w = _odd(max(11, min(n - 1 if n % 2 == 0 else n - 2, int(n * frac))))
    return m.copy() if w <= order else savgol_filter(m, w, order)


def dtg(T, m, heating_rate, do_smooth=True):
    """Returns (smoothed mass, DTG in %/min). Needs beta for the unit."""
    ms = smooth(T, m) if do_smooth else m
    return ms, -np.gradient(ms, T) * heating_rate


def scalars(T, mass_pct, heating_rate, rate_threshold=1.0, residue_at=600.0):
    """T5, T50, Ti, Tp, Tb, DTGmax, residue. Definitions match the literature."""
    T = np.asarray(T, float); m = np.asarray(mass_pct, float)
    ms, d = dtg(T, m, heating_rate)
    i = int(np.argmax(d))
    above = np.flatnonzero(d >= rate_threshold)
    at = lambda p: float(np.interp(100 - p, ms[::-1], T[::-1]))
    return dict(t5=at(5), t50=at(50),
                ti=float(T[above[0]]) if len(above) else np.nan,
                tp=float(T[i]), dtg_max=float(d[i]),
                tb=float(T[above[-1]]) if len(above) else np.nan,
                residue_pct=float(np.interp(residue_at, T, ms))
                             if T.max() >= residue_at else np.nan,
                heating_rate=float(heating_rate))


def protection_curve(base, treated, losses=None):
    """Temperature shift at matched mass loss. Positive = treated decomposes later.

    An antioxidant is consumed as it works, so its benefit is largest at low
    conversion and decays. A single delta-Ti hides that; this shows it.
    """
    losses = np.arange(1, 100, 1.0) if losses is None else np.asarray(losses)
    gb, mb = base.temperature_c.to_numpy(), base.mass_pct.to_numpy()
    gt, mt = treated.temperature_c.to_numpy(), treated.mass_pct.to_numpy()
    return pd.DataFrame([dict(loss_pct=L,
        t_base_c=np.interp(100 - L, mb[::-1], gb[::-1]),
        t_treated_c=np.interp(100 - L, mt[::-1], gt[::-1])) for L in losses]
        ).assign(shift_c=lambda d: d.t_treated_c - d.t_base_c)


def volatility_check(base, treated, lo=150, hi=270, dose_pct=1.0):
    """Is the additive just boiling off? A volatile additive at dose_pct would
    show roughly that much EXTRA loss in the treated run below its boiling point."""
    g = np.arange(lo, hi + 1, 2.0)
    d = (np.interp(g, treated.temperature_c, treated.mass_pct)
         - np.interp(g, base.temperature_c, base.mass_pct))
    return dict(window_c=f"{lo}-{hi}", mean_diff_pct=float(d.mean()),
                expected_if_evaporating=-abs(dose_pct),
                verdict="acting chemically" if d.mean() > -dose_pct / 2
                        else "consistent with evaporation")
