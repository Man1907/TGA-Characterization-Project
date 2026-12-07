"""Antioxidant (BHT) effect on a TGA curve, learned from one measured pair.

Data: Mobil Jet Oil run alone and with 1 wt% BHT (2,6-di-tert-butyl-4-methyl-
phenol), both at ~9.9 C/min, in data/jet_oil.xlsx.

The effect is carried as a temperature shift at matched conversion, indexed
by the temperature at which the UNTREATED oil reaches that conversion:

    T_treated(alpha) = T_base(alpha) + g(dose) * dT_1pct(T_base(alpha)),

with alpha = (100 - W) / (100 - residue), so curves with a residue work too.
dT_1pct(T) is the measured protection curve (src/curves.py), smoothed: about
+18 C where the base oil is at 244 C, a peak near +25 C at 310 C, decaying
to +9.5 C by 450 C, as the inhibitor is used up scavenging radicals.

Why temperature and not conversion: radical oxidation, and so the work an
antioxidant does, is driven by temperature. Indexing by conversion would
hand the large early shift to whatever evaporates first, and a light GTL oil
would then "lose" two thirds of its Noack volatility to 1 % BHT. That is not
plausible: Noack loss is evaporation, which a radical scavenger cannot stop.

Where the antioxidant acts: a gate g_T(T) = clip((T - t_on) / 50 C, 0, 1)
multiplies the shift. For hydrocarbon engine oils, Lehrle et al. (as cited by
Rostek & Babiak 2017) put light-end evaporation below about 250 C and the
onset of degradation at 275-300 C, so the default is t_on = 250 C: no effect
on evaporation, full effect from 300 C. For the ester jet oil the measured
pair already shows +18 C at 244 C, so t_on = 194 C there, which reproduces
the measured 1 % curve. Both values are settings, not fitted constants.

What one dose can and cannot say
--------------------------------
* At 1 wt% the simulation reproduces the measured treated curve by
  construction. Every other dose rests on an ASSUMED dose response g(d):
    linear       g = d                              (no saturation)
    saturating   g = d (1 + d_half) / (d + d_half)  (g(1) = 1, ceiling 1 + d_half)
  Hindered-phenol response normally saturates, but the half-saturation dose
  d_half is not identified by one point. Doses of 0.25, 0.5 and 2 % would fix it.
* The shift was measured on a synthetic ester turbine oil. Moving it to a
  GTL or PAO oil assumes the same radical chemistry and the same relative
  benefit, which is untested.
* The pair is a single run each, so run-to-run scatter (about +/-2 C in
  T_max for repeated oil TGA runs, Rostek & Babiak 2017) is inside the shift.
* The workbook does not record the purge gas. A shift this large points to
  oxygen being present; under strictly inert gas a radical scavenger should
  change evaporation little.
"""
import numpy as np, pandas as pd
from scipy.signal import savgol_filter

from . import datasets as D
from .curves import protection_curve

BHT = dict(name="BHT (2,6-di-tert-butyl-4-methylphenol)", cas="128-37-0",
           formula="C15H24O", mw_g_mol=220.35, bp_c=265.0, mp_c=70.0)
DOSE_MODELS = ("saturating", "linear")
GATE_WIDTH_C = 50.0
T_ON_HYDROCARBON_C = 250.0


def measured_protection(jet_oil_path=None):
    """Smoothed dT_1pct as a function of base-oil temperature.
    Returns (dict(t, shift, t_on_ester), raw protection DataFrame) or (None, None)."""
    jo = D.jet_oil(jet_oil_path)
    if not jo:
        return None, None
    pc = protection_curve(jo["base"], jo["bht_1pct"], losses=np.arange(1.0, 99.6, 0.5))
    sm = savgol_filter(pc.shift_c.to_numpy(), 15, 2)
    t = pc.t_base_c.to_numpy()
    return dict(t=t, shift=sm, t_on_ester=float(t[0]) - GATE_WIDTH_C), pc


def shift_at(T_base, prof, t_on):
    """Gated dT_1pct at base-oil temperature(s) T_base. Ends are held flat."""
    T_base = np.asarray(T_base, float)
    gate = np.clip((T_base - t_on) / GATE_WIDTH_C, 0.0, 1.0)
    return gate * np.interp(T_base, prof["t"], prof["shift"])


def dose_factor(dose_pct, model="saturating", d_half=0.5):
    d = max(float(dose_pct), 0.0)
    if model == "linear":
        return d
    if model == "saturating":
        return d * (1.0 + d_half) / (d + d_half) if d > 0 else 0.0
    raise ValueError(model)


def apply_bht(T, W, prof, dose_pct, model="saturating", d_half=0.5,
              t_on=T_ON_HYDROCARBON_C):
    """Treated curve on the same temperature grid as (T, W).

    W must fall with T (a TGA curve). The residue is taken as the final
    value of W and left untouched: an antioxidant does not change ash.
    """
    T, W = np.asarray(T, float), np.asarray(W, float)
    g = dose_factor(dose_pct, model, d_half)
    if g == 0.0:
        return W.copy()
    res = float(min(W[-1], W.min()))
    span = max(100.0 - res, 1e-9)
    alpha = np.clip((100.0 - W) / span, 0.0, 1.0)
    alpha = np.maximum.accumulate(alpha)               # monotone for inversion
    a_in = np.linspace(1e-4, 1 - 1e-4, 400)
    T_base = np.interp(a_in, alpha + np.arange(len(alpha)) * 1e-12, T)
    T_new = T_base + g * shift_at(T_base, prof, t_on)
    T_new = np.maximum.accumulate(T_new)               # keep T(alpha) rising
    a_new = np.interp(T, T_new, a_in, left=0.0, right=1.0)
    return res + span * (1.0 - a_new)


def validate(jet_oil_path=None, fitted_base=None):
    """How well the 1 % simulation reproduces the measured treated run.

    fitted_base: optional callable T -> W for the base curve (e.g. the
    sigmoid fit), to check the shift on a smooth curve as the app uses it.
    """
    shift, pc = measured_protection(jet_oil_path)
    if shift is None:
        return None
    jo = D.jet_oil(jet_oil_path)
    b, t = jo["base"], jo["bht_1pct"]
    Tg = t.temperature_c.to_numpy()
    out = {}
    for label, base_fn in (("raw base", lambda x: np.interp(x, b.temperature_c, b.mass_pct)),
                           ("fitted base", fitted_base)):
        if base_fn is None:
            continue
        grid = np.linspace(20, 760, 1481)
        sim = np.interp(Tg, grid, apply_bht(grid, base_fn(grid), shift, 1.0,
                                            t_on=shift["t_on_ester"]))
        e = sim - t.mass_pct.to_numpy()
        m = (t.mass_pct > 1) & (t.mass_pct < 99)
        out[label] = dict(rmse_wt_pct=float(np.sqrt(np.mean(e[m] ** 2))),
                          max_abs_wt_pct=float(np.abs(e[m]).max()))
    return pd.DataFrame(out).T
