"""Noack volatility of a formulated oil from its components (mass balance).

A finished engine oil is base oils + PAO + additive package (DI) + pour-point
depressant (PPD). Each volatile component loses mass on its own, so to first
order the blend's Noack is the mass-weighted sum of its components' Noack:

    S        = sum_c x_c N_c                  (x_c = wt fraction in the blend)
    N_blend  = S + excess

The six blends of US 7,476,645 B2 (Tables VII-IX) all carry 10.35 wt% of the
same DI package, and the measured Noack is always ABOVE S (+1.0 to +3.6 wt%).
Two forms are offered for that excess:

    additive     excess = x_DI * n_DI
                 the DI package evaporates as if it were an oil of Noack n_DI
                 (its diluent oil and light additive fragments). 1 parameter.
    interaction  excess = x_DI * (n0 + n1 * S_base)
                 S_base = S / sum_c x_c, the Noack of the base-oil portion.
                 The excess grows with how volatile the base oils are. 2
                 parameters. The mechanism is not identified: every blend has
                 the same DI treat, so this data cannot say whether the DI
                 package itself, non-ideal co-evaporation or the PPD carries it.

Both reduce to S when x_DI = 0, so a plain base-oil mix is never shifted.
Coefficients are fitted by non-negative least squares, so excess >= 0.
PPD (a polymethacrylate, 0.3 wt%) is treated as non-volatile.

Component Noack values
----------------------
* GTL base oils: their own measured TGA Noack (ASTM D6375) from the patents.
  FT-4A is US7476645 Table VI; FT-4B and FT-8B are the same oils as
  US7282134 Examples 6 and 15.
* PAOs: the patent gives no Noack for them. Two sources are offered:
    power_law  the GTL base-oil law N = a KV100^b at the grade's nominal KV100
    datasheet  supplier typical values (PAO 4 and PAO 8 only; heavier grades
               fall back to the power law, where N < 0.2 wt% either way)
  Datasheet Noack is ASTM D5800 (the Noack apparatus); D6375 is calibrated to
  give the same number.
"""
import numpy as np, pandas as pd
from scipy.optimize import nnls

from . import datasets as D

EXCESS_MODELS = ("interaction", "additive")    # first = default (best leave-one-blend-out)
PAO_SOURCES = ("power_law", "datasheet")

# PAO grades in the patent blends. datasheet_noack: supplier typical values,
# read from distributor listings of Chevron Phillips Synfluid grades [verify
# against the current CPChem technical data sheets before publication]:
#   Synfluid PAO 4 cSt          KV100 3.85, Noack 13.3 wt% (ASTM D5800)
#   Synfluid PAO 8 cSt (C10)    Noack 3.9 wt%; the newer C12 "HVI" grade is
#                               listed at 2.8-3.4 wt%
# ExxonMobil lists SpectraSyn 4 at "< 14.0" wt%, consistent with the above.
PAOS = {
    "PAO-4":   dict(name="PAO 4 cSt (Chevron Phillips Synfluid)", kv100=4.0, datasheet_noack=13.3),
    "PAO-8":   dict(name="PAO 8 cSt (Chevron Phillips Synfluid)", kv100=8.0, datasheet_noack=3.9),
    "PAO-25":  dict(name="PAO 25 cSt (Chevron Phillips)",         kv100=25.0, datasheet_noack=None),
    "PAO-40":  dict(name="PAO 40 cSt (Durasyn 174)",              kv100=40.0, datasheet_noack=None),
    "PAO-100": dict(name="PAO 100 cSt (Mobil SHF-1003)",          kv100=100.0, datasheet_noack=None),
}

# US7476645 Tables VII-IX, wt% of the finished oil. Keys of measured base
# oils are their sample_id in src/datasets.py.
FT_4A, FT_4B, FT_8B = "US7476645-FT-4A", "US7282134-Ex6", "US7282134-Ex15"
COMPOSITION = {
    "0W20-FT4A-PAO40":   [(FT_4A, 73.36), ("PAO-40", 15.99)],
    "10W30-FT8B-PAO100": [(FT_8B, 78.50), ("PAO-100", 10.85)],
    "FT4A-PAO8":         [("PAO-4", 31.83), ("PAO-8", 57.52)],   # = Table IX all-PAO, see datasets.py
    "FT4A-PAO25":        [(FT_4A, 69.87), ("PAO-25", 19.47)],
    "FT4B-PAO100":       [(FT_4B, 66.15), ("PAO-100", 23.20)],
    "allFTBO-0W20":      [(FT_4B, 53.74), (FT_8B, 35.61)],
}


# ------------------------------------------------------------- components
def to_str(comps):
    """[(key, wt%)] -> 'key:wt;key:wt' (CSV-friendly, hashable)."""
    return ";".join(f"{k}:{w:g}" for k, w in comps)


def parse(s):
    """'key:wt;key:wt' -> [(key, wt%)]. Empty string -> []."""
    if not isinstance(s, str) or not s.strip():
        return []
    out = []
    for part in s.split(";"):
        k, w = part.rsplit(":", 1)
        out.append((k, float(w)))
    return out


def library():
    """Every component the engine knows: measured base oils, PAO grades.

    Columns: key, name, kind, kv100, noack (measured or datasheet, NaN when
    only the power law gives one), origin.
    """
    bo = D.base_oils(with_noack_only=True)
    rows = [dict(key=r.sample_id, name=r.name, kind="base oil", kv100=r.kv100,
                 noack=r.noack_wt_pct, origin="measured (TGA Noack, patent)")
            for r in bo.itertuples()]
    rows += [dict(key=k, name=v["name"], kind="PAO", kv100=v["kv100"],
                  noack=np.nan if v["datasheet_noack"] is None else v["datasheet_noack"],
                  origin="datasheet / power law" if v["datasheet_noack"] else "power law")
             for k, v in PAOS.items()]
    return pd.DataFrame(rows)


_MEASURED = None


def _measured():
    global _MEASURED
    if _MEASURED is None:
        bo = D.base_oils(with_noack_only=True)
        _MEASURED = dict(zip(bo.sample_id, zip(bo.kv100, bo.noack_wt_pct)))
    return _MEASURED


def component_noack(key, power_law, pao_source="power_law"):
    """(Noack wt%, origin) of one component.

    key: a base-oil sample_id, a PAO grade, or 'KV=<cSt>' for an
    unlisted hydrocarbon base oil (power law at that KV100).
    power_law: fitted src.models.PowerLawKV.
    """
    pl = lambda kv: float(power_law.predict(pd.DataFrame({"kv100": [kv]}))[0])
    if key in _measured():
        return float(_measured()[key][1]), "measured"
    if key in PAOS:
        p = PAOS[key]
        if pao_source == "datasheet" and p["datasheet_noack"] is not None:
            return float(p["datasheet_noack"]), "datasheet"
        return pl(p["kv100"]), "power law"
    if key.startswith("KV="):
        return pl(float(key[3:])), "power law"
    raise KeyError(f"unknown component {key!r}")


def base_sum(comps, power_law, pao_source="power_law"):
    """S (whole-blend basis, wt%) and S_base (base-oil portion basis)."""
    if not comps:
        return np.nan, np.nan
    x = np.array([w for _, w in comps]) / 100.0
    n = np.array([component_noack(k, power_law, pao_source)[0] for k, _ in comps])
    S = float(x @ n)
    return S, S / x.sum()


# ------------------------------------------------------------------- model
class MassBalance:
    """Blend Noack = component sum + DI excess (module docstring)."""

    def __init__(self, excess_model="interaction", pao_source="power_law"):
        if excess_model not in EXCESS_MODELS or pao_source not in PAO_SOURCES:
            raise ValueError((excess_model, pao_source))
        self.excess_model, self.pao_source = excess_model, pao_source

    def _design(self, S_base, x_di):
        if self.excess_model == "additive":
            return np.column_stack([x_di])
        return np.column_stack([x_di, x_di * S_base])

    def fit(self, rows, power_law):
        """rows: DataFrame with components (str), di_pct, noack_measured."""
        self.pl_ = power_law
        rows = rows[rows.components.fillna("").str.len() > 0]
        if len(rows) == 0:                          # nothing to learn the excess from
            self.coef_, self.used_ = np.zeros(1), "none"
            return self
        S = np.array([base_sum(parse(c), power_law, self.pao_source) for c in rows.components])
        x_di = rows.di_pct.to_numpy(float) / 100.0
        e = rows.noack_measured.to_numpy(float) - S[:, 0]
        X = self._design(S[:, 1], x_di)
        self.used_ = self.excess_model
        if self.excess_model == "interaction" and (len(np.unique(np.round(S[:, 1], 6))) < 2
                                                  or np.linalg.matrix_rank(X) < 2):
            X, self.used_ = np.column_stack([x_di]), "additive"   # slope not identified
        # Non-negative least squares: the excess can never make a blend less
        # volatile than its components. All six measured excesses are > 0,
        # but a 2-parameter fit to 5 resampled blends can swing negative at
        # the ends without this.
        self.coef_ = nnls(X, e)[0]                          # length 1 = additive form
        return self

    def excess(self, S_base, di_pct):
        x = di_pct / 100.0
        if len(self.coef_) == 1:
            return x * self.coef_[0]
        return x * (self.coef_[0] + self.coef_[1] * S_base)

    def predict(self, comps, di_pct):
        """Noack (wt%) of a blend. comps: [(key, wt%)] or its string form."""
        comps = parse(comps) if isinstance(comps, str) else comps
        S, S_base = base_sum(comps, self.pl_, self.pao_source)
        return S + self.excess(S_base, di_pct)

    def describe(self):
        if len(self.coef_) == 1:
            return f"excess = x_DI * {self.coef_[0]:.1f} wt%"
        return f"excess = x_DI * ({self.coef_[0]:.1f} + {self.coef_[1]:.3f} * S_base)"


# --------------------------------------------------------------- evaluation
def blend_rows():
    """The six patent blends with their composition string."""
    bl = D.blends()
    return bl.assign(components=bl.sample_id.map(lambda s: to_str(COMPOSITION[s])),
                     noack_measured=bl.noack_wt_pct)


def breakdown(power_law, pao_source="power_law"):
    """Per blend: component sum, measured Noack, excess, share explained."""
    rows = []
    for r in blend_rows().itertuples():
        comps = parse(r.components)
        S, S_base = base_sum(comps, power_law, pao_source)
        rows.append(dict(sample_id=r.sample_id, name=r.name, measured=r.noack_measured,
                         component_sum=S, base_portion_noack=S_base,
                         excess=r.noack_measured - S,
                         share_explained=S / r.noack_measured,
                         components=" + ".join(
                             f"{w:g}% {k} ({component_noack(k, power_law, pao_source)[0]:.2f})"
                             for k, w in comps)))
    return pd.DataFrame(rows)


def loo(power_law):
    """Leave-one-blend-out for every excess model x PAO source.

    Returns (summary, per-blend predictions). The power law is the one fitted
    on base oils; base oils are component data here, not targets.
    """
    br = blend_rows().reset_index(drop=True)
    per = []
    for em in EXCESS_MODELS:
        for ps in PAO_SOURCES:
            for i in range(len(br)):
                m = MassBalance(em, ps).fit(br.drop(index=i), power_law)
                r = br.iloc[i]
                per.append(dict(excess_model=em, pao_source=ps, sample_id=r.sample_id,
                                measured=r.noack_measured,
                                predicted=m.predict(r.components, r.di_pct)))
    per = pd.DataFrame(per)
    per["error"] = per.predicted - per.measured
    summ = (per.groupby(["excess_model", "pao_source"])
               .agg(n=("error", "size"), mae=("error", lambda e: e.abs().mean()),
                    rmse=("error", lambda e: np.sqrt((e ** 2).mean())),
                    bias=("error", "mean"), max_abs=("error", lambda e: e.abs().max()))
               .reset_index())
    return summ, per
