"""Noack volatility of a formulated oil from its components (mass balance).

A finished engine oil is base oils (+ PAO) + additive package (DI) + optional
viscosity-index improver (VII) + pour-point depressant (PPD). Each volatile
component loses mass on its own, so to first order the blend's Noack is the
mass-weighted sum of its components' Noack:

    S        = sum_c x_c N_c                  (x_c = wt fraction in the blend)
    S_base   = S / sum_c x_c                  (Noack of the base-oil portion)
    N_blend  = S + excess

Every measured blend lies ABOVE S. The excess is carried by the additives:

    excess = x_DI * f_p(S_base) + x_VII * n_VII

    f_p = n0_p                      "additive" form, per DI package p
    f_p = n0_p + n1_p * S_base      "interaction" form, used for a package
                                    only when >= 4 training blends carry it

with all coefficients >= 0 (non-negative least squares, fitted jointly), so
the excess can never make a blend less volatile than its components. Both
forms vanish at x_DI = x_VII = 0: a plain base-oil mix is never shifted.

The excess depends on WHICH package is used. WO 2005/066314 blends three
commercial packages into the same GTL base oils, and their excess per unit
DI differs about tenfold (src/../analysis/results/report.txt section 4b).
For a package with no training blends, f is the mean of the fitted
packages' average f, and its uncertainty is the spread between packages.

n_VII is the effective Noack of an OCP viscosity-improver concentrate (a
polymer in light diluent oil), fitted from the two WO blends that carry one.

PPD (a polymethacrylate, 0.2-0.3 wt%) is treated as non-volatile.

Data and component Noack values
-------------------------------
* Blends: US 7,476,645 B2 Tables VII-IX (6, package A); WO 2005/066314
  A1 Table IV (6 with TGA Noack: package A + VII x2, B x1, C x3);
  WO 2006/019821 A2 Table 4-5 (1, package C, method not stated); US 9,222,049
  B2 Table 2 (6, package D at 10 and 12.5 wt%, ASTM D5800 for blends and
  their base oils alike).
* Check only: US 8,658,018 B2 Table III, five base-oil mixtures without
  additives (base_mix_check).
* GTL base oils: their own measured TGA Noack (ASTM D6375) from the patents.
* PAO 4 and PAO 8: Chevron Phillips Synfluid C10-based grades, manufacturer
  brochure "Synfluid PAO, Designed for extreme performance" (2015): PAO 4 cSt
  KV100 3.8, Noack 13.6 wt%; PAO 8 cSt KV100 7.8, Noack 3.8 wt%. These are
  the grades of the patent's era (the C12 "HVI" grades came later).
  Heavier PAOs (25-100) have no published Noack; the GTL power law puts them
  below 0.2 wt%.
* Chevron 600R (Group II, WO Ex 11-12): KV100 11.83 cSt, VI 108, Noack
  2.2 wt% (ASTM D5800-B), CHEVRON 600R technical bulletin of ICONIC Base Oil
  (Brazil), revised 14/07/2023. (A Chevron sheet once hosted by a US
  distributor gave 2 wt%, CEC-L-40; that link no longer resolves.)
* US 9,222,049 and US 8,658,018 base oils: their patents' own D5800 Noack.
* Chevron GTL Base Oil 9.8 (WO Ex 9-10): KV100 9.83, VI 163; no Noack
  reported, so the GTL power law is used (about 1.4 wt%) [estimate].
"""
import numpy as np, pandas as pd
from scipy.optimize import nnls

from . import datasets as D

EXCESS_MODELS = ("interaction", "additive")    # first = default
PAO_SOURCES = ("datasheet", "power_law")       # first = default
MIN_BLENDS_FOR_SLOPE = 4

PAOS = {
    "PAO-4":   dict(name="PAO 4 cSt (Chevron Phillips Synfluid, C10)", kv100=3.8,
                    datasheet_noack=13.6),
    "PAO-8":   dict(name="PAO 8 cSt (Chevron Phillips Synfluid, C10)", kv100=7.8,
                    datasheet_noack=3.8),
    "PAO-25":  dict(name="PAO 25 cSt (Chevron Phillips)",  kv100=25.0, datasheet_noack=None),
    "PAO-40":  dict(name="PAO 40 cSt (Durasyn 174)",       kv100=40.0, datasheet_noack=None),
    "PAO-100": dict(name="PAO 100 cSt (Mobil SHF-1003)",   kv100=100.0, datasheet_noack=None),
}
# Other named components without a patent TGA Noack. ASTM D5800 / CEC-L-40
# (Noack evaporator) values are used as if they were TGA Noack (D6375 is
# calibrated to reproduce them).
_D5800_049 = "patent, ASTM D5800 (US 9,222,049 Table 1)"
_D5800_018 = "patent, ASTM D5800 (US 8,658,018 Tables I-II)"
OTHERS = {
    "Chevron-600R": dict(name="Group II base oil 12 cSt (Chevron 600R)", kv100=11.83,
                         noack=2.2, origin="datasheet, ASTM D5800-B"),
    "GTL-9.8":      dict(name="GTL base oil 9.8 cSt (Chevron GTL Base Oil 9.8)",
                         kv100=9.83, noack=None, origin="power law"),
    "US9222049-BO1": dict(name="GTL base oil 3.9 cSt (Shell GTL 4, US9222049 base oil 1)",
                          kv100=3.88, noack=14.0, origin=_D5800_049),
    "US9222049-BO2": dict(name="GTL base oil 3.8 cSt (Shell GTL 4, US9222049 base oil 2)",
                          kv100=3.75, noack=15.0, origin=_D5800_049),
    "Yubase-3":     dict(name="Group II base oil 3.1 cSt (SK Yubase 3)", kv100=3.11,
                         noack=40.1, origin=_D5800_049),
    "Yubase-4":     dict(name="Group III base oil 4.3 cSt (SK Yubase 4)", kv100=4.34,
                         noack=14.5, origin=_D5800_049),
    "Yubase-4+":    dict(name="Group III base oil 4.1 cSt (SK Yubase 4+)", kv100=4.11,
                         noack=13.4, origin=_D5800_049),
    "FT-A-US8658018": dict(name="GTL base oil 2.8 cSt (US8658018 FT-A)", kv100=2.806,
                           noack=34.32, origin=_D5800_018),
    "FT-C-US8658018": dict(name="GTL base oil 3.1 cSt (US8658018 FT-C)", kv100=3.081,
                           noack=27.23, origin=_D5800_018),
    "EM-100SN":    dict(name="Group I base oil 4.0 cSt (ExxonMobil 100SN)", kv100=4.032,
                        noack=26.3, origin=_D5800_018),
    "EM-330SN":    dict(name="Group I base oil 8.3 cSt (ExxonMobil 330SN)", kv100=8.299,
                        noack=7.63, origin=_D5800_018),
    "EM-CORE150":  dict(name="Group I base oil 5.2 cSt (ExxonMobil CORE 150)", kv100=5.248,
                        noack=17.84, origin=_D5800_018 + ", converted from D5800 A"),
}

FT_4A, FT_4B, FT_8B = "US7476645-FT-4A", "US7282134-Ex6", "US7282134-Ex15"
GTL_63A, GTL_63B = "US7282134-Ex10", "US7282134-Ex11"   # WO "Example 4", "Example 5"
COMPOSITION = {          # wt% of the finished oil
    # US7476645 Tables VII-IX
    "0W20-FT4A-PAO40":   [(FT_4A, 73.36), ("PAO-40", 15.99)],
    "10W30-FT8B-PAO100": [(FT_8B, 78.50), ("PAO-100", 10.85)],
    "FT4A-PAO8":         [("PAO-4", 31.83), ("PAO-8", 57.52)],   # = Table IX all-PAO, see datasets.py
    "FT4A-PAO25":        [(FT_4A, 69.87), ("PAO-25", 19.47)],
    "FT4B-PAO100":       [(FT_4B, 66.15), ("PAO-100", 23.20)],
    "allFTBO-0W20":      [(FT_4B, 53.74), (FT_8B, 35.61)],
    # WO 2005/066314 Table IV
    "WO066314-Ex6":  [(FT_4B, 86.30)],
    "WO066314-Ex8":  [(GTL_63B, 88.70)],
    "WO066314-Ex9":  [(GTL_63B, 79.83), ("GTL-9.8", 8.87)],
    "WO066314-Ex10": [(GTL_63B, 26.61), ("GTL-9.8", 62.09)],
    "WO066314-Ex11": [(GTL_63A, 47.67), ("Chevron-600R", 31.78)],
    "WO066314-Ex12": [(GTL_63A, 31.78), ("Chevron-600R", 47.67)],
    # WO 2006/019821 Table 4. FT-4.5 = US7282134 Example 7 (KV100 4.524, VI
    # 149 and FIMS 89.4/10.4/0.2 identical); FT-9.8 = Chevron GTL Base Oil 9.8.
    "WO019821-EO1":  [("US7282134-Ex7", 79.83), ("GTL-9.8", 8.87)],
    # US 9,222,049 Table 2
    "US9222049-Ex1": [("US9222049-BO1", 89.8)],
    "US9222049-Ex2": [("US9222049-BO2", 87.3)],
    "US9222049-C1":  [("Yubase-4", 87.3)],
    "US9222049-C2":  [("Yubase-4+", 87.3)],
    "US9222049-C3":  [("Yubase-3", 40.6), ("Yubase-4", 46.7)],
    "US9222049-C4":  [("Yubase-3", 40.4), ("Yubase-4", 46.4)],
}
# The other reading of US7476645 Table VIII column 1, for sensitivity only.
ALT_FT4A_PAO8 = [(FT_4A, 31.83), ("PAO-8", 57.52)]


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
    """Every component the engine knows. noack is NaN where only the power
    law gives one."""
    bo = D.base_oils(with_noack_only=True)
    rows = [dict(key=r.sample_id, name=r.name, kind="base oil", kv100=r.kv100,
                 noack=r.noack_wt_pct, origin="measured (TGA Noack, patent)")
            for r in bo.itertuples()]
    rows += [dict(key=k, name=v["name"], kind="base oil", kv100=v["kv100"],
                  noack=np.nan if v["noack"] is None else v["noack"], origin=v["origin"])
             for k, v in OTHERS.items()]
    rows += [dict(key=k, name=v["name"], kind="PAO", kv100=v["kv100"],
                  noack=np.nan if v["datasheet_noack"] is None else v["datasheet_noack"],
                  origin="manufacturer datasheet" if v["datasheet_noack"] else "power law")
             for k, v in PAOS.items()]
    return pd.DataFrame(rows)


_MEASURED = None


def _measured():
    global _MEASURED
    if _MEASURED is None:
        bo = D.base_oils(with_noack_only=True)
        _MEASURED = dict(zip(bo.sample_id, zip(bo.kv100, bo.noack_wt_pct)))
    return _MEASURED


def component_noack(key, power_law, pao_source="datasheet"):
    """(Noack wt%, origin) of one component.

    key: a base-oil sample_id, a key of OTHERS or PAOS, or 'KV=<cSt>' for an
    unlisted hydrocarbon base oil (power law at that KV100).
    """
    pl = lambda kv: float(power_law.predict(pd.DataFrame({"kv100": [kv]}))[0])
    if key in _measured():
        return float(_measured()[key][1]), "measured"
    if key in OTHERS:
        o = OTHERS[key]
        return (float(o["noack"]), o["origin"]) if o["noack"] is not None else \
               (pl(o["kv100"]), "power law")
    if key in PAOS:
        p = PAOS[key]
        if pao_source == "datasheet" and p["datasheet_noack"] is not None:
            return float(p["datasheet_noack"]), "manufacturer datasheet"
        return pl(p["kv100"]), "power law"
    if key.startswith("KV="):
        return pl(float(key[3:])), "power law"
    raise KeyError(f"unknown component {key!r}")


def base_sum(comps, power_law, pao_source="datasheet"):
    """S (whole-blend basis, wt%) and S_base (base-oil portion basis)."""
    if not comps:
        return np.nan, np.nan
    x = np.array([w for _, w in comps]) / 100.0
    n = np.array([component_noack(k, power_law, pao_source)[0] for k, _ in comps])
    S = float(x @ n)
    return S, S / x.sum()


# ------------------------------------------------------------------- model
UNKNOWN = "unknown"


class MassBalance:
    """Blend Noack = component sum + package-specific DI excess + VII term."""

    def __init__(self, excess_model="interaction", pao_source="datasheet"):
        if excess_model not in EXCESS_MODELS or pao_source not in PAO_SOURCES:
            raise ValueError((excess_model, pao_source))
        self.excess_model, self.pao_source = excess_model, pao_source

    @staticmethod
    def _rows(rows):
        rows = rows[rows.components.fillna("").astype(str).str.len() > 0].copy()
        for c, d in (("di_package", "A"), ("vii_pct", 0.0)):
            if c not in rows:
                rows[c] = d
        rows["vii_pct"] = rows.vii_pct.fillna(0.0)
        return rows

    def fit(self, rows, power_law):
        """rows: DataFrame with components (str), di_pct, di_package,
        vii_pct, noack_measured."""
        self.pl_ = power_law
        rows = self._rows(rows)
        self.cols_, self.coef_ = [], np.zeros(0)
        self.pkg_mean_ = {}
        if len(rows) == 0:
            return self
        S = np.array([base_sum(parse(c), power_law, self.pao_source) for c in rows.components])
        x_di = rows.di_pct.to_numpy(float) / 100.0
        x_vii = rows.vii_pct.to_numpy(float) / 100.0
        pkg = rows.di_package.astype(str).to_numpy()
        e = rows.noack_measured.to_numpy(float) - S[:, 0]
        cols, X = [], []
        for p in sorted(set(pkg)):
            m = (pkg == p)
            cols.append((p, "n0")); X.append(x_di * m)
            if (self.excess_model == "interaction" and m.sum() >= MIN_BLENDS_FOR_SLOPE
                    and len(np.unique(np.round(S[m, 1], 6))) >= 2):
                cols.append((p, "n1")); X.append(x_di * S[:, 1] * m)
        if (x_vii > 0).any():
            cols.append(("VII", "n_vii")); X.append(x_vii)
        X = np.column_stack(X)
        self.cols_, self.coef_ = cols, nnls(X, e)[0]
        # average DI excess per unit DI, per package (for unknown packages)
        for p in sorted(set(pkg)):
            m = (pkg == p) & (x_di > 0)
            self.pkg_mean_[p] = float(np.mean([self._f(p, sb) for sb in S[m, 1]])) if m.any() else 0.0
        return self

    def _coef(self, p, kind):
        for (cp, ck), v in zip(self.cols_, self.coef_):
            if cp == p and ck == kind:
                return float(v)
        return None

    def _f(self, p, S_base):
        """DI excess per unit DI fraction for package p."""
        n0 = self._coef(p, "n0")
        if n0 is None:                          # package not in training data
            return self.unknown_f()
        n1 = self._coef(p, "n1") or 0.0
        return n0 + n1 * S_base

    def unknown_f(self):
        v = list(self.pkg_mean_.values())
        return float(np.mean(v)) if v else 0.0

    def packages(self):
        return sorted(self.pkg_mean_)

    def excess(self, S_base, di_pct, package="A", vii_pct=0.0):
        n_vii = self._coef("VII", "n_vii") or 0.0
        return di_pct / 100.0 * self._f(package, S_base) + vii_pct / 100.0 * n_vii

    def predict(self, comps, di_pct, package="A", vii_pct=0.0):
        """Noack (wt%) of a blend. comps: [(key, wt%)] or its string form."""
        comps = parse(comps) if isinstance(comps, str) else comps
        S, S_base = base_sum(comps, self.pl_, self.pao_source)
        return S + self.excess(S_base, di_pct, package, vii_pct)

    def describe(self):
        parts = []
        for p in self.packages():
            n0, n1 = self._coef(p, "n0"), self._coef(p, "n1")
            parts.append(f"{p}: x_DI*({n0:.1f}" + (f" + {n1:.2f}*S_base)" if n1 is not None else ")"))
        nv = self._coef("VII", "n_vii")
        if nv is not None:
            parts.append(f"VII: x_VII*{nv:.1f}")
        return "; ".join(parts)


# --------------------------------------------------------------- evaluation
# Blends reported but kept out of every fit, with the reason. WO019821-EO1 is
# the only blend measured BELOW its component sum (9.0 vs 10.1 wt%); its Noack
# method is not stated and its package is only assumed to be C. Its base oil
# (US7282134 Ex 7, 12.53 wt%) also sits 1.7 wt% above the GTL power law.
CHECK_ONLY = {"WO019821-EO1": "Noack method not stated; package assumed; "
                              "measured below its component sum"}


def blend_rows(include_check_only=False):
    """All blends with a measured Noack, with composition and package.
    Rows in CHECK_ONLY are left out unless include_check_only."""
    us = D.blends().assign(di_package="A", vii_pct=0.0,
                           source="US 7,476,645 B2, Tables VII-IX",
                           noack_method="ASTM D6375 (TGA)")
    wo = D.blends_wo066314().assign(source="WO 2005/066314 A1, Table IV",
                                    noack_method="ASTM D6375 (TGA)")
    cols = ["sample_id", "name", "oil_class", "source", "noack_method", "kv100",
            "visc_index", "noack_wt_pct", "di_pct", "di_package", "vii_pct", "ppd_pct"]
    bl = pd.concat([us[cols], wo[cols], D.blends_more()[cols]], ignore_index=True)
    if not include_check_only:
        bl = bl[~bl.sample_id.isin(CHECK_ONLY)].reset_index(drop=True)
    return bl.assign(components=bl.sample_id.map(lambda s: to_str(COMPOSITION[s])),
                     noack_measured=bl.noack_wt_pct)


def breakdown(power_law, pao_source="datasheet", rows=None):
    """Per blend: component sum, measured Noack, excess, share explained."""
    out = []
    for r in (blend_rows() if rows is None else rows).itertuples():
        comps = parse(r.components)
        S, S_base = base_sum(comps, power_law, pao_source)
        out.append(dict(sample_id=r.sample_id, name=r.name, package=r.di_package,
                        di_pct=r.di_pct, vii_pct=r.vii_pct, measured=r.noack_measured,
                        component_sum=S, base_portion_noack=S_base,
                        excess=r.noack_measured - S,
                        excess_per_unit_di=(r.noack_measured - S) / (r.di_pct / 100)
                        if not r.vii_pct else np.nan,
                        share_explained=S / r.noack_measured,
                        components=" + ".join(
                            f"{w:g}% {k} ({component_noack(k, power_law, pao_source)[0]:.2f})"
                            for k, w in comps)))
    return pd.DataFrame(out)


def base_mix_check(power_law, pao_source="datasheet"):
    """Component sum vs measured Noack for additive-free base-oil mixtures
    (US 8,658,018 Table III): the error the mass balance has with no DI."""
    out = []
    for sid, comps, meas in D.BASE_MIXES:
        S, _ = base_sum(comps, power_law, pao_source)
        out.append(dict(sample_id=sid, components=to_str(comps), measured=meas,
                        component_sum=S, error=S - meas, rel_error=(S - meas) / meas))
    return pd.DataFrame(out)


def _predict_row(m, r):
    return m.predict(r.components, r.di_pct, r.di_package, r.vii_pct)


def loo(power_law, rows=None):
    """Two held-out tests for every excess form x PAO source.

    within   leave-one-blend-out; the held-out blend's package keeps its
             other blends (NaN when it has none)
    package  leave-one-PACKAGE-out; every blend of the held-out package is
             predicted as an unknown package, from the others only
    """
    br = (blend_rows() if rows is None else rows).reset_index(drop=True)
    per = []
    for em in EXCESS_MODELS:
        for ps in PAO_SOURCES:
            for i in range(len(br)):
                r = br.iloc[i]
                tr = br.drop(index=i)
                m = MassBalance(em, ps).fit(tr, power_law)
                within = (_predict_row(m, r) if (tr.di_package == r.di_package).any()
                          else np.nan)
                mp = MassBalance(em, ps).fit(br[br.di_package != r.di_package], power_law)
                unknown = mp.predict(r.components, r.di_pct, UNKNOWN, r.vii_pct)
                per.append(dict(excess_model=em, pao_source=ps, sample_id=r.sample_id,
                                package=r.di_package, measured=r.noack_measured,
                                within=within, unknown_package=unknown))
    per = pd.DataFrame(per)
    per["err_within"] = per.within - per.measured
    per["err_unknown"] = per.unknown_package - per.measured

    def stats(g):
        w, u = g.err_within.dropna(), g.err_unknown
        return pd.Series(dict(n_within=len(w), mae_within=w.abs().mean(),
                              rmse_within=np.sqrt((w ** 2).mean()), max_within=w.abs().max(),
                              mae_unknown_pkg=u.abs().mean(), max_unknown_pkg=u.abs().max()))
    summ = per.groupby(["excess_model", "pao_source"]).apply(stats, include_groups=False).reset_index()
    return summ, per
