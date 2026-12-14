"""Sigmoid TGA curve model, raw-curve fits, and the curve-parameter training table.

Every curve here is W(T) from a bounded mixture of logistic steps:

    W(T) = ash + (100 - ash) * (1 - [f_light*s_light + f_main*s_main + f_heavy*s_heavy])

Two kinds of rows come out of this module, and they must not be confused:

raw_fit         a measured multi-point curve (jet oil, Al-Bayaty Table 1) fitted
                by least squares. Shape is real; KV100/VI are NOT known for
                these oils, so they are reference curves, not training rows.

noack_anchored  a patent oil with one measured number, TGA Noack (ASTM D6375).
                One point identifies one parameter. w_main is fixed to a prior
                taken from the raw fits, f_light = ash = 0, and T_main is solved
                so the curve passes exactly through the measured Noack.

Caveat on the anchor: D6375 is a calibrated TGA procedure, not a plain
10 C/min ramp read at 250 C. Treating its Noack as "mass lost at 250 C on a
10 C/min ramp" is an approximation, and T_main for anchored rows means
"the ramp T_main that would reproduce the measured Noack".
"""
import numpy as np, pandas as pd
from scipy.optimize import brentq, curve_fit
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from . import datasets as D, blending as B
from .models import PowerLawKV

T_NOACK = 250.0
ANCHOR_BETA = 10.0           # heating rate assumed for anchored rows, C/min
PARAMS = ["T_main", "w_main", "f_light", "dT_light", "ash_pct"]
FEATURES = ["kv100", "visc_index", "di_pct"]


# ----------------------------------------------------------------- curve model
def sigmoid_tga(T, T_main, w_main, f_light, dT_light, ash_pct,
                f_heavy=0.0, dT_heavy=70.0):
    """Weight remaining (wt%) at temperature T (C)."""
    T = np.asarray(T, dtype=float)
    w_light = np.maximum(9.0, 0.75 * w_main)
    w_heavy = np.maximum(14.0, 1.25 * w_main)
    s = lambda x0, w: 1.0 / (1.0 + np.exp(-np.clip((T - x0) / w, -60.0, 60.0)))
    f_light = np.clip(f_light, 0.0, 0.60)
    f_heavy = np.clip(f_heavy, 0.0, 1.0 - f_light)
    f_main = np.maximum(0.0, 1.0 - f_light - f_heavy)
    alpha = (f_light * s(T_main - dT_light, w_light) + f_main * s(T_main, w_main)
             + f_heavy * s(T_main + dT_heavy, w_heavy))
    return ash_pct + (100.0 - ash_pct) * (1.0 - alpha)


def noack_of(params, **shape):
    """Mass lost at 250 C for a parameter vector."""
    return 100.0 - float(sigmoid_tga(T_NOACK, *params, **shape))


def curve_metrics(T, W):
    """DTG (-dW/dT, wt%/C) and scalar readouts of a curve."""
    T, W = np.asarray(T, float), np.asarray(W, float)
    dtg = -np.gradient(W, T)
    below = np.flatnonzero(W <= 95.0)
    return dtg, dict(
        noack_250c_pct=100.0 - float(np.interp(T_NOACK, T, W)),
        t_onset_c=float(T[below[0]]) if len(below) else float(T[-1]),
        t_peak_c=float(T[np.argmax(dtg)]),
        residue_pct=float(W[-1]),
    )


# ------------------------------------------------------------------- fitting
def _r2(y, f):
    y, f = np.asarray(y, float), np.asarray(f, float)
    return 1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2)


def fit_full(T, W):
    """Five-parameter least-squares fit. Needs a dense curve."""
    T, W = np.asarray(T, float), np.asarray(W, float)
    ash0 = float(np.clip(np.min(W), 0.0, 35.0))
    Tm0 = float(np.clip(T[np.argmin(np.abs(W - 50.0))], 160.0, 480.0))
    p, _ = curve_fit(lambda t, *q: sigmoid_tga(t, *q), T, W,
                     p0=[Tm0, 16.0, 0.08, 60.0, ash0],
                     bounds=([120, 4, 0, 15, 0], [550, 55, 0.48, 130, 80]),
                     maxfev=20000)
    return p, _r2(W, sigmoid_tga(T, *p))


def fit_single(T, W):
    """Single step, no shoulder, no residue: fits T_main and w_main only.
    Used for sparse curves and for the width prior of anchored rows."""
    T, W = np.asarray(T, float), np.asarray(W, float)
    Tm0 = float(T[np.argmin(np.abs(W - 50.0))])
    (Tm, w), _ = curve_fit(lambda t, a, b: sigmoid_tga(t, a, b, 0.0, 45.0, 0.0),
                           T, W, p0=[Tm0, 20.0], bounds=([100, 3], [600, 80]))
    p = np.array([Tm, w, 0.0, 45.0, 0.0])
    return p, _r2(W, sigmoid_tga(T, *p))


def raw_curves(jet_oil_path=None):
    """{name: dict(df[temperature_c, mass_pct], heating_rate, source, material,
    bht_pct)}. Names are readable; `material` groups runs of the same oil."""
    out = {}
    jo = D.jet_oil(jet_oil_path)
    if jo:
        for key, label, bht in (("base", D.JET_OIL_NAME, 0.0),
                                ("bht_1pct", D.JET_OIL_NAME + " + 1% BHT", 1.0)):
            df = jo[key][["temperature_c", "mass_pct"]].reset_index(drop=True)
            out[label] = dict(df=df, heating_rate=jo[key].attrs.get("heating_rate"),
                              source="data/jet_oil.xlsx", material="jet_oil",
                              bht_pct=bht)
    kt = D.kinetics_table()
    for beta, g in kt.groupby("heating_rate"):
        df = pd.DataFrame({"temperature_c": g.temperature_k - 273.15,
                           "mass_pct": 100.0 * (1.0 - g.conversion)}
                          ).sort_values("temperature_c").reset_index(drop=True)
        out[f"{D.ALBAYATY_NAME}, {beta:g} C/min"] = dict(
            df=df, heating_rate=float(beta), source="Al-Bayaty 2015, Table 1",
            material="albayaty_mineral", bht_pct=0.0)
    return out


def reference_curves(jet_oil_path=None):
    """Fitted parameters for every raw curve. Dense curves get the full
    five-parameter fit; every curve also gets the single-step fit, which is
    what the width prior is taken from."""
    rows = []
    for name, rc in raw_curves(jet_oil_path).items():
        T, W = rc["df"].temperature_c.to_numpy(), rc["df"].mass_pct.to_numpy()
        ps, r2s = fit_single(T, W)
        if len(T) >= 30:
            p, r2 = fit_full(T, W); kind = "full"
        else:
            p, r2 = ps, r2s; kind = "single"
        rows.append(dict(sample_id=name, name=name, material=rc["material"],
                         bht_pct=rc["bht_pct"], source=rc["source"], curve_origin="raw_fit",
                         fit=kind, n_points=len(T), heating_rate=rc["heating_rate"],
                         **dict(zip(PARAMS, p)), r2=r2,
                         w_single=ps[1], r2_single=r2s,
                         noack_250c_pct=noack_of(p)))
    return pd.DataFrame(rows)


def width_prior(ref=None):
    """Median single-step width of the raw curves run near 10 C/min."""
    ref = reference_curves() if ref is None else ref
    near = ref[(ref.heating_rate - ANCHOR_BETA).abs() <= 1.0]
    return float(near.w_single.median())


def beta_shift_coef(ref=None):
    """dT_main / d ln(beta) from the five Al-Bayaty heating rates (C)."""
    ref = reference_curves() if ref is None else ref
    ab = ref[ref.material == "albayaty_mineral"]
    return float(np.polyfit(np.log(ab.heating_rate), ab.T_main, 1)[0])


# ------------------------------------------------------------------ anchoring
def anchor_t_main(noack, w_main, f_light=0.0, dT_light=45.0, ash_pct=0.0,
                  f_heavy=0.0, lo=0.0, hi=900.0):
    """T_main such that the curve loses exactly `noack` wt% by 250 C.
    Mass remaining at 250 C rises monotonically with T_main, so a bracketed
    root always exists for 0 < noack < 100 - ash."""
    top = 100.0 - ash_pct
    if not np.isfinite(noack):
        return np.nan
    noack = float(np.clip(noack, 1e-6, top - 1e-6))
    g = lambda Tm: noack_of([Tm, w_main, f_light, dT_light, ash_pct],
                            f_heavy=f_heavy) - noack
    return brentq(g, lo, hi, xtol=1e-6)


def _ref_base(sid):
    if sid.startswith("US7476645"):
        return "US 7,476,645 B2, Table VI"
    n = sid.split("-Ex")[1].rstrip("c")
    return f"US 7,282,134 B2 / US 7,083,713 B2, Example {n}"


def training_table(w_main=None):
    """One row per oil with a measured TGA Noack: 15 base oils + 12 blends
    (US7476645 Tables VII-IX, WO2005066314 Table IV).

    Rows without a measured target (Comparative Examples 20/21, Rostek, fuel
    and powder presets, WO2005066314 Example 7) are deliberately absent.
    Three WO blends have no printed KV100/VI; the feature-based engines skip
    them, the mass balance (which needs only composition) uses them.
    """
    w_main = width_prior() if w_main is None else w_main
    oils = D.base_oils(with_noack_only=True)
    bl = B.blend_rows()
    rows = [dict(sample_id=r.sample_id, name=r.name, oil_class=r.oil_class,
                 source=_ref_base(r.sample_id), kind="base_oil",
                 kv100=r.kv100, visc_index=r.visc_index, di_pct=0.0,
                 di_package="", vii_pct=0.0, components="",
                 noack_method="ASTM D6375 (TGA)",
                 noack_measured=r.noack_wt_pct) for r in oils.itertuples()]
    # Composition is used only by the mass-balance engine. Empty for base
    # oils: a base oil "made of itself" would hand the engine its own target.
    rows += [dict(sample_id=r.sample_id, name=r.name, oil_class=r.oil_class,
                  source=r.source, kind="blend",
                  kv100=r.kv100, visc_index=r.visc_index, di_pct=r.di_pct,
                  di_package=r.di_package, vii_pct=r.vii_pct, components=r.components,
                  noack_method=r.noack_method,
                  noack_measured=r.noack_measured) for r in bl.itertuples()]
    df = pd.DataFrame(rows)
    df["curve_origin"] = "noack_anchored"
    df["heating_rate"] = ANCHOR_BETA
    df["T_main"] = [anchor_t_main(n, w_main) for n in df.noack_measured]
    df["w_main"], df["f_light"], df["dT_light"], df["ash_pct"] = w_main, 0.0, 45.0, 0.0
    df["noack_implied"] = [noack_of(p) for p in df[PARAMS].to_numpy()]
    return df


# ----------------------------------------------------------- predictive models
MASS_BALANCE = "Mass balance (components)"
ENGINES = (MASS_BALANCE, "Power law (KV100)", "SVR (RBF)", "Random Forest")


def _engine(name, seed=0):
    if name == "SVR (RBF)":
        return Pipeline([("s", StandardScaler()),
                         ("r", SVR(kernel="rbf", C=50.0, epsilon=1.0, gamma="scale"))])
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=80, max_depth=6,
                                     min_samples_leaf=2, random_state=seed)
    raise ValueError(name)


def _components(X):
    c = X["components"] if "components" in X else pd.Series("", index=X.index)
    return c.fillna("").astype(str)


def _kind(X):
    """'blend' for rows with an additive package or a composition, else 'base'."""
    X = pd.DataFrame(X)
    return np.where((X.di_pct.to_numpy(float) > 0) | (_components(X).str.len() > 0).to_numpy(),
                    "blend", "base")


class TMainModel:
    """Predicts T_main of the anchored shape.

    The power law and the mass balance work in Noack space (their natural
    form) and convert to T_main through the anchor; SVR and RF regress T_main
    on FEATURES directly.

    Mass balance: base oils (no composition) go through the power law; a row
    with a composition is the component sum plus the DI excess, both fitted
    inside this model (src/blending.py). The power law used for unmeasured
    components is the one fitted here, so its bootstrap spread carries over.
    """
    def __init__(self, engine, w_main, seed=0, excess_model="interaction",
                 pao_source="datasheet"):
        self.engine, self.w_main, self.seed = engine, w_main, seed
        self.excess_model, self.pao_source = excess_model, pao_source

    def fit(self, df):
        if self.engine in ("Power law (KV100)", MASS_BALANCE):
            # The law describes base oils; DI blends sit off it (report sec. 4),
            # so it is fitted on base oils only and is biased low on blends.
            bo = df[df.di_pct == 0]
            self.m_ = PowerLawKV().fit(bo[["kv100"]], bo.noack_measured)
            if self.engine == MASS_BALANCE:
                self.mb_ = B.MassBalance(self.excess_model, self.pao_source).fit(
                    df.assign(components=_components(df)), self.m_)
        else:
            ok = np.isfinite(df[FEATURES].to_numpy(float)).all(axis=1)
            self.m_ = clone(_engine(self.engine, self.seed)).fit(
                df[FEATURES].to_numpy(float)[ok], df.T_main.to_numpy(float)[ok])
        return self

    def predict_noack(self, X):
        """Noack (wt%) for the Noack-space engines. NaN where not predictable."""
        X = pd.DataFrame(X)
        n = self.m_.predict(X[["kv100"]].astype(float)).astype(float)
        if self.engine == MASS_BALANCE:
            comps = _components(X).to_numpy()
            pkg = X["di_package"].fillna("A").astype(str).to_numpy() if "di_package" in X \
                else np.full(len(X), "A")
            vii = X["vii_pct"].fillna(0.0).to_numpy(float) if "vii_pct" in X \
                else np.zeros(len(X))
            for i, c in enumerate(comps):
                if c:
                    n[i] = self.mb_.predict(c, float(X.di_pct.iloc[i]), pkg[i] or "A", vii[i])
        return n

    def predict(self, X):
        X = pd.DataFrame(X)
        if self.engine in ("Power law (KV100)", MASS_BALANCE):
            return np.array([anchor_t_main(float(np.clip(n, 1e-3, 99.9)) if np.isfinite(n)
                                           else np.nan, self.w_main)
                             for n in self.predict_noack(X)])
        F = X[FEATURES].to_numpy(float)
        out = np.full(len(X), np.nan)
        ok = np.isfinite(F).all(axis=1)
        if ok.any():
            out[ok] = self.m_.predict(F[ok])
        return out


def bootstrap_ensemble(df, engine, w_main, n_boot=50, seed=200, **engine_kw):
    """Bootstrap models plus out-of-bag residuals in T_main space.

    Parameter spread alone ignores the scatter of individual oils around any
    model, so a band from it would be far too narrow. Adding a residual drawn
    from the out-of-bag pool turns it into a prediction interval. Residuals
    are pooled separately for base oils and blends: their errors differ by a
    factor of several, and one pool would mis-size both bands.

    The resampling is stratified: base oils and blends are each resampled
    with replacement to their own count. Unstratified, every blend added to
    the training set would thin out the base oils in a typical resample and
    make the base-oil power law noisier, though blends never enter its fit.
    """
    rng = np.random.default_rng(seed)
    models, resid = [], {"base": [], "blend": []}
    n = len(df)
    kind = _kind(df)
    strata = [np.flatnonzero(kind == k) for k in ("base", "blend")]
    strata = [s for s in strata if len(s)]
    for b in range(n_boot):
        idx = np.concatenate([s[rng.integers(0, len(s), len(s))] for s in strata])
        oob = np.setdiff1d(np.arange(n), idx)
        m = TMainModel(engine, w_main, seed=b, **engine_kw).fit(df.iloc[idx])
        models.append(m)
        if len(oob):
            o = df.iloc[oob]
            r = o.T_main.to_numpy() - m.predict(o)
            for k in resid:
                resid[k].extend(r[(kind[oob] == k) & np.isfinite(r)])
    resid = {k: np.asarray(v) for k, v in resid.items()}
    return dict(models=models, resid=resid, w_main=w_main, engine=engine)


def predict_interval(ens, features, level=90.0, seed=0):
    """Point T_main (mean of bootstrap models) and T_main draws for the band.

    features: mapping with FEATURES and, for the mass balance, 'components'.
    """
    X = pd.DataFrame([dict(features)])
    pts = np.array([m.predict(X)[0] for m in ens["models"]])
    if not np.isfinite(pts).any():
        return np.nan, pts, (np.nan, np.nan)
    pts = pts[np.isfinite(pts)]
    rng = np.random.default_rng(seed)
    draws = np.repeat(pts, 20)
    pool = ens["resid"][_kind(X)[0]]
    if len(pool) == 0:
        pool = np.concatenate(list(ens["resid"].values()))
    if len(pool):
        draws = draws + rng.choice(pool, len(draws))
    a = (100.0 - level) / 2.0
    return float(pts.mean()), draws, (float(np.percentile(draws, a)),
                                      float(np.percentile(draws, 100 - a)))
