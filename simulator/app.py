"""
Virtual TGA & Noack Volatility Simulator (simulator/app.py)
-----------------------------------------------------------
Data, curve model and predictive models all come from the repo's `src/`
package, so the app and `python run.py` always agree.

  * Training rows: 15 FT base oils + 6 formulated blends with a MEASURED TGA
    Noack (US7282134 / US7476645), from src/datasets.py. One number per oil
    identifies one curve parameter, so T_main is anchored to the measured
    Noack and the curve width is a prior taken from real raw curves.
  * Reference curves: real multi-point TGA (Mobil Jet Oil base and +1% BHT,
    Al-Bayaty mineral oil at 5 heating rates), fitted by least squares. Their
    KV100/VI are not known, so they are shown, not trained on.
  * Blends: the default engine is a mass balance (src/blending.py). The
    blend's Noack is the wt%-weighted sum of its components' Noack plus a
    DI-package excess fitted on the six patent blends. Base oils without a
    composition fall back to the KV100 power law.
  * Antioxidant (BHT) simulation from the measured base / +1% BHT jet oil
    pair (src/additives.py). Only 1 wt% is measured; other doses use an
    assumed dose response that the sidebar names.
  * Validation numbers live in analysis/results/report.txt sections 8-9.

Supersedes archive/gemini/combined_tga_training_data.csv: its patent rows
did not reproduce the measured Noack. The replacement table is written by
analysis/run.py to analysis/results/curve_training_table.csv.

Run from the repo root:  streamlit run simulator/app.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import curve_params as CP, io_tga, additives as A   # noqa: E402
from src import blending as B, datasets as D           # noqa: E402
from src.models import PowerLawKV                      # noqa: E402

JET_OIL = ROOT / "data" / "jet_oil.xlsx"
T_GRID = np.linspace(40.0, 650.0, 306)

st.set_page_config(page_title="Virtual TGA & Noack Predictor", page_icon="🔥",
                   layout="wide")


# =============================================================================
# Cached data and models
# =============================================================================
@st.cache_data
def load_reference():
    path = JET_OIL if JET_OIL.exists() else None
    curves = CP.raw_curves(path)
    return curves, CP.reference_curves(path)


@st.cache_data
def load_bht():
    path = JET_OIL if JET_OIL.exists() else None
    prof, _ = A.measured_protection(path)
    jo = None
    if path:
        from src import datasets as D
        jo = D.jet_oil(path)["bht_1pct"][["temperature_c", "mass_pct"]]
    return prof, jo


@st.cache_data
def load_training(_ref_key):
    _, ref = load_reference()
    w = CP.width_prior(ref)
    tt = CP.training_table(w)
    pl = PowerLawKV().fit(tt[tt.kind == "base_oil"][["kv100"]],
                          tt[tt.kind == "base_oil"].noack_measured)
    return tt, w, CP.beta_shift_coef(ref), pl


@st.cache_data
def load_library():
    return B.library()


@st.cache_resource
def get_ensemble(engine, exclude, w, excess_model="interaction", pao_source="datasheet"):
    tt, *_ = load_training("v2")
    train = tt[tt.sample_id != exclude] if exclude else tt
    return CP.bootstrap_ensemble(train.reset_index(drop=True), engine, w, n_boot=50,
                                 excess_model=excess_model, pao_source=pao_source)


def parse_upload(f):
    """{run_name: (DataFrame[temperature_c, mass_pct], heating_rate or None)}."""
    if f.name.lower().endswith((".xlsx", ".xls")):
        try:
            runs = io_tga.load_paired_sheet(f)
            return {k: (v[["temperature_c", "mass_pct"]].reset_index(drop=True),
                        v.attrs.get("heating_rate")) for k, v in runs.items()}
        except ValueError:
            f.seek(0)
            df = pd.read_excel(f)
    else:
        df = pd.read_csv(f)
    num = {c: io_tga._clean_numeric(df[c]) for c in df.columns}
    num = pd.DataFrame({c: s for c, s in num.items() if s.notna().sum() >= 10})
    if num.shape[1] < 2:
        raise ValueError("need at least two numeric columns (temperature, mass)")
    low = {c: str(c).strip().lower() for c in num.columns}
    t_col = next((c for c, n in low.items() if n.startswith("temp") or n == "t"),
                 num.columns[0])
    m_col = next((c for c, n in low.items() if c != t_col and
                  any(k in n for k in ("mass", "weight", "wt", "tg"))),
                 next(c for c in num.columns if c != t_col))
    out = num[[t_col, m_col]].dropna()
    out.columns = ["temperature_c", "mass_pct"]
    return {"uploaded": (out.sort_values("temperature_c").reset_index(drop=True), None)}


def fit_any(df):
    T, W = df.temperature_c.to_numpy(), df.mass_pct.to_numpy()
    return (CP.fit_full if len(T) >= 30 else CP.fit_single)(T, W)


# =============================================================================
# Sidebar: baseline
# =============================================================================
curves, ref = load_reference()
tt, W_PRIOR, BETA_COEF, PL = load_training("v2")
PL_EXP = PL.b_
LIB = load_library()
BHT_PROF, JET_BHT_RUN = load_bht()
mb_breakdown = None       # (DataFrame of contributions, MassBalance) when used


def t50(W):
    return float(np.interp(50.0, W[::-1], T_GRID[::-1]))

st.title("🔥 Virtual TGA & Noack Volatility Simulator")
st.caption("Baseline from measured data or a sourced model, then explicit what-if "
           "changes on top. Every number traces to src/datasets.py.")

band = None            # (T_main_lo, T_main_hi) of the baseline, if predicted
measured_noack = None
raw_overlay = None
kv_base = None
beta_base = CP.ANCHOR_BETA
is_ester_jet = False      # baseline is the untreated jet oil itself
main_msg = st.empty()     # main-panel slot for errors raised in the sidebar

with st.sidebar:
    st.header("1. Baseline curve")
    mode = st.radio("Source", [
        "Predict from datasheet (KV100, VI, DI %)",
        "Leave-one-out test on a measured oil",
        "Measured reference curve",
        "Upload raw TGA file (.csv / .xlsx)",
    ])
    predictive = mode.startswith(("Predict", "Leave"))
    if predictive:
        engine = st.selectbox("Model", CP.ENGINES, index=0,
                              help="Leave-one-out over 33 oils (15 base oils, 18 "
                                   "blends), Noack MAE: mass balance 1.16 (0.75 on "
                                   "blends). The power law needs KV100 (30 oils: 5.07); "
                                   "SVR and RF need KV100 and VI (24 oils: 3.78 and "
                                   "4.05 wt%). On base oils the mass balance IS the "
                                   "power law (analysis/results/report.txt sections 4b "
                                   "and 8).")
        level = st.slider("Prediction interval (%)", 50, 95, 90, 5)
        excess_model, pao_source = B.EXCESS_MODELS[0], B.PAO_SOURCES[0]
        if engine == CP.MASS_BALANCE:
            with st.expander("Mass-balance settings"):
                excess_model = st.radio(
                    "DI-package excess", B.EXCESS_MODELS, horizontal=True,
                    help="Fitted separately for each DI package. interaction: package A "
                         "(4+ blends) gets x_DI × (n0 + n1 × base-oil Noack), so its "
                         "excess grows with base-oil volatility; packages with fewer "
                         "blends get a constant. additive: a constant for every package. "
                         "Leave-one-blend-out MAE 0.65 vs 0.71 wt% (0.42 vs 0.62 on the "
                         "12 blends measured by TGA).")
                pao_source = st.radio(
                    "PAO Noack from", B.PAO_SOURCES, horizontal=True,
                    format_func={"power_law": "power law at grade KV100",
                                 "datasheet": "manufacturer datasheet"}.get,
                    help="The patents give no PAO Noack. Datasheet: Chevron Phillips "
                         "Synfluid PAO 4 cSt 13.6, PAO 8 cSt 3.8 wt% (C10 grades, 2015 "
                         "brochure); heavier grades use the power law either way.")
        eng_kw = dict(excess_model=excess_model, pao_source=pao_source)

    if mode.startswith("Predict"):
        kv_base = st.number_input("KV100 (cSt)", 1.5, 25.0, 12.54, 0.1)
        vi = st.number_input("Viscosity index", 80.0, 220.0, 172.0, 1.0)
        di = st.number_input("DI package (wt%)", 0.0, 20.0, 10.35, 0.05,
                             help="Training blends carry 10.35 (package A), 13.4 (B) "
                                  "or 11.3 wt% (C).")
        comps, pkg, vii = "", "A", 0.0
        if engine == CP.MASS_BALANCE:
            pkg_opts = list(D.DI_PACKAGES) + [B.UNKNOWN]
            pkg = st.selectbox(
                "DI package", pkg_opts, index=0,
                format_func=lambda p: (f"{p}: {D.DI_PACKAGES[p]}" if p in D.DI_PACKAGES
                                       else "Unknown / other package"),
                help="The extra loss from the DI package differs about tenfold between "
                     "the four packages in the training data. For an unknown package "
                     "the mean of the four is used: leave-one-package-out MAE 1.3 wt%, "
                     "worst 3.5.")
            vii = st.number_input("OCP viscosity-index improver (wt%)", 0.0, 20.0, 0.0,
                                  0.5, help="Only two training blends carry one (10 wt%).")
            st.markdown("**Composition** (wt% of the finished oil)")
            labels = dict(zip(LIB.key, LIB.name))
            labels["KV="] = "Other hydrocarbon base oil (give its KV100)"
            opts = list(LIB.key) + ["KV="]
            defaults = [(B.FT_8B, 78.5), ("PAO-100", 10.85), ("PAO-4", 0.0)]
            n_c = st.number_input("Base-oil components", 1, 3, 2, 1)
            parts = []
            for j in range(int(n_c)):
                c1, c2 = st.columns([3, 1.4])
                key = c1.selectbox(f"Component {j + 1}", opts,
                                   index=opts.index(defaults[j][0]),
                                   format_func=labels.get, key=f"comp{j}")
                wt = c2.number_input("wt%", 0.0, 100.0, defaults[j][1], 0.05, key=f"wt{j}")
                if key == "KV=":
                    kvc = st.number_input(f"KV100 of component {j + 1} (cSt)", 1.5, 150.0,
                                          4.0, 0.1, key=f"kv{j}")
                    key = f"KV={kvc:g}"
                if wt > 0:
                    parts.append((key, wt))
            ppd = st.number_input("Pour-point depressant (wt%, non-volatile)", 0.0, 2.0,
                                  0.3, 0.05)
            total = sum(w for _, w in parts) + di + ppd + vii
            if abs(total - 100.0) > 0.05:
                st.warning(f"Composition sums to {total:.2f} wt%, not 100.")
            if not parts:
                st.warning("No components: falling back to the KV100 power law.")
            levels = sorted(set(tt.loc[tt.di_package == pkg, "di_pct"].round(2)))
            if di > 0 and levels and min(abs(di - l) for l in levels) > 0.01:
                st.info(f"Package {pkg} was blended at {', '.join(f'{l:g}' for l in levels)}"
                        " wt% only; the excess is scaled linearly to this DI level. Only "
                        "package D has two levels, and that test cannot tell linear "
                        "from constant (report section 4b).")
            comps = B.to_str(parts)
        feats = dict(kv100=kv_base, visc_index=vi, di_pct=di, components=comps,
                     di_package=pkg, vii_pct=vii)
        lo_kv, hi_kv = tt.kv100.min(), tt.kv100.max()
        if not comps and not lo_kv <= kv_base <= hi_kv:
            st.warning(f"KV100 outside training range {lo_kv:.2f}–{hi_kv:.2f} cSt: "
                       "extrapolating.")
        mb_train = tt
        ens = get_ensemble(engine, None, W_PRIOR, **eng_kw)
    elif mode.startswith("Leave"):
        names = tt.name.tolist()
        pick = st.selectbox("Hold out", names,
                            index=int(np.flatnonzero(tt.sample_id == "10W30-FT8B-PAO100")[0]))
        row = tt[tt.name == pick].iloc[0]
        sid = row.sample_id
        st.caption(f"{row.oil_class}. Source: {row.source}.")
        feats = row[CP.FEATURES + ["components", "di_package", "vii_pct"]].to_dict()
        kv_base = float(row.kv100) if np.isfinite(row.kv100) else None
        measured_noack = float(row.noack_measured)
        mb_train = tt[tt.sample_id != sid]
        ens = get_ensemble(engine, sid, W_PRIOR, **eng_kw)
        st.info(f"Trained on {len(tt) - 1} rows without this oil.")
        if row.di_package and not (mb_train.di_package == row.di_package).any():
            st.info(f"This is the only blend with DI package {row.di_package}: held out, "
                    "the package counts as unknown.")

    if predictive:
        if not engine.startswith(("Mass", "SVR", "Random")) and feats["di_pct"] > 0:
            st.warning("The power law is fitted on base oils and under-predicts "
                       "every DI blend (~7 wt% low in leave-one-out). Use the mass "
                       "balance for blends.")
        need = ["kv100"] if engine.startswith("Power") else ["kv100", "visc_index"]
        if engine != CP.MASS_BALANCE and not np.isfinite(
                np.asarray([feats[c] for c in need], float)).all():
            label = " or ".join({"kv100": "KV100", "visc_index": "VI"}[c] for c in need
                                if not np.isfinite(float(feats[c])))
            main_msg.error(f"The patent prints no {label} for this blend, so this model "
                           "cannot predict it. Choose the mass balance (Model, in the "
                           "sidebar), which needs only the composition.")
            st.stop()
        if engine == CP.MASS_BALANCE and feats.get("components"):
            bo = mb_train[mb_train.di_pct == 0]
            pl_t = PowerLawKV().fit(bo[["kv100"]], bo.noack_measured)
            mb = B.MassBalance(excess_model, pao_source).fit(mb_train, pl_t)
            pkg_ = feats["di_package"] or "A"
            if pkg_ not in mb.packages():
                pkg_ = B.UNKNOWN
            rows_ = []
            for k_, w_ in B.parse(feats["components"]):
                n_, o_ = B.component_noack(k_, pl_t, pao_source)
                rows_.append(dict(component=dict(zip(LIB.key, LIB.name)).get(
                    k_, f"Hydrocarbon base oil, KV100 {k_[3:]} cSt"), wt_pct=w_,
                    noack_wt_pct=n_, noack_from=o_, contribution=w_ / 100 * n_))
            S_, S_base_ = B.base_sum(B.parse(feats["components"]), pl_t, pao_source)
            f_ = mb._f(pkg_, S_base_)
            rows_.append(dict(component=f"DI package {pkg_} excess (x_DI × {f_:.1f})",
                              wt_pct=feats["di_pct"], noack_wt_pct=np.nan,
                              noack_from=("mean of the fitted packages" if pkg_ == B.UNKNOWN
                                          else "fitted on training blends"),
                              contribution=feats["di_pct"] / 100 * f_))
            if feats["vii_pct"]:
                n_vii = mb._coef("VII", "n_vii") or 0.0
                rows_.append(dict(component=f"OCP VI improver (x_VII × {n_vii:.1f})",
                                  wt_pct=feats["vii_pct"], noack_wt_pct=n_vii,
                                  noack_from="fitted on 2 training blends",
                                  contribution=feats["vii_pct"] / 100 * n_vii))
            mb_breakdown = pd.DataFrame(rows_)
            st.caption(f"Fitted excess: {mb.describe()}")
        tm, _, band = CP.predict_interval(ens, feats, level)
        base_params = np.array([tm, W_PRIOR, 0.0, 45.0, 0.0])
    elif mode.startswith("Measured"):
        name = st.selectbox("Curve", list(curves))
        r = ref[ref.sample_id == name].iloc[0]
        base_params = r[CP.PARAMS].to_numpy(float)
        raw_overlay = curves[name]["df"]
        beta_base = float(curves[name]["heating_rate"] or CP.ANCHOR_BETA)
        is_ester_jet = r.material == "jet_oil" and r.bht_pct == 0
        st.caption(f"{r.fit} fit, {r.n_points} points, R² = {r.r2:.4f}. "
                   f"Source: {r.source}. KV100 not known for this oil.")
    else:
        up = st.file_uploader("TGA file", type=["csv", "xlsx", "xls"])
        if up is None:
            st.info("Upload a file. Showing the jet oil base curve meanwhile.")
            name = next(iter(curves))
            base_params = ref[ref.sample_id == name].iloc[0][CP.PARAMS].to_numpy(float)
            raw_overlay = curves[name]["df"]
            is_ester_jet = True
        else:
            try:
                runs = parse_upload(up)
            except Exception as e:      # show parser problems instead of crashing
                st.error(f"Could not read the file: {e}")
                st.stop()
            run = st.selectbox("Run", list(runs)) if len(runs) > 1 else next(iter(runs))
            raw_overlay, beta_file = runs[run]
            base_params, r2 = fit_any(raw_overlay)
            beta_base = st.number_input("Heating rate of this run (°C/min)", 1.0, 100.0,
                                        float(beta_file or 10.0), 0.1,
                                        help="Read from the Time column when present.")
            st.caption(f"Fit R² = {r2:.4f} on {len(raw_overlay)} points.")

    # =========================================================================
    st.divider()
    st.header("2. What-if changes")
    if kv_base is not None:
        kv_new = st.slider("KV100 (cSt)", 1.5, 25.0, float(kv_base), 0.1,
                           help=f"Noack scaled by (KV100 ratio)^{PL_EXP:.2f}, the "
                                "base-oil power law. Blends sit off this law.")
    else:
        kv_new = None
        st.caption("KV100 slider off: viscosity of this oil is not known.")
    beta_new = st.slider("Heating rate β (°C/min)", 2.0, 50.0, float(beta_base), 1.0,
                         help=f"T_main shifts {BETA_COEF:.1f} °C per unit ln β "
                              "(Al-Bayaty, 5 rates).")
    st.markdown("**Shape assumptions** (not learned from data)")
    f_light_pct = st.slider("Light-end / DI-carrier shoulder (%)", 0.0, 50.0,
                            float(base_params[2] * 100), 0.5)
    heavy_pct = st.slider("Heavy PAO / polymer tail (%)", 0.0, 40.0, 0.0, 1.0)
    ash_new = st.slider("Non-volatile residue (wt%)", 0.0, 25.0,
                        float(np.clip(base_params[4], 0.0, 25.0)), 0.1)

    # =========================================================================
    st.divider()
    st.header("3. Antioxidant: BHT")
    bht = 0.0
    if BHT_PROF is None:
        st.caption("data/jet_oil.xlsx not found: BHT simulation unavailable.")
    else:
        bht = st.slider("BHT dose (wt%)", 0.0, 3.0, 0.0, 0.05,
                        help="Measured at 1 wt% only (Mobil Jet Oil +1% BHT). "
                             "Other doses follow the dose model below.")
        dose_model = st.radio("Dose response (assumed)", A.DOSE_MODELS, horizontal=True,
                              help="One measured dose cannot tell these apart.")
        d_half = (st.slider("Half-saturation dose (wt%)", 0.1, 3.0, 0.5, 0.05)
                  if dose_model == "saturating" else 0.5)
        t_on_default = BHT_PROF["t_on_ester"] if is_ester_jet else A.T_ON_HYDROCARBON_C
        t_on = st.slider("BHT starts acting at (°C)", 150.0, 350.0, float(round(t_on_default)),
                         1.0, help="Below this the mass loss is treated as evaporation, "
                                   "which an antioxidant cannot slow. Full effect "
                                   f"{A.GATE_WIDTH_C:.0f} °C higher. Default 250 °C for "
                                   "hydrocarbon oils (light ends evaporate below ~250 °C, "
                                   "degradation from 275-300 °C); 194 °C for the jet oil, "
                                   "which reproduces its measured +1% run.")
        st.caption(f"Dose factor g = {A.dose_factor(bht, dose_model, d_half):.2f} × the "
                   "measured 1% shift.")


# =============================================================================
# Perturbed curve
# =============================================================================
T_b, w_b, fl_b, dTl_b, ash_b = base_params
T_mod = T_b
if kv_new is not None and abs(kv_new - kv_base) > 1e-9:
    noack_new = CP.noack_of(base_params) * (kv_new / kv_base) ** PL_EXP
    T_mod = CP.anchor_t_main(noack_new, w_b, fl_b, dTl_b, ash_b)
T_mod += BETA_COEF * np.log(beta_new / beta_base)
f_heavy = heavy_pct / 100.0
mod_params = np.array([T_mod, w_b, f_light_pct / 100.0, dTl_b, ash_new])

W_base = CP.sigmoid_tga(T_GRID, *base_params)
W_mod = CP.sigmoid_tga(T_GRID, *mod_params, f_heavy=f_heavy)
W_pre_bht = W_mod
if bht > 0:
    W_mod = A.apply_bht(T_GRID, W_mod, BHT_PROF, bht, dose_model, d_half, t_on)
dtg_base, m_base = CP.curve_metrics(T_GRID, W_base)
dtg_mod, m_mod = CP.curve_metrics(T_GRID, W_mod)

if band is not None:
    W_hi = CP.sigmoid_tga(T_GRID, band[1], *base_params[1:])   # later T_main = more mass
    W_lo = CP.sigmoid_tga(T_GRID, band[0], *base_params[1:])
    noack_band = (CP.noack_of([band[1], *base_params[1:]]),
                  CP.noack_of([band[0], *base_params[1:]]))


# =============================================================================
# KPIs and plot
# =============================================================================
k = st.columns(5 if measured_noack is not None else 4)
k[0].metric("Noack @ 250 °C (what-if)", f"{m_mod['noack_250c_pct']:.2f} wt%",
            f"{m_mod['noack_250c_pct'] - m_base['noack_250c_pct']:+.2f} vs baseline",
            delta_color="inverse")
k[1].metric("Onset (5% loss)", f"{m_mod['t_onset_c']:.1f} °C",
            f"{m_mod['t_onset_c'] - m_base['t_onset_c']:+.1f} °C")
k[2].metric("DTG peak", f"{m_mod['t_peak_c']:.1f} °C",
            f"{m_mod['t_peak_c'] - m_base['t_peak_c']:+.1f} °C")
k[3].metric("Residue at 650 °C", f"{m_mod['residue_pct']:.2f} wt%",
            f"{m_mod['residue_pct'] - m_base['residue_pct']:+.2f}", delta_color="off")
if measured_noack is not None:
    k[4].metric("Measured Noack (held out)", f"{measured_noack:.2f} wt%",
                f"prediction {m_base['noack_250c_pct'] - measured_noack:+.2f}",
                delta_color="off")
if bht > 0:
    st.caption(f"{bht:.2f} wt% BHT ({dose_model}): T50 {t50(W_pre_bht):.1f} → "
               f"{t50(W_mod):.1f} °C ({t50(W_mod) - t50(W_pre_bht):+.1f}), Noack "
               f"{100 - np.interp(CP.T_NOACK, T_GRID, W_pre_bht):.2f} → "
               f"{m_mod['noack_250c_pct']:.2f} wt%. "
               + ("Exact measured dose." if abs(bht - 1.0) < 1e-9 else
                  "Not the measured dose: depends on the assumed dose response."))
if band is not None:
    st.caption(f"Baseline Noack {m_base['noack_250c_pct']:.2f} wt%, {level}% prediction "
               f"interval {noack_band[0]:.2f}–{noack_band[1]:.2f} wt% "
               f"({engine}, 50 bootstraps + out-of-bag residuals).")

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                    subplot_titles=("TGA: weight remaining (wt%)",
                                    "DTG: −dW/dT (wt%/°C)"))
if band is not None:
    fig.add_trace(go.Scatter(
        x=np.concatenate([T_GRID, T_GRID[::-1]]), y=np.concatenate([W_hi, W_lo[::-1]]),
        fill="toself", fillcolor="rgba(31,119,180,0.18)", line=dict(width=0),
        hoverinfo="skip", name=f"{level}% prediction interval"), row=1, col=1)
if raw_overlay is not None:
    fig.add_trace(go.Scatter(x=raw_overlay.temperature_c, y=raw_overlay.mass_pct,
                             mode="markers", name="Measured points",
                             marker=dict(color="#1f77b4", size=5, opacity=0.5)),
                  row=1, col=1)
if bht > 0 and is_ester_jet and JET_BHT_RUN is not None:
    fig.add_trace(go.Scatter(x=JET_BHT_RUN.temperature_c, y=JET_BHT_RUN.mass_pct,
                             mode="markers", name="Measured +1% BHT run",
                             marker=dict(color="#7209b7", size=5, opacity=0.5)),
                  row=1, col=1)
if measured_noack is not None:
    fig.add_trace(go.Scatter(x=[CP.T_NOACK], y=[100 - measured_noack], mode="markers",
                             name=f"Measured Noack {measured_noack:.2f} wt%",
                             marker=dict(color="black", size=11, symbol="x")),
                  row=1, col=1)
fig.add_trace(go.Scatter(x=T_GRID, y=W_base, mode="lines",
                         name=f"Baseline (Noack {m_base['noack_250c_pct']:.2f}%)",
                         line=dict(color="#1f77b4", width=2.6, dash="dash")), row=1, col=1)
fig.add_trace(go.Scatter(x=T_GRID, y=W_mod, mode="lines",
                         name=(f"What-if{f' + {bht:.2f}% BHT' if bht else ''} "
                               f"(Noack {m_mod['noack_250c_pct']:.2f}%)"),
                         line=dict(color="#d95f02", width=3)), row=1, col=1)
fig.add_trace(go.Scatter(x=T_GRID, y=dtg_base, mode="lines", name="Baseline DTG",
                         line=dict(color="#1f77b4", width=2, dash="dash")), row=2, col=1)
fig.add_trace(go.Scatter(x=T_GRID, y=dtg_mod, mode="lines", name="What-if DTG",
                         line=dict(color="#d95f02", width=2.6), fill="tozeroy",
                         fillcolor="rgba(217,95,2,0.12)"), row=2, col=1)
fig.add_vline(x=CP.T_NOACK, line_width=1.5, line_dash="dot", line_color="crimson",
              annotation_text="250 °C", annotation_position="top right")
fig.update_layout(height=680, hovermode="x unified", template="plotly_white")
fig.update_yaxes(title_text="wt%", range=[-2, 103], row=1, col=1)
fig.update_yaxes(title_text="wt%/°C", row=2, col=1)
fig.update_xaxes(title_text="Temperature (°C)", row=2, col=1)
st.plotly_chart(fig, use_container_width=True)

if mb_breakdown is not None:
    with st.expander("Mass balance: where the Noack comes from", expanded=True):
        show = mb_breakdown.copy()
        for c in ("wt_pct", "noack_wt_pct", "contribution"):
            show[c] = [("–" if pd.isna(v) else f"{v:.2f}") for v in show[c]]
        st.dataframe(show, hide_index=True, use_container_width=True)
        st.caption(f"Sum {mb_breakdown.contribution.sum():.2f} wt% (one fit on the "
                   "training rows). The baseline above is the mean of 50 bootstrap "
                   "fits, so it can differ slightly. Contribution = wt fraction × "
                   "component Noack; PPD counts as non-volatile.")

with st.expander("Curve parameters and CSV download"):
    st.dataframe(pd.DataFrame(
        [[*base_params, 0.0], [*mod_params, f_heavy]],
        columns=["T_main (°C)", "w_main (°C)", "f_light", "dT_light (°C)",
                 "ash (wt%)", "f_heavy"],
        index=["Baseline", "What-if (before BHT)"]).style.format("{:.3f}"))
    if bht > 0:
        st.caption("BHT is applied to the what-if curve as a temperature shift, so it "
                   "has no sigmoid parameters of its own.")
    exp = dict(temperature_c=T_GRID, baseline_wt_pct=W_base, whatif_wt_pct=W_mod,
               baseline_dtg=dtg_base, whatif_dtg=dtg_mod)
    if band is not None:
        exp[f"baseline_lo{level}_wt_pct"], exp[f"baseline_hi{level}_wt_pct"] = W_lo, W_hi
    st.download_button("Download curves (CSV)",
                       pd.DataFrame(exp).to_csv(index=False).encode("utf-8"),
                       file_name="predicted_tga_curves.csv", mime="text/csv")

with st.expander("Training data and assumptions"):
    st.markdown(
        f"- **{len(tt)} training rows**, each with a measured TGA Noack. Curve width "
        f"w_main = {W_PRIOR:.2f} °C (median single-step width of the raw curves at "
        f"~10 °C/min); f_light = ash = 0; T_main solved to hit the measured Noack.\n"
        "- ASTM D6375 is a calibrated TGA method; treating its Noack as mass lost at "
        "250 °C on a 10 °C/min ramp is an approximation.\n"
        f"- Heating-rate shift {BETA_COEF:.1f} °C per ln β; KV100 exponent "
        f"{PL_EXP:.2f} (base oils).")
    st.dataframe(tt[["name", "oil_class", "kv100", "visc_index", "di_pct", "di_package",
                     "vii_pct", "noack_measured", "noack_method", "T_main", "components",
                     "source"]].round(3),
                 hide_index=True)
    st.markdown("**Mass-balance component library**")
    st.dataframe(LIB.round(3), hide_index=True)
    st.markdown("**Reference curves (fitted, not trained on)**")
    st.dataframe(ref[["name", "fit", "n_points", "heating_rate", "T_main",
                      "w_main", "f_light", "ash_pct", "r2", "source"]].round(4),
                 hide_index=True)
