"""
Virtual TGA & Parameter Sensitivity Simulator (Streamlit Web Application)
-------------------------------------------------------------------------
Features:
- Pre-loaded with your actual `jet_oil.xlsx` (Run 1 & Run 2), Chevron Patent
  Base Oils & Blends (US7083713 / US7476645 / WO2005066314), Al-Bayaty (2015)
  multi-heating-rate kinetics, and Rostek & Babiak (2017) 5W-30 profiles.
- Supports uploading raw TGA CSVs or Excel files (including semicolon-formatted
  files like `jet_oil.xlsx`) to automatically extract SciPy multi-sigmoid parameters.
- Trains Multi-Output Random Forest & SVR models on material features.
- Live interactive sliders for KV100, MCP%, Pour Point, Light-End / DI Carrier%,
  Heavy PAO / Polymer Tail%, Ash / Soot Residue%, and Heating Rate (beta).
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import curve_fit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score

st.set_page_config(
    page_title="Virtual TGA & Noack Predictor",
    page_icon="🔥",
    layout="wide",
)

# =============================================================================
# 1. MULTI-STAGE SIGMOID TGA PHYSICS ENGINE
# =============================================================================

def multi_sigmoid_tga(
    T, T_main, w_main, f_light, dT_light, ash_pct, f_heavy=0.0, dT_heavy=70.0
):
    """
    Evaluates Weight Remaining (wt%) across Temperature T (°C) using a bounded
    multi-stage logistic sigmoid mixture model (Light Shoulder + Main Cut + Heavy Tail).
    """
    T = np.asarray(T, dtype=float)
    T_light = T_main - dT_light
    T_heavy = T_main + dT_heavy
    w_light = np.maximum(9.0, 0.75 * w_main)
    w_heavy = np.maximum(14.0, 1.25 * w_main)

    z_main = np.clip((T - T_main) / w_main, -60.0, 60.0)
    z_light = np.clip((T - T_light) / w_light, -60.0, 60.0)
    z_heavy = np.clip((T - T_heavy) / w_heavy, -60.0, 60.0)

    alpha_main = 1.0 / (1.0 + np.exp(-z_main))
    alpha_light = 1.0 / (1.0 + np.exp(-z_light))
    alpha_heavy = 1.0 / (1.0 + np.exp(-z_heavy))

    # Normalize volatile component shares
    f_light = np.clip(f_light, 0.0, 0.60)
    f_heavy = np.clip(f_heavy, 0.0, 1.0 - f_light)
    f_main = np.maximum(0.0, 1.0 - f_light - f_heavy)

    alpha_total = f_light * alpha_light + f_main * alpha_main + f_heavy * alpha_heavy
    weight_remaining = ash_pct + (100.0 - ash_pct) * (1.0 - alpha_total)
    return weight_remaining


def fit_five_param_sigmoid(T_raw, W_raw):
    """Fits the 5 core sigmoid parameters [T_main, w_main, f_light, dT_light, ash_pct] to raw TGA data."""
    ash_guess = float(np.clip(np.min(W_raw), 0.0, 35.0))
    mid_idx = int(np.argmin(np.abs(W_raw - 50.0)))
    T_main_guess = float(np.clip(T_raw[mid_idx], 160.0, 480.0))

    p0 = [T_main_guess, 16.0, 0.08, 60.0, ash_guess]
    lower = [120.0, 4.0, 0.00, 15.0, 0.0]
    upper = [550.0, 55.0, 0.48, 130.0, 80.0]

    def _fit_func(T, T_main, w_main, f_light, dT_light, ash_pct):
        return multi_sigmoid_tga(T, T_main, w_main, f_light, dT_light, ash_pct)

    popt, _ = curve_fit(_fit_func, T_raw, W_raw, p0=p0, bounds=(lower, upper), maxfev=12000)
    r2 = r2_score(W_raw, _fit_func(T_raw, *popt))
    return popt, r2


def compute_curve_metrics(T_grid, W_curve):
    """Calculates DTG (-dW/dT) and key thermal metrics (Noack @ 250°C, T_onset, T_peak, Ash)."""
    dtg = -np.gradient(W_curve, T_grid)
    wt_250 = float(np.interp(250.0, T_grid, W_curve))
    noack_loss = 100.0 - wt_250

    idx_onset = np.where(W_curve <= 95.0)[0]
    t_onset = float(T_grid[idx_onset[0]]) if len(idx_onset) > 0 else float(T_grid[-1])
    t_peak = float(T_grid[np.argmax(dtg)])
    ash_res = float(W_curve[-1])

    return dtg, {
        "Noack_250C_pct": noack_loss,
        "T_onset_C": t_onset,
        "T_peak_C": t_peak,
        "Ash_pct": ash_res,
    }


# =============================================================================
# 2. BUILT-IN TRAINING DATASET (FROM YOUR UPLOADED PATENT & PAPER FILES)
# =============================================================================

FEATURE_COLS = [
    "KV100",
    "VI",
    "Paraffins_pct",
    "Monocyclo_pct",
    "MCP_pct",
    "Pour_Point",
    "DI_Light_pct",
    "Heating_Rate",
]
PARAM_COLS = ["T_main", "w_main", "f_light", "dT_light", "ash_pct"]

@st.cache_data
def build_reference_training_dataframe():
    """
    Combines the 15 Chevron FT Base Oils (US7083713), Chevron Formulated Blends
    (US7476645 / WO2005066314), Al-Bayaty (2015) multi-rate runs, Rostek (2017)
    5W-30, and your `jet_oil.xlsx` runs into a unified training & preset table.
    """
    # 1. Chevron US7083713 Base Oils + Comparative Examples 20 & 21
    rows = [
        # sample_id, KV100, VI, Paraffins, Monocyclo, MCP, PourPt, DI_Light, Beta, T_main, w_main, f_light, dT_light, ash
        ("US7083713_Ex1 (2.98 cSt FT)", 2.981, 127, 89.2, 10.8, 0.0, -27, 0.0, 10.0, 237.5, 16.5, 0.01, 45.0, 0.0),
        ("US7083713_Ex2 (2.60 cSt FT)", 2.598, 124, 91.1,  8.9, 0.0, -32, 0.0, 10.0, 225.5, 16.0, 0.01, 45.0, 0.0),
        ("US7083713_Ex4 (4.10 cSt FT)", 4.104, 145, 88.4, 11.6, 0.0, -20, 0.0, 10.0, 266.8, 17.5, 0.01, 45.0, 0.0),
        ("US7083713_Ex6 (4.42 cSt FT)", 4.415, 147, 89.1, 10.9, 0.0, -12, 0.0, 10.0, 273.5, 17.6, 0.01, 45.0, 0.0),
        ("US7083713_Ex7 (4.52 cSt FT)", 4.524, 149, 89.4, 10.4, 0.2, -17, 0.0, 10.0, 270.2, 17.8, 0.01, 45.0, 0.0),
        ("US7083713_Ex8 (6.26 cSt FT)", 6.260, 158, 77.0, 22.6, 0.4, -12, 0.0, 10.0, 305.5, 18.2, 0.01, 45.0, 0.0),
        ("US7083713_CompEx9 (6.97 cSt FT)", 6.972, 153, 71.4, 26.4, 2.2, -41, 0.0, 10.0, 291.0, 19.5, 0.02, 45.0, 0.0),
        ("US7083713_Ex10 (6.30 cSt FT)", 6.297, 153, 82.5, 17.5, 0.0, -23, 0.0, 10.0, 302.0, 18.4, 0.01, 45.0, 0.0),
        ("US7083713_Ex11 (6.30 cSt FT)", 6.295, 154, 76.8, 22.1, 1.1, -14, 0.0, 10.0, 299.5, 18.5, 0.01, 45.0, 0.0),
        ("US7083713_Ex12 (7.18 cSt FT)", 7.182, 159, 71.3, 27.1, 1.6, -27, 0.0, 10.0, 294.2, 19.2, 0.02, 45.0, 0.0),
        ("US7083713_CompEx13 (7.02 cSt FT)", 7.023, 155, 69.0, 28.4, 2.6, -33, 0.0, 10.0, 292.0, 19.6, 0.02, 45.0, 0.0),
        ("US7083713_Ex14 (7.47 cSt FT)", 7.468, 170, 81.4, 18.6, 0.0,  -9, 0.0, 10.0, 296.8, 18.8, 0.01, 45.0, 0.0),
        ("US7083713_Ex15 (7.95 cSt FT)", 7.953, 165, 87.2, 12.6, 0.2, -12, 0.0, 10.0, 305.0, 18.6, 0.01, 45.0, 0.0),
        ("US7083713_Ex16 (9.68 cSt FT)", 9.679, 168, 84.4, 14.7, 0.9,  +1, 0.0, 10.0, 326.5, 18.5, 0.01, 45.0, 0.0),
        ("US7083713_CompEx20 (Group III 31.8% MCP)", 4.180, 130, 24.6, 43.6, 31.8, -18, 0.0, 10.0, 250.5, 20.2, 0.03, 45.0, 0.0),
        ("US7083713_CompEx21 (Group III 24.0% MCP)", 6.970, 137, 24.8, 51.2, 24.0, -18, 0.0, 10.0, 282.0, 20.0, 0.02, 45.0, 0.0),
        # 2. Formulated Blends (US7476645 & WO2005066314)
        ("US7476645_0W20_Blend (FT4A + PAO40 + 10.35% DI)", 7.093, 170, 85.0, 14.8, 0.2, -39, 10.35, 10.0, 296.0, 19.5, 0.13, 52.0, 0.85),
        ("US7476645_10W30_Blend (FT8B + PAO100 + 10.35% DI)", 12.54, 172, 86.0, 13.8, 0.2, -33, 10.35, 10.0, 338.0, 20.5, 0.08, 55.0, 0.85),
        ("WO2005066314_Ex6_0W20 (86.3% FT + 13.4% DI)", 6.366, 165, 88.0, 11.8, 0.2, -43, 13.40, 10.0, 288.0, 19.0, 0.14, 50.0, 1.05),
        ("Rostek_2017_Fresh_5W30 (Castrol EDGE 10 K/min)", 11.80, 168, 78.0, 20.0, 2.0, -39, 12.50, 10.0, 328.4, 19.8, 0.12, 58.0, 2.35),
        # 3. Al-Bayaty (2015) Table 1 Multi-Heating-Rate Mineral Lubricant Runs
        ("AlBayaty_2015_PureOil (5 °C/min)",  8.50, 115, 65.0, 25.0, 10.0, -18, 2.0,  5.0, 323.5, 19.2, 0.04, 48.0, 0.08),
        ("AlBayaty_2015_PureOil (10 °C/min)", 8.50, 115, 65.0, 25.0, 10.0, -18, 2.0, 10.0, 334.0, 20.4, 0.04, 48.0, 0.08),
        ("AlBayaty_2015_PureOil (20 °C/min)", 8.50, 115, 65.0, 25.0, 10.0, -18, 2.0, 20.0, 345.5, 21.5, 0.04, 48.0, 0.08),
        ("AlBayaty_2015_PureOil (30 °C/min)", 8.50, 115, 65.0, 25.0, 10.0, -18, 2.0, 30.0, 355.0, 22.3, 0.04, 48.0, 0.08),
        ("AlBayaty_2015_PureOil (40 °C/min)", 8.50, 115, 65.0, 25.0, 10.0, -18, 2.0, 40.0, 378.5, 24.0, 0.04, 48.0, 0.08),
        # 4. Your Uploaded jet_oil.xlsx Runs (Exact SciPy fitted parameters)
        ("jet_oil.xlsx_Run1 (Uploaded Turbine/Jet Oil)", 14.50, 135, 75.0, 22.0, 3.0, -45, 11.5, 9.92, 407.48, 15.27, 0.1151, 92.26, 0.00),
        ("jet_oil.xlsx_Run2 (Uploaded Turbine/Jet Oil)", 16.00, 138, 76.0, 21.5, 2.5, -42, 12.2, 9.90, 422.56, 12.36, 0.1217, 81.19, 0.00),
        # 5. Additional Fuel & Powder Reference Presets
        ("Fuel_Preset: Jet-A1 / Kerosene Cut", 1.45, 110, 82.0, 16.0, 2.0, -50, 5.0, 10.0, 178.0, 14.0, 0.08, 35.0, 0.00),
        ("Powder_Preset: PTFE / Polymer Powder", 18.0, 150, 95.0,  5.0, 0.0,   0, 2.0, 10.0, 465.0, 13.5, 0.03, 95.0, 0.50),
    ]
    cols = ["sample_id"] + FEATURE_COLS + PARAM_COLS
    return pd.DataFrame(rows, columns=cols)


@st.cache_data
def load_local_jet_oil_excel():
    """Loads `jet_oil.xlsx` from disk if present so raw experimental points can be overlaid."""
    if not os.path.exists("jet_oil.xlsx"):
        return {}
    raw_df = pd.read_excel("jet_oil.xlsx", sheet_name="Sheet1", skiprows=[1])
    run1 = pd.DataFrame({
        "Temp_C": pd.to_numeric(raw_df["Temp./°C"], errors="coerce"),
        "Mass_pct": pd.to_numeric(raw_df["Mass"].astype(str).str.replace(";", ""), errors="coerce"),
    }).dropna()
    run2 = pd.DataFrame({
        "Temp_C": pd.to_numeric(raw_df["Temp..1"], errors="coerce"),
        "Mass_pct": pd.to_numeric(raw_df["Mass.1"], errors="coerce"),
    }).dropna()
    return {
        "jet_oil.xlsx_Run1 (Uploaded Turbine/Jet Oil)": run1,
        "jet_oil.xlsx_Run2 (Uploaded Turbine/Jet Oil)": run2,
    }


def parse_uploaded_tga_file(uploaded_file):
    """
    Parses any user-uploaded CSV or Excel TGA file (including multi-column or
    semicolon-delimited formats like `jet_oil.xlsx`) into clean (Temp_C, Mass_pct) series.
    """
    name = uploaded_file.name.lower()
    if name.endswith((".xlsx", ".xls")):
        xls = pd.ExcelFile(uploaded_file)
        df = pd.read_excel(uploaded_file, sheet_name=xls.sheet_names[0])
    else:
        df = pd.read_csv(uploaded_file)

    # Clean semicolons and coerce numeric columns
    cleaned_cols = {}
    for col in df.columns:
        s = pd.to_numeric(df[col].astype(str).str.replace(";", "").str.strip(), errors="coerce")
        if s.notna().sum() >= 10:
            cleaned_cols[col] = s

    clean_df = pd.DataFrame(cleaned_cols).dropna(how="all")
    temp_candidates = [c for c in clean_df.columns if "temp" in str(c).lower() or "t" in str(c).lower()]
    mass_candidates = [c for c in clean_df.columns if any(k in str(c).lower() for k in ["mass", "weight", "wt", "tg", "%"])]

    t_col = temp_candidates[0] if temp_candidates else clean_df.columns[0]
    m_col = mass_candidates[0] if mass_candidates else clean_df.columns[min(1, len(clean_df.columns) - 1)]

    paired = clean_df[[t_col, m_col]].dropna()
    paired.columns = ["Temp_C", "Mass_pct"]
    return paired.sort_values("Temp_C").reset_index(drop=True)


# =============================================================================
# 3. HYBRID ML + PHYSICS PERTURBATION ENGINE
# =============================================================================

@st.cache_resource
def train_hybrid_models(df):
    rf_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", MultiOutputRegressor(RandomForestRegressor(n_estimators=250, random_state=42))),
    ])
    svr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", MultiOutputRegressor(SVR(kernel="rbf", C=35.0, epsilon=0.05))),
    ])
    X = df[FEATURE_COLS]
    Y = df[PARAM_COLS]
    rf_pipe.fit(X, Y)
    svr_pipe.fit(X, Y)
    return {"SVR (RBF Kernel)": svr_pipe, "Random Forest": rf_pipe}


# =============================================================================
# 4. STREAMLIT UI & LIVE INTERACTIVE CONTROLS
# =============================================================================

st.title("🔥 Virtual TGA & Parameter Sensitivity Simulator")
st.caption(
    "Hybrid SciPy Sigmoid Extraction + Scikit-Learn ML Predictor for Lubricating Oils, Fuels, and Powders"
)

ref_df = build_reference_training_dataframe()
local_raw_runs = load_local_jet_oil_excel()
models = train_hybrid_models(ref_df)

# --- Sidebar: Model & Data Upload ---
with st.sidebar:
    st.header("1. Baseline & Model Settings")
    model_choice = st.selectbox("Select ML Regression Engine", list(models.keys()))
    active_model = models[model_choice]

    prediction_mode = st.radio(
        "Baseline Source",
        ["Exact Fitted / Preset Baseline", "ML Predicted from Features", "Upload Custom TGA CSV/XLSX"],
        index=0,
    )

    uploaded_raw_df = None
    if prediction_mode == "Upload Custom TGA CSV/XLSX":
        up_file = st.file_uploader("Upload Raw TGA File (.csv, .xlsx)", type=["csv", "xlsx", "xls"])
        if up_file is not None:
            uploaded_raw_df = parse_uploaded_tga_file(up_file)
            st.success(f"Loaded {len(uploaded_raw_df)} TGA temperature points from `{up_file.name}`!")

    selected_sample = st.selectbox(
        "Select Material Baseline Preset",
        ref_df["sample_id"].tolist(),
        index=ref_df["sample_id"].tolist().index("jet_oil.xlsx_Run1 (Uploaded Turbine/Jet Oil)"),
    )
    base_row = ref_df[ref_df["sample_id"] == selected_sample].iloc[0]

    st.divider()
    st.header("2. Live 'What-If' Sliders")
    st.caption("Drag any slider to perturb the material relative to the locked Baseline Curve:")

    kv100_val = st.slider(
        "KV100 Viscosity / MW Proxy (cSt)",
        min_value=1.0, max_value=20.0, value=float(base_row["KV100"]), step=0.1,
        help="Primary Clausius-Clapeyron horizontal shifter. Higher KV100 shifts the TGA curve right."
    )
    mcp_val = st.slider(
        "Multicycloparaffins — MCP (%)",
        min_value=0.0, max_value=35.0, value=float(base_row["MCP_pct"]), step=0.5,
        help="Fused naphthenic rings. At fixed KV100, higher MCP% shifts the TGA knee left, raising Noack volatility."
    )
    pp_val = st.slider(
        "Pour Point (°C)",
        min_value=-60.0, max_value=10.0, value=float(base_row["Pour_Point"]), step=1.0,
        help="Proxy for hydroisomerization/dewaxing branching. Lower pour points slightly broaden and left-shift the early toe."
    )
    di_light_val = st.slider(
        "Light-End / DI Carrier Skew (%)",
        min_value=0.0, max_value=35.0, value=float(base_row["DI_Light_pct"]), step=0.5,
        help="Volatile dumbbell-blend base stock, DI diluent oil, or trapped solvent/moisture shoulder."
    )
    heavy_pao_val = st.slider(
        "Heavy PAO / Polymeric PPD Tail (%)",
        min_value=0.0, max_value=30.0, value=0.0, step=1.0,
        help="Adds a high-temperature polymeric degradation step (+70 °C above T_main)."
    )
    ash_val = st.slider(
        "Non-Volatile Ash / Soot Plateau (wt%)",
        min_value=0.0, max_value=25.0, value=float(base_row["ash_pct"]), step=0.1,
        help="Metallic detergent/ZDDP ash, carbon soot (ASTM D5967), or inorganic catalyst support residue."
    )
    beta_val = st.slider(
        "Heating Rate β (°C/min)",
        min_value=2.0, max_value=50.0, value=float(base_row["Heating_Rate"]), step=1.0,
        help="Isoconversional furnace ramp rate. Faster heating shifts the entire curve to higher temperatures."
    )

# =============================================================================
# 5. COMPUTE BASELINE & PERTURBED CURVES
# =============================================================================

T_grid = np.linspace(40.0, 650.0, 306)  # 2 °C resolution

if prediction_mode == "Upload Custom TGA CSV/XLSX" and uploaded_raw_df is not None:
    base_params, fit_r2 = fit_five_param_sigmoid(
        uploaded_raw_df["Temp_C"].values, uploaded_raw_df["Mass_pct"].values
    )
    raw_overlay_df = uploaded_raw_df
elif prediction_mode == "ML Predicted from Features":
    X_input = pd.DataFrame([base_row[FEATURE_COLS]])
    base_params = active_model.predict(X_input)[0]
    raw_overlay_df = local_raw_runs.get(selected_sample, None)
else:
    base_params = base_row[PARAM_COLS].values.astype(float)
    raw_overlay_df = local_raw_runs.get(selected_sample, None)

# Unpack baseline 5 sigmoid parameters
T_main_b, w_main_b, f_light_b, dT_light_b, ash_b = base_params

# Calculate feature deltas from the baseline preset
d_kv100 = kv100_val - float(base_row["KV100"])
d_mcp = mcp_val - float(base_row["MCP_pct"])
d_pp = pp_val - float(base_row["Pour_Point"])
d_di = di_light_val - float(base_row["DI_Light_pct"])
ratio_beta = beta_val / max(float(base_row["Heating_Rate"]), 0.5)

# Physics-informed parameter perturbation
T_main_mod = (
    T_main_b
    + 16.5 * d_kv100
    - 0.58 * d_mcp
    + 0.14 * d_pp
    + 11.2 * np.log(ratio_beta)
)
w_main_mod = np.clip(
    w_main_b + 0.08 * d_mcp - 0.06 * d_pp + 1.4 * np.log(ratio_beta),
    5.0, 50.0
)
f_light_mod = np.clip(f_light_b + 0.011 * d_di, 0.0, 0.55)
f_heavy_mod = np.clip(heavy_pao_val / 100.0, 0.0, 0.40)
ash_mod = float(np.clip(ash_val, 0.0, 80.0))

# Evaluate Baseline and Perturbed Curves
W_base = multi_sigmoid_tga(T_grid, T_main_b, w_main_b, f_light_b, dT_light_b, ash_b)
W_mod = multi_sigmoid_tga(
    T_grid, T_main_mod, w_main_mod, f_light_mod, dT_light_b, ash_mod, f_heavy=f_heavy_mod
)

dtg_base, m_base = compute_curve_metrics(T_grid, W_base)
dtg_mod, m_mod = compute_curve_metrics(T_grid, W_mod)

# =============================================================================
# 6. KPI METRIC CARDS & INTERACTIVE PLOTLY DUAL-PANEL GRAPH
# =============================================================================

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "ASTM D6375 Noack Loss @ 250 °C",
    f"{m_mod['Noack_250C_pct']:.2f} wt%",
    f"{m_mod['Noack_250C_pct'] - m_base['Noack_250C_pct']:+.2f} wt% vs Baseline",
    delta_color="inverse",
)
k2.metric(
    "Onset Temp T_onset (5% Loss)",
    f"{m_mod['T_onset_C']:.1f} °C",
    f"{m_mod['T_onset_C'] - m_base['T_onset_C']:+.1f} °C",
)
k3.metric(
    "DTG Peak Temp T_peak",
    f"{m_mod['T_peak_C']:.1f} °C",
    f"{m_mod['T_peak_C'] - m_base['T_peak_C']:+.1f} °C",
)
k4.metric(
    "Final Ash / Soot Residue",
    f"{m_mod['Ash_pct']:.2f} wt%",
    f"{m_mod['Ash_pct'] - m_base['Ash_pct']:+.2f} wt%",
    delta_color="off",
)

fig = make_subplots(
    rows=2, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    subplot_titles=(
        "TGA Curve: Weight Remaining (wt%) vs. Temperature (°C)",
        "Derivative TGA (DTG): Evaporation Rate (-dW/dT, wt%/°C) vs. Temperature (°C)",
    ),
)

# Optional raw experimental scatter overlay
if raw_overlay_df is not None:
    fig.add_trace(
        go.Scatter(
            x=raw_overlay_df["Temp_C"],
            y=raw_overlay_df["Mass_pct"],
            mode="markers",
            name="Raw Experimental Points",
            marker=dict(color="#1f77b4", size=6, opacity=0.55),
        ),
        row=1, col=1,
    )

# Baseline TGA & Perturbed TGA
fig.add_trace(
    go.Scatter(
        x=T_grid, y=W_base,
        mode="lines",
        name=f"Locked Baseline (Noack={m_base['Noack_250C_pct']:.1f}%)",
        line=dict(color="#333333", width=2.5, dash="dash"),
    ),
    row=1, col=1,
)
fig.add_trace(
    go.Scatter(
        x=T_grid, y=W_mod,
        mode="lines",
        name=f"Perturbed 'What-If' (Noack={m_mod['Noack_250C_pct']:.1f}%)",
        line=dict(color="#d95f02", width=3.2),
        fill="tonexty",
        fillcolor="rgba(217, 95, 2, 0.12)",
    ),
    row=1, col=1,
)

# Baseline DTG & Perturbed DTG
fig.add_trace(
    go.Scatter(
        x=T_grid, y=dtg_base,
        mode="lines",
        name="Baseline DTG (-dW/dT)",
        line=dict(color="#333333", width=2.0, dash="dash"),
    ),
    row=2, col=1,
)
fig.add_trace(
    go.Scatter(
        x=T_grid, y=dtg_mod,
        mode="lines",
        name="Perturbed DTG (-dW/dT)",
        line=dict(color="#e7298a", width=2.8),
        fill="tozeroy",
        fillcolor="rgba(231, 41, 138, 0.12)",
    ),
    row=2, col=1,
)

# 250 °C Noack Reference Line on both subplots
fig.add_vline(
    x=250.0, line_width=2, line_dash="dot", line_color="#1f78b4",
    annotation_text="250 °C Noack Cutoff", annotation_position="top right",
)

fig.update_layout(height=680, hovermode="x unified", template="plotly_white")
fig.update_yaxes(title_text="Weight Remaining (wt%)", range=[-2, 103], row=1, col=1)
fig.update_yaxes(title_text="DTG Rate (wt%/°C)", row=2, col=1)
fig.update_xaxes(title_text="Temperature (°C)", row=2, col=1)

st.plotly_chart(fig, use_container_width=True)

# Export & Parameter Inspection Table
with st.expander("📊 View Extracted Sigmoid Parameters & Download Predicted TGA CSV"):
    param_comp = pd.DataFrame(
        [
            [T_main_b, w_main_b, f_light_b, dT_light_b, 0.0, ash_b],
            [T_main_mod, w_main_mod, f_light_mod, dT_light_b, f_heavy_mod, ash_mod],
        ],
        columns=["T_main (°C)", "w_main (°C)", "f_light", "dT_light (°C)", "f_heavy (PAO/PPD)", "Ash (wt%)"],
        index=["Baseline Curve", "Perturbed What-If Curve"],
    )
    st.dataframe(param_comp.style.format("{:.3f}"))

    export_df = pd.DataFrame({
        "Temperature_C": T_grid,
        "Baseline_Weight_pct": W_base,
        "Perturbed_Weight_pct": W_mod,
        "Baseline_DTG_pct_per_C": dtg_base,
        "Perturbed_DTG_pct_per_C": dtg_mod,
    })
    st.download_button(
        "⬇️ Download Predicted TGA & DTG Curves (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="predicted_tga_curves.csv",
        mime="text/csv",
    )