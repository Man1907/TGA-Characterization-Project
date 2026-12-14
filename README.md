# Lubricant TGA prediction

Predict the thermogravimetric (TGA) curve and Noack volatility of lubricant
base oils and finished engine oils, and simulate the effect of an antioxidant
(BHT), from small, fully sourced datasets.

Two parts share one library:

- **Simulator** (`simulator/app.py`): an interactive Streamlit app.
- **Analysis** (`analysis/run.py`): the reproducible pipeline that writes every
  number and figure behind the app and the paper.

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python analysis/run.py           # numbers + figures, ~2 min
.venv\Scripts\streamlit run simulator/app.py   # simulator
```

The full model description, mathematics and chemistry, written for the paper,
is in [docs/model_report.md](docs/model_report.md). The technical questions
answered before the blend mass-balance engine was built (model equations,
BHT dose behaviour, the experiment plan, literature) are in
[docs/technical_qa.md](docs/technical_qa.md).

## Layout

```
simulator/
  app.py                Streamlit simulator (imports src/)
analysis/
  run.py                single entry point for all results
  results/              report.txt and CSV tables (generated)
  figures/              figures 1-7 (generated)
src/                    shared library
  datasets.py           all data, readable names, every row traced to its source
  curve_params.py       sigmoid curve model, raw-curve fits, Noack anchoring, ensembles
  additives.py          BHT simulation from the measured base / +1% BHT pair
  blending.py           blend mass balance: component Noack sum + DI-package excess
  models.py             power-law baseline, ridge, GPR, gradient boosting
  evaluate.py           leave-one-out validation
  curves.py             smoothing, DTG, scalar extraction, protection curve
  kinetics.py           KAS and FWO isoconversional analysis
  io_tga.py             vendor file readers (paired-run Excel)
  figures.py            all plots
data/
  jet_oil.xlsx          Mobil Jet Oil, untreated and +1% BHT
  ionic_liquids/        10 raw TGA curves of ionic liquids, not used yet
docs/
  model_report.md       report for the manuscript
  technical_qa.md       pre-mass-balance technical Q&A and step assessment
archive/                superseded files kept for reference, not used
```

## Data

| Source | Rows | What |
|---|---|---|
| US 7,282,134 B2 / US 7,083,713 B2 | 21 GTL base oils (15 with Noack) | TGA Noack (ASTM D6375), KV100, VI, FIMS composition, pour, cloud |
| US 7,476,645 B2, Tables VI–IX | 1 GTL base oil + 6 finished engine oils | Noack of 0W-20, 5W-30, 10W-30 oils with known blend ratios |
| Al-Bayaty 2015, Table 1 | 45 points | conversion vs temperature at 5 heating rates, mineral engine oil |
| Mobil Jet Oil (supplied) | 2 curves | untreated and +1% BHT, ~10 °C/min |

Oils are shown by common name ("GTL base oil 4.1 cSt", "10W-30 synthetic
engine oil: GTL 8 + PAO 100 (Mobil SHF-1003)"); the patent example number is
kept as `sample_id` and `source`. FT-4B and FT-8B in US 7,476,645 are Examples
6 and 15 of US 7,282,134 and are not double-counted.

## Main results

**GTL base oils: viscosity alone predicts volatility.**
Noack = 586 × KV100^(−2.65); leave-one-out MAE 1.51 wt%, R² 0.981 on 15 oils.
No composition-based ML model beats it.

**Finished oils break that law** (every blend under-predicted, mean −7.16 wt%).
Weighting each component's own Noack by its mass fraction explains 59–85 %
of each blend's Noack; the rest is a consistently positive 1.0–3.6 wt% that
grows with base-oil volatility. The **mass-balance engine** (`src/blending.py`)
adds a non-negative DI-package excess, x_DI × (2.9 + 2.48 × base-oil Noack),
and predicts held-out blends to MAE 0.56 wt% (leave-one-blend-out; SVR 3.87,
power law 7.13). All six blends carry 10.35 wt% DI, so other treat rates
are extrapolation.

**Whole-curve simulator.** Each oil's single Noack anchors one curve parameter;
the curve shape comes from measured curves. Leave-one-out over all 21 oils:
mass balance MAE 1.28 wt%, 90 % intervals cover 95 % of held-out oils. The
app's "Predict from datasheet" mode takes a blend composition (any measured
base oil, PAO 4–100, or a base oil given by KV100) and shows each
component's contribution.

**Kinetics.** KAS 112 kJ/mol, FWO 116 kJ/mol, ±6 % over conversion. Via the
Kissinger relation this predicts a peak shift of 24–25 °C per ln(heating
rate); the curve fits give 23.8 °C.

**BHT.** 1% BHT delays the jet oil's mass loss by up to +26 °C, decaying to
+9 °C as the inhibitor is consumed; it does not evaporate. The simulator moves
that measured shift onto any curve (RMSE 0.065 wt% against the measured treated
run), only above the temperature where oils start to degrade, so it does not
change Noack. Doses other than 1% depend on an assumed dose response.

## Next data worth having

1. **TGA Noack of the DI package, of one blend at a second DI treat rate,
   and of a high-naphthene Group III oil** (US 7,282,134 Comparative
   Examples 20–21 have no Noack). The first two split the mass-balance
   excess into its constant and volatility-proportional parts.
2. **BHT at 0.25, 0.5 and 2 %**, and a hydrocarbon oil with and without BHT,
   with the purge gas recorded.
3. **WO 2005/066314 A1** (finished lubricants): the available PDF is a scan
   without a text layer, so it still needs manual extraction.
