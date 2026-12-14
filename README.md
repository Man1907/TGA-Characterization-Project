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
| WO 2005/066314 A1, Table IV (scan) | 6 finished engine oils | Noack of 0W-20 to 15W-50 oils, 3 different DI packages, 2 with an OCP VI improver |
| US 9,222,049 B2, Tables 1–2 | 6 finished engine oils + their 5 base oils | D5800 Noack; one mid-SAPS package at 10 and 12.5 wt% |
| WO 2006/019821 A2, Tables 3–5 (scan) | 1 finished engine oil (check only) | Noack 9.0 of a GTL 0W-20; confirms the package-A identity |
| US 8,658,018 B2, Tables I–III | 5 additive-free base-oil mixes (check only) | D5800 Noack of mixes and components |
| CPChem Synfluid brochure; ICONIC 600R bulletin | component Noack | PAO 4 (13.6), PAO 8 (3.8), Group II 600R (2.2 wt%), all D5800 |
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
Weighting each component's own Noack by its mass fraction leaves a positive
excess in all 18 fitted blends, and **the excess depends on the DI package**:
per unit DI it is about 2 wt% for one package and 6.5–35 for another. The
**mass-balance engine** (`src/blending.py`) fits a non-negative excess per
package (plus a term for the OCP VI improver). With the package known it
predicts held-out blends to MAE 0.42 wt% (12 blends measured by TGA) and
1.07 wt% (6 measured by the D5800 Noack evaporator); with the package unknown,
1.3 wt% (worst 3.5). Without any additive the component sum is already off
by ~5 % of the Noack, which bounds what a linear mass balance can do. One
package was blended at 10 and 12.5 wt%; proportional scaling fits it, but
so would a constant excess, within that patent's scatter.

**Whole-curve simulator.** Each oil's single Noack anchors one curve parameter;
the curve shape comes from measured curves. Leave-one-out over all 33 oils:
mass balance MAE 1.16 wt% (0.75 on the 18 blends), 90 % intervals cover 97 %
of held-out oils. The app's "Predict from datasheet" mode takes a blend
composition (any measured base oil, PAO 4–100, Group II/III oils with a
published Noack, GTL 9.8, or a base oil given by KV100), the DI package (A–D
or unknown) and the VI improver, and shows each component's contribution.

**Kinetics.** KAS 112 kJ/mol, FWO 116 kJ/mol, ±6 % over conversion. Via the
Kissinger relation this predicts a peak shift of 24–25 °C per ln(heating
rate); the curve fits give 23.8 °C.

**BHT.** 1% BHT delays the jet oil's mass loss by up to +26 °C, decaying to
+9 °C as the inhibitor is consumed; it does not evaporate. The simulator moves
that measured shift onto any curve (RMSE 0.065 wt% against the measured treated
run), only above the temperature where oils start to degrade, so it does not
change Noack. Doses other than 1% depend on an assumed dose response.

## Next data worth having

1. **TGA Noack of a DI package on its own, and of ONE base oil blended with
   the same package at two or three treat rates.** The only published case
   (US 9,222,049) changes the base oil along with the treat rate and is too
   scattered to decide the scaling. TGA Noack of a high-naphthene Group III
   oil (US 7,282,134 Comparative Examples 20–21 have none) is next.
2. **BHT at 0.25, 0.5 and 2 %**, and a hydrocarbon oil with and without BHT,
   with the purge gas recorded.
3. **Measured TGA Noack of PAO 4 and PAO 8** (only D5800 datasheet values
   exist) and of Chevron GTL Base Oil 9.8 (none published; power-law estimate
   used).
