# Demo guide: TGA and Noack volatility model

A briefing for the project review. It covers what the model does today, how
accurate each part is, what is still missing, and the smallest set of new TGA
runs that would close the gaps.

All numbers come from `analysis/results/report.txt` (section numbers given as
§n) or from the checks listed in "How these numbers were obtained" at the end.
The full derivations are in `docs/model_report.md`.

---

## 1. The short version

| Question | Answer |
|---|---|
| Does the model need new TGA runs to work? | **No.** It runs today on 15 base oils and 18 finished oils from four patents. |
| Does it need runs to be *trusted* for the full curve and for BHT? | **Yes.** No oil with a known Noack has ever been run by TGA in this project, so the curve shape away from 250 °C and BHT doses other than 1 % are untested. |
| How many runs? | **4.** A base oil with a known Noack, jet oil + 2 % BHT, a commercial engine oil, and the base oil + 1 % BHT. With only 2, do the first two. More is not worth paying for until these results are in. |
| How accurate is the Noack prediction? | Base oils: ±1.5 wt% on average. Finished oils with known composition and DI package: ±0.4 wt% (TGA data). Package unknown: ±1.3 wt%. |
| How accurate is the rest of the curve? | Only as good as the assumed curve width. For an unmeasured oil, T50 and the DTG peak could be off by **10–30 °C**. This is the largest open error, and the runs below target it. |
| Are we within 95 %? | **Only for finished oils with a known package** (score 97/100). Finished oils score 86–97; base oils 64 by % error but 98 by variance explained; precision of the prediction band is about 55. Scorecard in 4.4. |

---

## 2. Suggested demo flow (about 15 minutes)

Start the app from `C:\TGA_Char` (where the virtual environment lives) with
`.venv\Scripts\streamlit run TGA-Characterization-Project\simulator\app.py`.

1. **The data (1 min).** README "Data" table: every number traces to a
   patent, datasheet or paper, and nothing is invented. Mention that the
   original training file was rebuilt because its curve parameters did not
   reproduce the measured Noack values.
2. **A real curve (2 min).** Sidebar → *Measured reference curve* → Mobil
   Jet Oil. Show the raw points on the fitted curve (R² 0.9995). Move the
   heating-rate slider: the curve shifts 23.8 °C per unit ln β, a value the
   kinetics predict independently (24.1–24.9 °C).
3. **Base oils (2 min).** *Leave-one-out test* → any "GTL base oil". The
   prediction comes from viscosity alone (Noack = 586 × KV100^−2.65). Point
   out that machine learning on composition did *worse* (§2).
4. **Finished oils (3 min).** Hold out the *10W-30 synthetic engine oil*
   (measured 3.65 wt%):
   - with the mass balance the prediction is about 2.9 wt%;
   - open "where the Noack comes from" to show each component's share plus
     the DI-package excess;
   - open *Compare with another model* → *SVR (RBF)*: a grey dotted curve
     predicts about 9.9 wt%. Viscosity cannot represent a light base oil
     thickened by a heavy PAO. Hold out a US 9,222,049 blend and SVR cannot
     predict at all (the patent prints no VI); the mass balance still can.
   - the nameplate above the plot always names the oil, the mode, the
     measured Noack and any what-if changes.
5. **Design a blend (2 min).** *Predict from datasheet*:
   - pick components and a DI package;
   - switch the package to *Unknown* and watch the interval widen. The excess
     differs about tenfold between commercial packages (§4b).
6. **BHT (3 min).** *Measured reference curve* → Mobil Jet Oil → BHT 1 %:
   - this reproduces the measured +1 % run (RMSE 0.065 wt%);
   - set 2 % and switch the dose response between *saturating* and *linear*.
     The curves separate by 14–20 °C, and that gap is what the new runs would
     settle.
7. **Close (2 min).** Section 4 (accuracy) and section 6 (run plan) below.

---

## 3. What has been built, and what each part adds to the analysis

| # | Feature | What it does | Why it matters for the analysis | Where |
|---|---|---|---|---|
| 1 | **Sourced dataset** | 15 GTL base oils with TGA Noack; 18 finished oils with full composition; 5 additive-free base-oil mixes; jet oil ± 1 % BHT curves; mineral oil at 5 heating rates | Every prediction can be traced and checked; the earlier file had parameters that did not reproduce its own Noack values | `src/datasets.py` |
| 2 | **Curve model** | 3-step logistic TGA curve (light shoulder, main step, heavy tail) plus residue | One equation covers base oils, finished oils and the jet oil; fits real curves with R² 0.996–0.9995 | `src/curve_params.py` |
| 3 | **Noack anchoring** | Solves the curve position so that the mass lost at 250 °C equals the measured Noack | Turns a single number per oil into a full curve; exact to 10⁻⁷ wt% | `anchor_t_main` |
| 4 | **Viscosity law** | Noack = 586 × KV100^−2.65 for GTL base oils | Predicts base-oil Noack from one datasheet value; beats every ML model tried | `src/models.py`, report §2–3 |
| 5 | **Mass balance** | Blend Noack = Σ(wt fraction × component Noack) + DI-package excess + VI-improver term | The only method that works on finished oils (R² 0.98 vs < 0 for the others); shows *where* the volatility comes from | `src/blending.py`, §4b |
| 6 | **Per-package excess** | Fits the extra loss separately for each of 4 DI packages; an unknown package uses their mean | Revealed that the excess varies about tenfold between packages, a finding in itself | §4b |
| 7 | **Component library** | Measured or datasheet Noack for GTL oils, PAO 4–100, Group I/II/III oils | Lets a user build a blend from real components; manufacturer data replaced distributor data | app "Composition" |
| 8 | **Prediction intervals** | 50 bootstrap models plus out-of-bag errors, kept separate for base oils and blends | Every prediction carries an honest range. 97 % of held-out oils fall inside the 90 % band | §8 |
| 9 | **Kinetics** | Isoconversional activation energy (KAS, FWO) and the Kissinger peak shift | Explains the heating-rate dependence physically (Ea 112–116 kJ/mol) and validates the β slider | `src/kinetics.py`, §6 |
| 10 | **BHT simulation** | Transfers the measured 1 % BHT protection onto any curve, above the temperature where oils start to degrade | Shows that BHT delays degradation (up to +26 °C) and does not change Noack | `src/additives.py`, §7, §9 |
| 11 | **Leave-one-out mode** | Hides one measured oil, retrains, and predicts it | Lets the audience see the error live, not just read it | app sidebar |
| 12 | **File upload** | Reads a raw TGA export (CSV/XLSX), fits it, and overlays it | New lab runs can be checked against the model immediately | app sidebar |
| 13 | **Validation suite** | Leave-one-out, leave-one-package-out, additive-free check, treat-rate test, misprint sensitivity | Each accuracy number below comes from a test the model did not train on | `analysis/run.py` |
| 14 | **Reports** | Technical report, Q&A, this guide | Reproducible write-up; every claim is linked to a section of `report.txt` | `docs/` |
| 15 | **One prediction model, others for comparison** | The mass balance is the only prediction model; the power law, SVR and random forest draw an optional grey comparison curve | One answer instead of four, while the demo can still show why the others fail | sidebar → *Compare with another model* |
| 16 | **Oil nameplate** | Bordered header above the results: oil name, mode, class, measured Noack and method, recipe, source, active what-if changes | Always clear which oil and which scenario is on screen | above the plot |

---

## 4. How accurate is it? An exact breakdown

Two kinds of error are kept apart below:

- **Model accuracy:** how far a prediction lands from a measurement it was
  not trained on.
- **Measurement precision:** how far two measurements of the same oil can
  differ. No model can be more accurate than the data it learns from.

### 4.1 Model accuracy, part by part

| What is predicted | How it was tested | Average error | Worst case | Valid for | Not valid for |
|---|---|---|---|---|---|
| Noack of a **GTL base oil** from KV100 | Leave-one-out, 15 oils | **1.51 wt%** (R² 0.981) | 3.46 wt% | GTL / Fischer–Tropsch oils, KV100 2.6–9.7 cSt | Group I/II mineral oils (1.4–3.5× too low); Group III ±20 % |
| Noack of a **finished oil**, package known | Leave-one-out within package, 12 TGA blends | **0.42 wt%** | 1.72 wt% | The 4 packages in the data, at their tested treat rates | Treat rates far from those tested |
| Same, Noack-evaporator data | 6 blends (ASTM D5800) | 1.07 wt% | 2.24 wt% | Package D | — |
| Noack of a finished oil, **package unknown** | Leave-one-package-out, 17 blends | **1.3 wt%** | 3.5 wt% | Any passenger-car package | — |
| Whole pipeline (app) | Leave-one-out, 33 oils | **1.16 wt%** | — | All the above | — |
| 90 % prediction interval | Fraction of held-out oils inside it | 97 % (target 90 %) | — | Noack at 250 °C | The rest of the curve (see 4.2) |
| **Noack at 250 °C** of the drawn curve | Built in | Exact (10⁻⁷ wt%) | — | Any anchored oil | Not a test, by construction |
| **Shape of a measured curve** | Least-squares fit | R² 0.996–0.9995 | 2.9 wt% locally (jet oil) | Jet oil, mineral oil | — |
| **T50 and DTG peak** of an *unmeasured* oil | Not tested; sensitivity only | **−10 to +30 °C** around the value shown | — | — | Whole curve away from 250 °C |
| Onset (5 % loss) of an unmeasured oil | Sensitivity only | ±2–11 °C | — | — | — |
| **Heating-rate shift** | Kinetics vs curve fits | 23.8 vs 24.1–24.9 °C per ln β (within 4 %) | — | One mineral oil | Other oil classes (untested) |
| **BHT at 1 %**, jet oil | Reproduces the run it was built from | 0.065 wt% RMSE | 0.22 wt% | Self-consistency only | — |
| **BHT at other doses** | Not tested | The two dose models differ by 4–6 °C at 0.5 % and 14–20 °C at 2 % (T50 and T90) | — | — | Any dose other than 1 % |
| **BHT in a hydrocarbon oil** | Not tested | — | — | — | All hydrocarbon oils |

How to read this when presenting:

- The **Noack predictions are tested and solid** inside their range: about
  ±1.5 wt% for a base oil and ±0.4 wt% for a finished oil of known recipe.
  These come from published measurements and would barely improve with one
  or two more TGA runs.
- The **error is absolute, not relative.** A 1.5 wt% error is 10 % of a
  15 wt% oil but 150 % of a 1 wt% oil. The mean relative error on base oils
  is 34 %, driven by the least volatile oils.
- The **full curve is the weak point.** It is pinned exactly at 250 °C, but
  its steepness comes from a width of 20.3 °C taken from just three measured
  curves. The jet oil with BHT has 17.1 °C and the mineral oil 29.1 °C. At a
  fixed Noack of 10 wt%, that range moves T50 from 288 to 314 °C.
- The **shaded band in the app understates this.** It reflects only the
  uncertainty in the curve's position, not in its width. It is right at
  250 °C and too narrow for T50 and the peak.
- **BHT beyond 1 % is a model choice, not a result.** The 1 % match is exact
  because it is built from that run.

### 4.2 Why the curve width matters so much

Same Noack, three widths (10 °C/min, calculated from the model):

| Noack | Width 17.1 °C (jet oil + BHT) | Width 20.3 °C (current prior = jet oil) | Width 29.1 °C (mineral oil) |
|---|---|---|---|
| 3 wt% | T50 310 °C | T50 321 °C | T50 351 °C |
| 10 wt% | 288 | 295 | 314 |
| 15 wt% | 280 | 285 | 300 |

A single measured curve of a hydrocarbon oil with a known Noack replaces
this guess with a measurement. That is why it is run 1 in the plan.

### 4.3 Measurement precision: the floor under every number

- **Patent data:** within US 9,222,049, blends of the same package scatter by
  about ±1 wt% (Noack evaporator). Two nominally identical GTL 4 oils in that
  patent read 14 and 15 wt%.
- **Mixing:** five base-oil mixtures *without additives* miss their own
  component sum by 1.1 wt% on average (about 5 % of the Noack). No linear
  mass balance can beat this.
- **TGA repeatability:** the literature figure is ±2 °C on the peak
  temperature for engine oils (Rostek & Babiak 2017). The official D6375
  repeatability and reproducibility limits should be taken from the standard
  itself; they could not be read here. Ask the lab for its own repeat data on
  its Noack reference oil, which gives this instrument's repeatability.
- **Two Noack methods** (TGA, ASTM D6375; Noack evaporator, ASTM D5800) are
  treated as the same quantity. D6375 is calibrated against the Noack test,
  but each method has its own scatter.

So, roughly: **base oils are near their floor** (1.5 wt% model error against
roughly 1 wt% data scatter), and **finished oils with a known package are at
it**.

### 4.4 Scorecard on a 1–100 scale

Score = 100 minus the median error as a % of the measured value. Every
number comes from oils held out of training (`curve_model_loo.csv` and
`blend_mass_balance_loo.csv`, interaction model, datasheet PAO values).

**Overall the model is not within 95 % on everything.** One part reaches it:
Noack of a finished oil whose DI package is known.

**Accuracy (how close a prediction is to the measured value):**

| What is predicted | Score | Detail |
|---|---|---|
| Noack, finished oil, package known | **97** | Median error 3 %; 61 % of blends within 5 %, 83 % within 10 % (17 blends) |
| Noack, finished oil, app pipeline | **94** | Median error 6 %; every blend within ±2 wt% (18 blends) |
| Noack, finished oil, package unknown | **86** | Median error 14 %; 44 % within 10 % (18 blends) |
| Noack, base oil | **64** by % error; **98** by variance explained (R² 0.98) | Average error 1.6 wt%; 73 % of oils within ±2 wt% (15 oils) |
| Curve shape away from 250 °C | not scored | Never tested against a measured curve; sensitivity 10–30 °C |
| BHT at doses other than 1 % | not scored | Never measured |

Base-oil scores are low in % terms because the error is roughly constant in
wt%, not in %. Several base oils have a Noack of only 1–2 wt%, so a 0.5 wt%
miss counts as 25–50 %. On the 30–50 wt% oils the same model is within a few
percent.

**Precision (how tight the predictions are):**

| What | Score | Detail |
|---|---|---|
| Model 90 % prediction band | **about 55** | Median width 6.2 wt% (±3.1), about ±45 % of a typical value. Deliberately conservative: 97 % of held-out oils fall inside it against a 90 % target |
| TGA instrument, peak temperature | **about 99** | ±2 °C at about 300 °C (literature repeatability) |
| Patent Noack data | **about 90** | Same-package blends scatter by about ±1 wt% around 10 wt% |

The model is **more accurate than it is precise**: predictions usually land
close, but the range it can promise is still wide. The width comes mostly from
having 33 oils and from the DI-package effect.

**How to state it:** "On oils held out of training, Noack is predicted to
1.2 wt% on average (R² 0.98). Finished oils with a known additive package are
within 3 % median error, and 97 % of held-out oils fall inside the 90 %
prediction band. The full curve shape and BHT doses other than 1 % are not
yet tested; that is what the 4 TGA runs are for." A single "X % accurate"
figure would hide the differences between these cases.

**What raises the scores:**

- The 4 TGA runs make the curve and BHT rows scoreable at all.
- More published finished-oil data tightens the band and lifts the
  unknown-package score.
- A separate viscosity law for mineral oils helps base oils outside GTL.

---

## 5. What is still missing

| Missing feature | Effect today | Needs lab runs? |
|---|---|---|
| Measured curve width for hydrocarbon oils | T50 and peak off by up to 30 °C | **Yes** (runs 1, 3) |
| Light-end shoulder of finished oils (DI diluent oil) | Fixed at zero; manual slider only | **Yes** (run 3) |
| BHT dose response | Saturating or linear is an assumption | **Yes** (run 2) |
| BHT in hydrocarbon oils; the 250 °C onset | Assumed from the literature | **Yes** (run 4) |
| Heating-rate shift for a second oil | From one oil with varying sample mass | Low priority: agrees with the kinetics to 4 % |
| DI treat-rate scaling | The one published test cannot decide it | **Yes** (later phase; needs a package sample) |
| Band that includes curve-width uncertainty | Band too narrow away from 250 °C | No: desk work, once runs 1 and 3 give a measured spread |
| Viscosity law for Group I/II/III oils | GTL law is 1.4–3.5× low on mineral oils | No: desk work from datasheets (7 points in hand) |
| Feed new lab runs back into training | Uploaded runs are compared, not learned from | No: software |
| Ester base oils (like the jet oil) in the mass balance | Not covered | Data first |
| Other antioxidants (aminic, ZDDP) | Not modelled | Lab work, later phase |

---

## 6. TGA runs: how many, which, and why

### 6.1 The number: 4 runs

The existing jet oil runs were done in the same lab, so no repeat is needed
to check that the instrument matches. Ask the lab for those runs' settings
(purge gas, flow, pan, sample mass) and use the same ones.

**Ask for these 4 runs.** Each one tests something the model currently
assumes:

| Run | Sample | Question it answers | What it fixes in the model |
|---|---|---|---|
| 1 | A hydrocarbon base oil **with a datasheet Noack** (PAO 4 cSt or a Group III 4 cSt; Noack about 13–15 %) | Does the mass lost by 250 °C on a 10 °C/min ramp match the datasheet Noack? How steep is the real curve? | Tests the core assumption that Noack can be read off a ramp. Replaces the guessed 20.3 °C width, the largest error in the curve |
| 2 | Jet oil + **2 %** BHT | Does protection keep growing with dose, or level off? | Picks between the two BHT dose models, which differ by 14–20 °C here, well above the ±2 °C repeatability. Compared directly with the existing 0 % and 1 % runs |
| 3 | A commercial synthetic engine oil (0W-20 or 5W-30) **with a datasheet Noack** | What does a finished oil's curve look like, including any early loss from the additive carrier oil? | Gives a measured width and light shoulder for finished oils, and tests the whole prediction pipeline on a real product |
| 4 | Run 1's oil + **1 %** BHT | Does BHT behave the same in a hydrocarbon oil as in the ester jet oil, and from what temperature? | Checks the transfer of the jet oil's BHT effect to other oils and the 250 °C start temperature |

If only 2 runs are possible, do runs 1 and 2. If 3 are possible, add run 3.

Runs are **not** needed to improve the base-oil or blend Noack predictions:
those rest on 33 published oils, and one more data point barely moves them.

### 6.2 Left out on purpose

| Run | Why it is not on the list |
|---|---|
| Repeat of the jet oil | Same lab and instrument as the existing data |
| Jet oil + 0.5 % BHT | The two dose models differ by only 4–6 °C at 0.5 %, too close to run-to-run scatter to decide anything. Run 2 decides it |
| Duplicate of any run | Ask the lab for its own repeat data on its Noack reference oil instead |
| Extra heating rates | The heating-rate shift already agrees with the kinetics to within 4 % |
| DI package alone, and in a base oil at 5 and 10 % | Only possible if a package sample can be obtained (usually from an additive company, perhaps through the professor). It would settle the treat-rate question; keep it as a later phase |

### 6.3 Protocol to send to the lab

Same for every run. **First ask the lab for the settings of the existing jet
oil runs** (about 10 °C/min) and use those wherever they differ from below,
so run 2 can be compared directly with them:

| Setting | Value | Why |
|---|---|---|
| Heating | 30 → 600 °C at **10 °C/min** | Matches the existing data and the model's anchor rate |
| Purge gas | **Air**, 50–100 mL/min, the same for every run, and **recorded** (or whatever the jet oil runs used) | The Noack test sweeps air over the oil, and BHT acts against oxidation. The gas of the existing runs is unrecorded; that is limitation 4 in the report |
| Sample mass | 10 ± 0.5 mg | Mass changes thermal lag; the mineral-oil data varied 1.8-fold |
| Pan | Same type and material every run (open platinum or alumina) | Pan type changes evaporation rate |
| Blank / buoyancy | Ask whether the lab applies a current blank correction; if not, one empty-pan run per session | Removes the apparent mass drift from gas buoyancy |
| Export | Time, temperature, mass (%) as CSV or XLSX | Loads directly into the app's upload mode |

Practical savings:

- Ask whether the lab charges per sample or per hour. At 10 °C/min a run to
  600 °C takes about an hour, plus cooling.
- Ask for all 4 in one session.
- Blending BHT into the oils can be done on campus beforehand.
  Only the TGA runs need the external instrument.

---

## 7. Improving accuracy and precision later

**Without new runs (desk work):**

1. A separate viscosity law for mineral oils (Group I/II/III), built from
   published datasheets. The data already in hand show the GTL law is
   1.4–3.5× too low for them.
2. Always use a component's measured Noack when one exists. The power law is
   the fallback.
3. Mine more patents and datasheets for blends with the *same* package at
   *different* treat rates. That is the single most valuable published data
   type still missing.
4. Widen the app's band to include curve-width uncertainty. This is better
   done after runs 1 and 3 measure the real spread.
5. Let uploaded runs join the training data, so each new run improves the
   model automatically.

**With the runs above:**

6. Replace the width prior with measured widths per oil class (runs 1 and 3).
   This is the largest single gain: T50 uncertainty drops from up to 30 °C
   to roughly the run-to-run scatter.
7. Calibrate BHT dose response and onset temperature (runs 2 and 4).
8. Quantify the instrument's repeatability from the lab's own reference-oil
   records. Every later claim can then be stated against a measured floor.

**For precision in every future run:**

- Fixed sample mass, same pan, same gas and flow, recorded in a log.
- Temperature calibration checked (Curie point or melting standard) before
  each session.
- Duplicate any run whose result decides a model choice. That applies to
  run 2, which picks the dose model, if its result lands between the two models.

---

## 8. Questions the professor may ask

- **Why not just use machine learning?** It was tried. On 15 base oils every
  ML model lost to the one-parameter viscosity law (§2). On finished oils,
  SVR and random forest have negative R²: they cannot see composition.
- **Why not a neural network or KNN?** Both were tested leave-one-out on the
  15 base oils (December 2026, not yet in `report.txt`):

  | Model | MAE (wt%) | R² | Worst miss (wt%) |
  |---|---|---|---|
  | Power law (2 numbers) | **1.51** | **0.981** | 3.5 |
  | KNN, k = 3 | 2.5–3.0 | 0.74–0.78 | 23 |
  | Neural network, 8 hidden units | 3.3–3.4 | 0.79–0.87 | 11–20 |
  | SVR | 2.8 | 0.83 | 18 |

  - Too little data: the smallest network has 65 parameters for 15 oils, and
    its error moved from 3.0 to 4.9 wt% with the random seed alone.
  - KNN and random forests cannot predict outside the range they were
    trained on: the 23 wt% miss is the most volatile oil (49 wt%).
  - The physics is known: volatility follows molecular size, which follows
    viscosity, one smooth curve with two constants.
  - A finished oil is a recipe of any number of components. These models need
    one fixed list of numbers per oil, which loses the lightest component,
    the one that sets the volatility.
  - Honest caveat: trained only on oils below 7 cSt, KNN predicted the five
    heavier oils better than the power law (MAE 0.99 vs 1.61 wt%), because
    they all sit at 3–5 wt%. It still predicted 4 wt% for one at 0.9.
  - Worth revisiting with a few hundred measured oils, or with full TGA curves
    as the input.
- **Why trust patent data?** Values were cross-checked between patents that
  share samples. Misprints and duplicates are documented in
  `model_report.md` §2.1, and one questionable blend is reported but kept out
  of the fit.
- **Why is interval coverage 97 % and not 90 %?** The bands are slightly
  conservative. With 33 oils, each oil moves coverage by 3 %, so 97 % against
  90 % is a difference of two oils.
- **What is the difference between D6375 and D5800?** D5800 is the Noack
  evaporator (air drawn over oil held at 250 °C for an hour). D6375 runs the
  same measurement in a TGA, calibrated with a reference oil. The model
  treats them as equal, and the report flags this.
- **Why does BHT not change Noack?** Below about 250 °C the mass loss is
  evaporation, which an antioxidant cannot slow. The measured jet oil runs
  confirm it: the treated oil loses slightly *less* mass up to 270 °C, not
  more (§7).

---

## How these numbers were obtained

- Accuracy tables: `analysis/results/report.txt` §2, §4b, §8 and §9,
  regenerated by `python analysis/run.py`.
- Curve-width table (4.2) and the mineral-oil ratios (4.1): computed with
  `src/curve_params.anchor_t_main` and the fitted power law against the
  datasheet Noack values in `src/blending.OTHERS`. These are not yet in
  `report.txt`.
- Run-plan effect sizes: BHT dose differences from §9; curve-width effects
  from 4.2.
