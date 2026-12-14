# Technical questions answered before the blend mass-balance engine

**Project:** TGA-Characterization-Project (lubricant TGA and Noack volatility
simulator)
**Codebase state examined:** commit `5741537` (before the mass-balance engine,
commit `d5b66a3`)
**Companion document:** [model_report.md](model_report.md), the full model
description for the manuscript

---

## Contents

- [Purpose and how to read this](#purpose-and-how-to-read-this)
- [Q1. What mathematical model is used?](#q1-what-mathematical-model-is-used)
- [Q2. How are in-between BHT doses predicted, and how accurately?](#q2-how-are-in-between-bht-doses-predicted-and-how-accurately)
- [Q3. What happens at 3.0 wt% BHT, and how high should lab doses go?](#q3-what-happens-at-30-wt-bht-and-how-high-should-lab-doses-go)
- [Q4. What is the minimum additional experimental data?](#q4-what-is-the-minimum-additional-experimental-data)
- [Q5. Do biomass TGA methods transfer to lubricants?](#q5-do-biomass-tga-methods-transfer-to-lubricants)
- [Q6. Which papers and datasets are most relevant?](#q6-which-papers-and-datasets-are-most-relevant)
- [Assessment of the proposed engineering steps](#assessment-of-the-proposed-engineering-steps)
- [What has changed since](#what-has-changed-since)
- [Sources](#sources)

---

## Purpose and how to read this

The project handoff for the next engineering phase asked six technical
questions to be answered before any new code was written (its header said
eight; six were listed). This document records those questions and their
answers. Each number comes from running the code in `src/`
at commit `5741537`, or from `analysis/results/report.txt` at that commit.

Literature claims carry one of three marks:

- **verified**: checked against the publisher's or indexer's record during
  this work;
- **not verified**: taken from the handoff and not yet checked, so check
  before citing;
- **[hypothesis]**: an interpretation of this project's data that the data
  alone cannot confirm.

Temperatures are in °C. Noack is TGA Noack, ASTM D6375, in wt%. $T_n$ is the
temperature at which a curve has lost $n$ wt%.

---

## Q1. What mathematical model is used?

The simulator chains six models. All are in `src/`, and the full derivations
are in `model_report.md` §4.

### 1.1 Curve model (`curve_params.sigmoid_tga`)

A TGA curve is up to three logistic mass-loss steps above a non-volatile
residue:

$$
W(T) = a + (100 - a)\,\bigl[1 - \alpha(T)\bigr],
\qquad
\alpha(T) = f_\ell\,\sigma\!\left(\frac{T - T_\ell}{w_\ell}\right)
          + f_m\,\sigma\!\left(\frac{T - T_m}{w_m}\right)
          + f_h\,\sigma\!\left(\frac{T - T_h}{w_h}\right),
$$

with $\sigma(z) = 1/(1 + e^{-z})$ and $f_m = 1 - f_\ell - f_h$. The light and
heavy steps are tied to the main one:

$$
T_\ell = T_m - \Delta T_\ell,\quad T_h = T_m + 70,\quad
w_\ell = \max(9,\ 0.75\,w_m),\quad w_h = \max(14,\ 1.25\,w_m).
$$

The five free parameters are $T_m$ (`T_main`), $w_m$, $f_\ell$,
$\Delta T_\ell$ and the ash $a$. The heavy fraction $f_h$ is a what-if setting
only.

### 1.2 Noack anchor (`anchor_t_main`)

Noack is read as the mass lost by 250 °C: $N = 100 - W(250)$. A patent oil
supplies one number, so it fixes one parameter. With
$w_m = 20.29$ °C (the median single-step width of the measured curves near
10 °C/min) and $f_\ell = a = 0$, the closed form is

$$
T_m = 250 + w_m \ln\frac{100 - N}{N}.
$$

In the general case it is solved numerically (Brent's method on
0–900 °C), since $W(250)$ rises monotonically with $T_m$. Self-check:
the largest gap between implied and measured Noack over all 21 oils is
$9.7\times10^{-8}$ wt%.

### 1.3 Viscosity–volatility law (`models.PowerLawKV`)

$$
N = 586\;\mathrm{KV100}^{-2.645},
$$

fitted in log space on the 15 GTL base oils only. Leave-one-out MAE is
1.51 wt% and $R^2$ is 0.981.

### 1.4 Predictive engines and prediction intervals (`TMainModel`, `bootstrap_ensemble`)

Three engines predict $T_m$:

- the power law (through §1.2);
- support-vector regression (RBF kernel, $C = 50$, $\varepsilon = 1$);
- a random forest (80 trees, depth ≤ 6, ≥ 2 samples per leaf).

SVR and the forest use KV100, viscosity index and DI wt%.

The prediction interval comes from 50 bootstrap models. Each contributes 20
draws, each made by adding one of the pooled out-of-bag residuals to that
model's prediction. The interval is read from the percentiles of those
draws:

$$
\hat T = \tfrac{1}{B}\textstyle\sum_b m_b(\mathbf{x}_0),\qquad
T^*_{bk} = m_b(\mathbf{x}_0) + \varepsilon^*_{bk},\quad
\varepsilon^*_{bk} \sim \{\text{OOB residuals}\}.
$$

### 1.5 Heating rate (`beta_shift_coef`, `kinetics.isoconversional`)

$T_m$ shifts by 23.8 °C per unit $\ln\beta$ (slope over the five Al-Bayaty
heating rates). The isoconversional activation energy of the same oil is
$E_a = 112.1$ kJ mol⁻¹ (KAS) and 116.4 kJ mol⁻¹ (FWO), within ±6 % over
conversion. Inserted into the Kissinger relation,

$$
\frac{dT_p}{d\ln\beta} = \frac{R\,T_p^2}{E_a + 2RT_p},
$$

it predicts 24.1–24.9 °C, which agrees with the fitted 23.8 °C to within 4 %.

### 1.6 BHT antioxidant (`additives.apply_bht`)

Each conversion level $\alpha$ of the treated curve is moved to a higher
temperature:

$$
T_{\mathrm{treated}}(\alpha) = T_b(\alpha)
  + g(d)\;\gamma\bigl(T_b(\alpha)\bigr)\;\Delta T_1\bigl(T_b(\alpha)\bigr),
$$

where

- $\Delta T_1(T)$ is the measured shift of the jet oil at 1 wt% BHT, as a
  function of the untreated oil's temperature, Savitzky–Golay smoothed
  (window 15, order 2). It peaks at +26.1 °C at 304 °C;
- $\gamma(T) = \operatorname{clip}\bigl((T - t_{\mathrm{on}})/50,\ 0,\ 1\bigr)$
  is the mechanism gate, with $t_{\mathrm{on}} = 250$ °C for hydrocarbon
  oils and 194 °C for the ester jet oil (its first measured point, 244 °C,
  minus 50);
- $g(d)$ is the dose response, an assumption since only 1 wt% was measured:

$$
g_{\mathrm{lin}}(d) = d,
\qquad
g_{\mathrm{sat}}(d) = \frac{d\,(1 + d_{1/2})}{d + d_{1/2}},\quad d_{1/2} = 0.5\ \text{wt\%}.
$$

Both satisfy $g(1) = 1$. The saturating form approaches $1 + d_{1/2} = 1.5$.

### 1.7 Blend mass balance (diagnostic at that stage)

At commit `5741537` the mass balance was a diagnostic in `run.py`, not a
predictive engine:

$$
\hat N_{\mathrm{blend}} = \sum_c x_c N_c,\qquad \Delta N = N_{\mathrm{measured}} - \hat N_{\mathrm{blend}}.
$$

The six patent blends gave $\Delta N > 0$ in every case, mean 2.36 wt%, with
an in-sample scatter of 0.83 wt% around that mean.

---

## Q2. How are in-between BHT doses predicted, and how accurately?

Take 1.1 wt%. The model scales the measured 1 % shift by $g(1.1)$ and
applies it through §1.6:

| Dose | $g$ | Jet oil $\Delta T_5$ / $\Delta T_{50}$ / $\Delta T_{90}$ | GTL 4.1 cSt $\Delta T_{50}$ / $\Delta T_{90}$ |
|---|---|---|---|
| 1.0 % (measured anchor) | 1.000 | +25.6 / +15.2 / +10.3 | +17.8 / +23.2 |
| 1.1 %, saturating | 1.031 | +26.4 / +15.7 / +10.6 | +18.4 / +23.9 |
| 1.1 %, linear | 1.100 | +28.2 / +16.8 / +11.3 | +19.6 / +25.5 |
| 0.5 %, saturating | 0.750 | +19.2 / +11.4 / +7.7 | +13.3 / +17.4 |
| 0.5 %, linear | 0.500 | +12.8 / +7.6 / +5.1 | +8.9 / +11.6 |

**Accuracy at 1.1 %.**

- The two dose models differ by 0.5–1.8 °C, inside the ±2 °C run-to-run
  repeatability reported for oil TGA (Rostek & Babiak 2017). At 1.1 % the
  prediction is as reliable as the 1 % anchor it rests on.
- For scale, moving from 1.0 to 1.1 % changes the simulated jet-oil curve by
  0.34 wt% RMSE (saturating) or 1.08 wt% (linear), measured against the 1 %
  run.

**Accuracy at 0.5 %.** The models differ by 3.8 °C at $T_{50}$ and 6.4 °C at
$T_5$. That is wider than repeatability, so neither should be trusted below
1 % without a measurement.

**What the two validation errors mean.**

| Figure | What it measures | What it does not show |
|---|---|---|
| RMSE 0.065 wt% (max 0.215) | 1 % shift applied to the *raw* untreated curve, against the measured treated run | Close to zero by construction: it checks that the code is right, not that the model is validated |
| RMSE 1.735 wt% (max 2.884) | The same, starting from the *fitted* sigmoid of the untreated curve, as the app does | This is base-curve fit error, not BHT-model error |

**Two further limits.**

- The shift was measured on a synthetic ester turbine oil. Applying it to
  GTL or PAO oils assumes the same radical chemistry and the same relative
  benefit, which is untested.
- The measured pair is one run each.

---

## Q3. What happens at 3.0 wt% BHT, and how high should lab doses go?

### 3.1 What the model does

| 3.0 % BHT | $g$ | Jet oil $\Delta T_{50}$ | GTL 4.1 cSt $\Delta T_{90}$ | 10W-30 $\Delta T_{50}$ |
|---|---|---|---|---|
| Saturating | 1.286 | +19.6 °C | +29.8 °C | +32.0 °C |
| Linear | 3.000 | +45.7 °C | +69.6 °C | +74.6 °C |

1. **No threshold.** The linear form grows without limit. The saturating form
   approaches 1.5× the 1 % effect and is already at 86 % of that ceiling at
   3 % (1.286 / 1.5). Neither has a pro-oxidant reversal; the app's slider
   goes to 3 %.
2. **Hydrocarbon Noack barely moves.** GTL 4.1 cSt stays at 14.41 → 14.38–14.40
   wt% at every dose, because the gate starts at 250 °C. This is a modelling
   choice (an antioxidant cannot stop evaporation), not a measured result.
3. **BHT's own evaporation is missing.** BHT boils at 265 °C. At 3 % in an
   open pan it could add up to 3 wt% of early mass loss, which the model
   ignores. In the measured 1 % pair, the treated oil lost *less* mass
   between 150 and 270 °C (+0.20 wt% difference), not the −1.0 wt% expected
   if the BHT had simply evaporated, so at 1 % the effect is either masked
   or absent.

### 3.2 What the literature supports

- **Not verified:** the handoff's statement that 0.5–1.0 wt% is optimal and
  that BHT turns pro-oxidant above 1.5–2.0 wt%. No source for it was found.
  A search returned BHT tested at 0.4 wt% in base oils by pressure DSC and a
  radical-trapping stoichiometry of about 4.3 at 90 °C, but no high-dose
  reversal.
- **Verified:** Dai et al. (2024) report that oxidised BHT (BHTOOH)
  decomposes rapidly from about 375 K (≈102 °C), with a
  Kissinger activation energy of 66.1 kJ mol⁻¹ against 151.8 kJ mol⁻¹ for
  BHT. This supports concern about aged BHT, but it was measured on the pure
  compounds, not on BHT dissolved in oil.

### 3.3 Recommended top laboratory dose: 2.0 wt%

At 2 % the two dose models differ by 12.2 °C at the jet oil's $T_{50}$
(+18.3 vs +30.5 °C) and 14.2 °C at GTL 4.1 cSt's $T_{50}$. That is about
six times the ±2 °C repeatability, enough to show which form is right. Run
3 % only to look for high-dose reversal.

---

## Q4. What is the minimum additional experimental data?

| # | Run | What it settles |
|---|---|---|
| 1–3 | Jet oil + 0.25, 0.5, 2.0 wt% BHT | The dose response: linear vs saturating, and $d_{1/2}$ |
| 4–5 | Repeat jet oil at 0 % and 1 % | The real run-to-run scatter (today's ±2 °C is from the literature) |
| 6–7 | GTL or PAO 4 cSt base oil at 0 % and 1 % BHT, same purge gas | Whether the ester-oil shift transfers to hydrocarbons, and the 250 °C gate |
| 8 | Run 7 repeated in N₂, if 6–7 were in air | The atmosphere effect: a radical scavenger should matter little in inert gas |
| 9 | The GTL oil at 5 and 20 °C/min | The heating-rate shift for a lubricant (today it comes from the Al-Bayaty mineral oil) |

- **Minimum:** runs 1–7 plus the heating-rate pair, about 9 TGA runs.
- **Recommended:** add a 3 % run, a third repeat, and one ASTM D6375 Noack
  on a blend, about 12–13 runs.
- **Record for every run:** purge gas and flow rate, pan type and material,
  sample mass, heating rate.

The jet-oil workbook does not record the purge gas. A shift as large as
+26 °C suggests oxygen was present **[hypothesis]**.

---

## Q5. Do biomass TGA methods transfer to lubricants?

| Method from biomass TGA | Transfers? | Evidence in this project |
|---|---|---|
| Isoconversional kinetics (KAS, FWO, Friedman) | **Yes** | $E_a$ = 107–121 kJ mol⁻¹, ±6 % over conversion |
| Multi-step deconvolution | **Yes** | The 3-step sigmoid model fits measured curves with $R^2$ = 0.996–0.9995 |
| Kissinger heating-rate scaling | **Yes** | Predicts 24.1–24.9 °C per $\ln\beta$ vs 23.8 °C fitted |
| Distributed activation energy (DAEM) | **Promising** | Maps onto a base oil's boiling-point distribution; not yet implemented |
| Reaction-order rate laws (Coats–Redfern) | **No** | Below ~300 °C the mass loss is evaporation, not reaction. The published Coats–Redfern values for the Al-Bayaty oil (71.1–89.0 kJ mol⁻¹) drift 25 % with heating rate, an instrument setting, not chemistry |
| Composition descriptors (char, proximate and C/H/O/N analysis) | **No** | No meaning for a hydrocarbon oil that leaves no char |
| Direct ML on curves | **No, at this data size** | Biomass studies use hundreds of curves; this project has 2 dense curves and 22 single Noack values. On 15 base oils, no ML model beat the one-parameter power law (GBM 3.07, GPR 3.49, ridge 7.18 vs 1.51 wt% MAE) |

The key point: a lubricant's mass loss up to about 300 °C is physical
evaporation from a boiling-point distribution. Methods that model a
distribution of molecules transfer. Methods that assume one chemical
reaction do not.

---

## Q6. Which papers and datasets are most relevant?

### 6.1 Checked during this work

| Source | Relevance | Status |
|---|---|---|
| S. Hsu, A. Cummings, *Thermogravimetric Analysis of Lubricants*, SAE 831682 (1983) | Overlays TGA traces of one oil in argon and in oxygen, with and without additive packages. The reference method for an inert vs oxidising atmosphere mode | **verified** (abstract) |
| L. A. Smook, S. Chatra K. R., P. M. Lugt, *Evaluating the oxidation properties of lubricants via non-isothermal thermogravimetric analysis*, Tribol. Int. 171 (2022) 107569 | Oxidation induction times and kinetics from non-isothermal TGA. Relevant to BHT and atmosphere work; about oxidation, not Noack | **verified** |
| Dai et al., *Thermal decomposition characteristics of BHT and its peroxide (BHTOOH)*, BMC Chemistry 18 (2024), doi:10.1186/s13065-024-01190-7 | The only grounding for an "aged BHT" option | **verified** (abstract) |
| P. de Paz, A. Sneyd, *The Thermogravimetric Noack Test*, SAE 962035 (1996) | Justifies reading Noack from TGA | **verified** (abstract) |
| ASTM D6375; ASTM D5800; IP 418 | TGA Noack; the Noack apparatus; isothermal TGA relative volatility | **verified** (standard records) |

### 6.2 Listed in the handoff, not yet checked

Yu 2023 (J. Therm. Anal. Calorim.); Liu 2024 (Thermochim. Acta); Nath 2018
(Thermochim. Acta); Dukhi 2012; Sazeli 2021 (RSC Adv.); Ma 2017 (Ind.
Lubr. Tribol.); US 7,531,487 B2 and Ind. Lubr. Tribol. 2025; Li 2026 (Ind.
Eng. Chem. Res.); Zhan 2021; US 12,448,580 B2 (Table 25); MaCFP and
Mendeley TGA datasets. Check the DOI and content of each before citing.

### 6.3 Ranking for the next steps

1. **Blend modelling:** US 7,476,645 B2 (in use) and WO 2005/066314 A1
   Table IV (a scan, not yet extracted).
2. **BHT and atmosphere:** Hsu & Cummings 1983, then Smook 2022, then Dai 2024.
3. **Method justification:** de Paz & Sneyd 1996 and ASTM D6375.
4. **Public curve datasets:** MaCFP and Mendeley, useful only if they contain
   lubricant-like materials. Not yet checked.

---

## Assessment of the proposed engineering steps

The handoff proposed five steps. The assessment that decided the order:

| Step | Value | Ready? | Verdict |
|---|---|---|---|
| 1. Blend mass balance as an engine | **High.** Blends were the weakest point: power law 7.13 wt% leave-one-out MAE on blends vs 1.54 on base oils; best ML (SVR) 3.87 | Yes: compositions and component Noack already in `src/` | **Do first** |
| 2. WO 2005/066314 A1, Table IV | Medium. Adds 2 blends, one with an olefin-copolymer viscosity modifier that no current feature describes | The PDF is a scan (1,180 characters of text); needs image extraction. The handoff's Noack values (2.00, 6.24 wt%) are **not verified** until read | Do with or after step 1 |
| 3. BHT pro-oxidant / aged-BHT toggle | Low without dose data: any reversal curve would be invented | Only a warning above 1.5 wt% and a cap on the linear model are supportable now | Warning only, until Q4 runs 1–3 exist |
| 4. Purge-gas atmosphere mode | Medium, and cheap: switch the BHT shift off in inert gas (Hsu & Cummings) | Needs the jet-oil purge gas, which is not recorded | Do once the gas is known |
| 5. Ionic-liquid loader | Low for this paper. Ionic liquids barely evaporate, so their mass loss is decomposition, and the Noack anchor and power law do not apply | Files exist in `data/ionic_liquids/` | Off scope unless the paper covers them |

Step 1 was chosen.

---

## What has changed since

Step 1 is implemented (`src/blending.py`, commit `d5b66a3`). The answers above
stand as written, with these updates:

- **Q1 §1.7** is now a predictive engine. Blend Noack is
  $\sum_c x_c N_c + x_{\mathrm{DI}}(n_0 + n_1 S_{\mathrm{base}})$, with
  $n_0 = 2.9$ wt%, $n_1 = 2.48$, and both $\ge 0$. $S_{\mathrm{base}}$ is
  the Noack of the base-oil portion.
- **Blend accuracy:** leave-one-blend-out MAE 0.56 wt%. In the full bootstrap
  pipeline: 0.63 wt% on blends, 1.28 wt% over all 21 oils, with 95 %
  interval coverage.
- **Prediction intervals** now pool out-of-bag residuals separately for base
  oils and blends. This changed SVR's blend coverage from 1.00 to 0.83 and
  nothing else in the tables above.
- The BHT results (Q2–Q3) are unchanged.

**Second update: work on the mass balance's limits.**

- **Second DI level and more blends.** WO 2005/066314 Table IV (a scan,
  read from the page images) adds six blends with TGA Noack. They use three
  different DI packages, at 10.35, 13.4 and 11.3 wt%, and two blends carry a
  10 wt% OCP VI improver. The excess per unit DI differs by about tenfold
  between packages. So the "second DI level" these blends supply is really a
  second and third *package*. The treat-rate question stays open.
- **The model now fits the excess per package**, plus a VII term. Within a
  known package: MAE 0.42 wt% (11 blends). For an unknown package: 1.8 wt%,
  worst 3.7. Over all 27 oils in the bootstrap pipeline: 1.14 wt%, coverage
  93 %.
- **PAO datasheet verified** against the manufacturer's 2015 Synfluid
  brochure: PAO 4 cSt 13.6 wt%, PAO 8 cSt 3.8 wt% (C10 grades). These are now
  the default, replacing the distributor's 13.3 and 3.9.
- **All-PAO misprint rechecked.** Table IX's heading and text say all-PAO,
  and Table VIII's own text rules out a 31.83 % FT column. The all-PAO
  reading is kept, and the other reading is run as a sensitivity: MAE 0.49 vs
  0.42 wt%.
- **Still open:** treat-rate scaling within one package, measured TGA Noack
  for the PAOs and GTL 9.8, and the WO sample ID NGQ9998, which matches no
  table.

**Third update: three more patents and a corrected 600R value.**

- **US 9,222,049** adds six blends with a fourth package (D), the only one
  blended at two treat rates (10 and 12.5 wt%). Its Noack values, for blends
  and base oils alike, are ASTM D5800. The treat-rate test is consistent with
  proportional scaling (13.75 predicted vs 14.05 for a constant excess,
  measured 13.40). The gap between the two is a third of the patent's scatter,
  so the question stays open.
- **US 8,658,018** adds five base-oil mixtures with no additives. The
  component sum misses them by 1.1 wt% on average (about 5 % of the Noack),
  so the linear mass balance has a floor of that size even with no
  additives.
- **WO 2006/019821** confirms that its "GF-3 Additive #2" is package A (its
  Comparative Engine Oil 2 is the US 7,476,645 all-GTL 0W-20). Its Engine
  Oil 1 is the only blend measured below its component sum. It is kept out
  of the fit, and its prediction (10.39 vs 9.00 wt%) is reported.
- **Chevron 600R:** the US distributor link now redirects. ICONIC Base
  Oil's 2023 bulletin gives Noack 2.2 wt% (ASTM D5800-B), KV100 11.83 cSt,
  VI 108. This value replaces 2 wt%.
- **Results now:** within a known package, MAE 0.42 wt% on the 12 TGA blends
  and 1.07 wt% on the 6 D5800 blends. Unknown package: 1.3 wt%, worst 3.5.
  All 33 oils in the bootstrap pipeline: 1.16 wt%, coverage 97 %.

Details: `model_report.md` §2.1, §2.4, §4.9 and §5.6, and
`analysis/results/report.txt` section 4b.

---

## Sources

1. US 7,476,645 B2; US 7,282,134 B2 / US 7,083,713 B2 (Chevron U.S.A. Inc.):
   base-oil and blend data.
2. S. A. Al-Bayaty, Wasit J. Sci. Med. 8(1) (2015) 42–51, Table 1:
   multi-rate conversion data.
3. E. Rostek, M. Babiak, Combustion Engines 170(3) (2017) 188–192,
   doi:10.19206/CE-2017-332: TGA repeatability, mass-loss regimes.
4. S. Hsu, A. Cummings, SAE Technical Paper 831682 (1983),
   doi:10.4271/831682.
   <https://saemobilus.sae.org/papers/thermogravimetric-analysis-lubricants-831682>
5. L. A. Smook, S. Chatra K. R., P. M. Lugt, Tribol. Int. 171 (2022) 107569,
   doi:10.1016/j.triboint.2022.107569.
   <https://research.utwente.nl/en/publications/evaluating-the-oxidation-properties-of-lubricants-via-non-isother/>
6. Dai et al., BMC Chemistry 18 (2024), doi:10.1186/s13065-024-01190-7.
   <https://link.springer.com/article/10.1186/s13065-024-01190-7>
7. P. de Paz, A. Sneyd, SAE Technical Paper 962035 (1996).
   <https://saemobilus.sae.org/content/962035>
8. ASTM D6375, ASTM D5800, IP 418.
   <https://store.astm.org/d6375-09.html>,
   <https://www.energyinst.org/industry/publications/topics/ip-test-methods/ip-418-determination-of-relative-volatility-of-automotive-lubricating-oils-by-isothermal-thermogravimetry>
