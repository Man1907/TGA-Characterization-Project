# Physics-anchored prediction of thermogravimetric volatility curves for lubricant base oils, formulated engine oils and antioxidant-treated oils

**Model description, mathematics and chemistry — technical report for the manuscript**

*Generated from the code and results in this repository. Every number below is
reproduced by `python analysis/run.py`, which writes
`analysis/results/report.txt` (section numbers cited as "§n") and
`analysis/figures/*.png`. Equations are in LaTeX so they paste into a
manuscript unchanged. Statements marked **[verify]** come from general
chemistry knowledge, not from the sources in this repository, and need a
literature citation before submission.*

---

## Contents

1. Scope and summary of findings
2. Materials: what each oil is, in common terms
3. What a TGA curve of a lubricant measures
4. Mathematical model
5. Results
6. Chemistry of the results
7. Limitations and threats to validity
8. Reproducibility
9. Sources

---

## 1. Scope and summary of findings

The work asks one practical question: from the datasheet of a lubricant, can
its full thermogravimetric (TGA) curve, and in particular its TGA Noack
volatility (mass lost by 250 °C, ASTM D6375), be predicted well enough to skip
a laboratory run? The datasets available are small. Patents report one number
(Noack) per oil; only a handful of full curves exist. The model is therefore
built so that every learned quantity is identifiable from what was measured,
and every assumption is explicit.

Principal findings, each traceable to a section of `report.txt`:

1. **For Fischer–Tropsch (GTL) base oils, volatility is a one-parameter
   function of viscosity.** $\mathrm{Noack} = 586\,\mathrm{KV100}^{-2.65}$
   reaches leave-one-out (LOO) MAE 1.51 wt% and $R^2 = 0.981$ on 15 oils.
   No machine-learning model using composition beats it (§2–3). The only
   composition variable whose residual correlation clears the 5 % critical
   value is pour point ($r = -0.543$ against $0.516$), and with five variables
   tested one such crossing is expected by chance.
2. **Formulated engine oils sit off that law,** under-predicted by
   7.16 wt% on average and in every case (§4). A mass balance in which each
   component evaporates at its own measured volatility explains 59–85 % of
   each blend's Noack; the excess is always positive (1.0–3.6 wt%) and grows
   with the volatility of the base-oil portion (§4b). Component sum plus a
   two-parameter, non-negative DI-package excess predicts held-out blends
   with MAE 0.56 wt% (leave-one-blend-out), against 7.13 wt% for the
   viscosity law and 3.87 wt% for the best machine-learning model; inside the
   full bootstrap pipeline, 0.63 wt% with all six blends inside their 90 %
   intervals (§8). All six blends carry the same 10.35 wt% DI package, so the
   scaling with DI treat rate is assumed, not tested.
3. **A logistic curve model with one anchored parameter per oil** reproduces
   every measured Noack exactly (max error $10^{-7}$ wt%, §8), fits the real
   multi-point curves with $R^2 = 0.996$–$0.9995$, and carries calibrated
   uncertainty: 90 % prediction intervals cover 95 % of held-out oils with
   the mass-balance engine and 90.5 % with the power law (§8).
4. **The heating-rate dependence of the curve is predicted by the kinetics.**
   Isoconversional analysis of the mineral oil gives
   $E_a = 112$ kJ mol⁻¹ (KAS) and 116 kJ mol⁻¹ (FWO), constant within ±6 %
   over conversion (§6). Inserted into the Kissinger relation, this predicts a
   peak shift of 24.1–24.9 °C per unit $\ln\beta$; the curve fits give
   23.8 °C (§8). Two independent analyses of the same data agree within 4 %.
5. **1 wt% BHT delays the thermo-oxidative mass loss of an ester turbine oil**
   by +17.6 °C at 1 % loss, peaking at +26 °C, and decaying to +9 °C by
   burnout — the signature of an inhibitor consumed as it works (§7). The
   treated oil loses *less* mass between 150 and 270 °C (+0.20 wt%), not the
   −1.0 wt% expected if the additive simply evaporated. A simulation that
   moves this measured shift onto any other curve reproduces the measured
   treated run with RMSE 0.065 wt% (§9).

---

## 2. Materials: what each oil is, in common terms

### 2.1 Naming

The source documents identify oils by example number ("Example 4") or plant
code ("FT-8B"). In this work every oil carries a descriptive name built from
its chemical class and kinematic viscosity at 100 °C (KV100, in cSt =
mm² s⁻¹), plus, for blends, its SAE viscosity grade and the commercial PAO
the patent names. The source identifier is kept alongside for traceability
(`src/datasets.py`, `NAMES`). No patent oil is a marketed product, so names
describe the *class* a reader would buy, not a specific brand.

| Name used here | Class | Source | KV100 (cSt) | VI | TGA Noack (wt%) |
|---|---|---|---|---|---|
| GTL base oil 2.6 cSt | GTL / Group III+ base oil | US 7,282,134 / 7,083,713, Ex. 2 | 2.598 | 124 | 49.18 |
| GTL base oil 3.0 cSt | GTL / Group III+ base oil | Ex. 1 | 2.981 | 127 | 32.48 |
| GTL base oil 3.9 cSt (FT-4A) | GTL / Group III+ base oil | US 7,476,645, Table VI | 3.940 | 143 | 14.60 |
| GTL base oil 4.1 cSt | GTL / Group III+ base oil | Ex. 4 | 4.104 | 145 | 14.43 |
| GTL base oil 4.4 cSt (FT-4B) | GTL / Group III+ base oil | Ex. 6 | 4.415 | 147 | 10.89 |
| GTL base oil 4.5 cSt | GTL / Group III+ base oil | Ex. 7 | 4.524 | 149 | 12.53 |
| GTL base oil 6.3 cSt (#8, #10, #11) | GTL / Group III+ base oil | Ex. 8, 10, 11 | 6.260–6.297 | 153–158 | 2.30–3.19 |
| GTL base oil 7.0 cSt (#9, #13, comparative) | GTL / Group III+ base oil | Ex. 9, 13 | 6.972, 7.023 | 153, 155 | 5.50, 5.40 |
| GTL base oil 7.2 cSt (#12) | GTL / Group III+ base oil | Ex. 12 | 7.182 | 159 | 4.90 |
| GTL base oil 7.5 cSt | GTL / Group III+ base oil | Ex. 14 | 7.468 | 170 | 4.30 |
| GTL base oil 8.0 cSt (FT-8B) | GTL / Group III+ base oil | Ex. 15 | 7.953 | 165 | 2.72 |
| GTL base oil 9.7 cSt | GTL / Group III+ base oil | Ex. 16 | 9.679 | 168 | 0.90 |
| 0W-20 synthetic engine oil: GTL 4 + PAO 40 (Durasyn 174) | Fully synthetic PCMO | US 7,476,645, Table VII | 7.093 | 170 | 14.36 |
| 10W-30 synthetic engine oil: GTL 8 + PAO 100 (Mobil SHF-1003) | Fully synthetic PCMO | Table VII | 12.54 | 172 | 3.65 |
| 0W-20 all-PAO engine oil: PAO 4 + PAO 8 (Chevron Phillips) | Fully synthetic PCMO | Tables VIII/IX | 7.555 | 145 | 7.19 |
| 0W-20 synthetic engine oil: GTL 4 + PAO 25 (Chevron Phillips) | Fully synthetic PCMO | Table VIII | 6.981 | 169 | 13.77 |
| 5W-30 synthetic engine oil: GTL 4 + PAO 100 (Mobil SHF-1003) | Fully synthetic PCMO | Table VIII | 11.32 | 161 | 9.60 |
| 0W-20 all-GTL engine oil: GTL 4 + GTL 8 | Fully synthetic PCMO | Table IX | 7.09 | 167 | 8.86 |
| Mobil Jet Oil (aviation turbine oil), ± 1 % BHT | Synthetic ester gas-turbine oil, MIL-PRF-23699 class | supplied data (`data/jet_oil.xlsx`) | not recorded¹ | — | — |
| Mineral gasoline-engine oil (Jumbo Oils) | Fresh mineral automotive engine oil | Al-Bayaty 2015 | not reported | — | — |

PCMO = passenger-car motor oil. ¹ The workbook does not name the grade. If it
is Mobil Jet Oil II, the manufacturer's datasheet gives KV100 5.1 mm² s⁻¹,
27.6 mm² s⁻¹ at 40 °C, and approval to MIL-PRF-23699 STD.

**A data note on the all-PAO 0W-20.** US 7,476,645 Table VIII, column 1,
prints "FT-4A 31.83 wt%, PAO-8 57.52 wt%". Table IX gives the all-PAO 0W-20
as "PAO-4 31.83 wt%, PAO-8 57.52 wt%", and every measured property of the two
columns is identical (KV100 7.555, VI 145, Noack 7.19, CCS 5534 cP, MRV
11,768 cP). The same sample is reported twice and "FT-4A" in Table VIII is
read here as a misprint for PAO-4. The choice changes the blend mass balance
of §5.6 by only 0.1 wt% (6.14 vs 6.02 wt%).

### 2.2 GTL (Fischer–Tropsch) base oils

All patent base oils are made by the same route (US 7,476,645 Table VI;
US 7,083,713):

1. **Fischer–Tropsch synthesis** over a cobalt catalyst converts synthesis gas
   to a linear paraffin wax,
   $$n\,\mathrm{CO} + 2n\,\mathrm{H_2} \rightarrow \left(\mathrm{CH_2}\right)_n + n\,\mathrm{H_2O}.$$
   Chain growth follows the Anderson–Schulz–Flory distribution: with chain-growth
   probability $\alpha_{\mathrm{ASF}}$, the mass fraction of chains with $n$
   carbons is
   $$w_n = n\,(1-\alpha_{\mathrm{ASF}})^2\,\alpha_{\mathrm{ASF}}^{\,n-1}.$$
2. **Hydroisomerisation dewaxing** over Pt/SAPO-11 at 672–700 °F (356–371 °C)
   and 1000 psig converts the linear wax to methyl-branched iso-paraffins. The
   catalyst is bifunctional: platinum dehydrogenates the paraffin to an
   olefin, acid sites of the SAPO-11 molecular sieve isomerise it through a
   carbenium ion, and platinum re-hydrogenates it. The intermediate pore size
   favours mono-methyl branching, which lowers the pour point while keeping
   the high viscosity index (VI) of a mostly linear molecule **[verify
   mechanism citation]**.
3. **Fractionation** into viscosity cuts (2.6–9.7 cSt here).

The products are almost pure saturated hydrocarbons: aromatics 0.004–0.09 wt%
(the wax feed carries < 30 ppm combined nitrogen and sulphur), 69–91 wt%
paraffins and 9–28 wt% monocycloparaffins by field-ionisation mass
spectrometry (FIMS), with multicycloparaffins 0–2.6 wt%. By properties they
fall in API Group III, commonly called Group III+ or "GTL base oils" in the
trade. The patents' own claims say multicycloparaffins lower VI and oxidation
stability and raise Noack; within this narrow 0–2.6 % range that effect
is not statistically resolvable (§2–3, §5.1).

The two comparative oils with 24–32 % multicycloparaffins
(US 7,282,134 Comparative Examples 20 and 21, conventional Group III
hydrocracked oils) are the only rows that could test composition, but
neither has a reported Noack, so neither enters training.

### 2.3 Polyalphaolefins (PAO)

PAOs are hydrogenated oligomers of a linear α-olefin, typically 1-decene
**[verify for these specific grades]**. The grade number is the nominal KV100
in cSt. US 7,476,645 names the commercial products used: Chevron Phillips
PAO-4, PAO-8 and PAO-25; Durasyn® 174 (PAO-40); and Mobil SHF-1003 (PAO-100).
A PAO is a narrow, designed molecular-weight distribution, which is why low
grades are volatile and high grades (40, 100 cSt) are essentially non-volatile
at 250 °C (power-law estimate 0.03 and 0.003 wt%, §5.6).

### 2.4 Formulated engine oils

Each blend is base oil(s) + PAO + 10.35 wt% of an unnamed "standard passenger
car detergent-inhibitor (DI) additive package" + 0.3 wt% pour-point
depressant (PPD); no viscosity-index improver was added (US 7,476,645,
Example 2). A passenger-car DI package generally contains overbased calcium
or magnesium sulfonate/phenate detergents (the source of sulphated ash),
polyisobutylene-succinimide dispersants, zinc dialkyldithiophosphate (ZDDP)
antiwear agent, aminic and/or phenolic antioxidants, and friction modifiers,
delivered in a mineral **diluent (carrier) oil** **[verify typical package
composition]**. The diluent is the most volatile part of the package and is
the likely origin of the blend excess found in §5.6.

These are "dumbbell" blends: a light base oil (3.9–4.4 cSt) is thickened with
a very heavy PAO (40–100 cSt). Bulk KV100 is a viscosity average, but
volatility is set by the light end, so bulk KV100 badly mis-states volatility
(§5.6, §6.2).

### 2.5 Aviation turbine oil (jet oil)

The supplied workbook holds two dynamic TGA runs of Mobil Jet Oil, untreated
and with 1 wt% BHT added, at 9.88 and 9.94 °C min⁻¹ (heating rates measured
from the time column), 144 and 118 points, to 749 °C and 611 °C. Oils of the
MIL-PRF-23699 class are formulated on **neopentyl polyol esters** —
esters of pentaerythritol or trimethylolpropane with C₅–C₁₀ acids
**[verify for this product; the datasheet says only "synthetic base
fluid"]**. Neopentyl polyols have no hydrogen on the carbon β to the ester
oxygen, so the six-centre cis-elimination (Ei) that decomposes ordinary esters
near 300 °C is blocked; this is why these fluids are thermally stable to
well above their 204 °C service limit. Their very low volatility shows in
the data: only 0.04 wt% is lost by 250 °C (§8 fits).

The workbook does not record the purge gas, pan, or sample mass
(`src/io_tga.py` records these as unknown).

### 2.6 Mineral gasoline-engine oil (Al-Bayaty 2015)

A fresh mineral automotive lubricant from Jumbo Oils, run on a PerkinElmer
TGA under helium (20 mL min⁻¹) at 5, 10, 20, 30 and 40 °C min⁻¹ from 30 to
600 °C in a ceramic pan, sample masses 18.6–51.1 mg. Mass loss occurs between
200 and 450 °C and leaves 0.08 wt% deposit. Table 1 of the paper gives the
temperature at residual fractions 0.1–0.9 for each heating rate; that table
is the source of the kinetic analysis (§4.6, §5.4). The paper's own Coats–
Redfern activation energies are 71.1–89.0 kJ mol⁻¹. The same paper reports
soot in used oil, 1.0–1.87 wt%, by ASTM D5967.

### 2.7 BHT

Butylated hydroxytoluene, 2,6-di-*tert*-butyl-4-methylphenol (CAS 128-37-0),
C₁₅H₂₄O, $M = 220.35$ g mol⁻¹, m.p. ≈ 70 °C, b.p. ≈ 265 °C. A hindered
phenolic antioxidant; mechanism in §6.4.

---

## 3. What a TGA curve of a lubricant measures

A dynamic TGA run heats a few milligrams of oil at constant rate $\beta$ and
records mass $W(T)$ (wt% of initial). Three processes remove mass, and the
atmosphere decides which dominate:

- **Evaporation** of the light end of the molecular-weight distribution.
  Physical, controlled by vapour pressure; dominant below ~250 °C for
  hydrocarbon oils. Lehrle et al., as summarised by Rostek & Babiak (2017),
  place light-end evaporation below about 250 °C and the onset of base-oil
  degradation at 275–300 °C.
- **Pyrolysis** (C–C bond scission) of heavier molecules, under inert gas,
  generally above ~350 °C.
- **Thermo-oxidation**, only when oxygen is present: radical chain oxidation
  produces volatile fragments (and some heavier polymerised products); in air
  TGA a lubricant shows several steps, in nitrogen one (Rostek & Babiak 2017).

**Noack volatility** is defined by ASTM D5800: the mass lost by an oil held at
250 °C for 60 min under a defined air flow. ASTM D6375 is a TGA procedure
calibrated to give the same number, and is the "TGA Noack" all patent values
here use (US 7,476,645, definitions). The model in this work reads "Noack" as
the mass lost by 250 °C on a 10 °C min⁻¹ ramp. That is an approximation:
D6375 heats quickly to near 250 °C and reads the loss at a time fixed by a
reference oil, not at the instant 250 °C is passed. The approximation affects
the *meaning* of the fitted $T_{\mathrm{main}}$ of patent oils (§4.3), not the
Noack values themselves, which are reproduced exactly.

---

## 4. Mathematical model

### 4.1 Curve model

Mass remaining is written as a residue plus a mixture of up to three logistic
mass-loss steps (`src/curve_params.py`, `sigmoid_tga`):

$$
W(T) = W_{\mathrm{res}} + \left(100 - W_{\mathrm{res}}\right)\left[1 - \alpha(T)\right],
$$
$$
\alpha(T) = f_\ell\,\sigma\!\left(\frac{T - T_\ell}{w_\ell}\right)
          + f_m\,\sigma\!\left(\frac{T - T_{\mathrm{main}}}{w_{\mathrm{main}}}\right)
          + f_h\,\sigma\!\left(\frac{T - T_h}{w_h}\right),
\qquad \sigma(z) = \frac{1}{1 + e^{-z}},
$$

with $T_\ell = T_{\mathrm{main}} - \Delta T_\ell$, $T_h = T_{\mathrm{main}} + \Delta T_h$,
$w_\ell = \max(9, 0.75\,w_{\mathrm{main}})$, $w_h = \max(14, 1.25\,w_{\mathrm{main}})$
(°C), $f_m = 1 - f_\ell - f_h$, $0 \le f_\ell \le 0.6$. Here $\alpha$ is the
conversion (fraction of volatile mass lost). The light step represents a
volatile shoulder (light base-oil cut, DI diluent); the heavy step a heavy
tail (high-viscosity PAO, polymeric additives). The fitted parameter vector is
$\boldsymbol\theta = (T_{\mathrm{main}}, w_{\mathrm{main}}, f_\ell, \Delta T_\ell, W_{\mathrm{res}})$;
$f_h$ and $\Delta T_h = 70$ °C are used only in what-if simulation.

**Derivative (DTG).** Because $\sigma'(z) = \sigma(z)\,[1-\sigma(z)]$,

$$
-\frac{dW}{dT} = \left(100 - W_{\mathrm{res}}\right)\sum_{i\in\{\ell,m,h\}}
\frac{f_i}{w_i}\,\sigma_i\left(1 - \sigma_i\right),
$$

so a single step has its DTG peak exactly at $T_{\mathrm{main}}$ with height
$(100 - W_{\mathrm{res}})\,f_m / (4 w_{\mathrm{main}})$ wt% °C⁻¹. The app
evaluates DTG numerically on a 2 °C grid.

**Physical reading of the logistic step.** $\sigma$ is the cumulative
distribution of the logistic distribution, whose standard deviation is
$\pi w / \sqrt3 \approx 1.81\,w$. For an oil losing mass mainly by
evaporation, the TGA curve is a smeared, down-shifted image of its boiling-
point distribution (simulated distillation): $T_{\mathrm{main}}$ locates the
middle of the distribution and $w$ its breadth. With the width prior of
§4.3, $w = 20.3$ °C, the implied spread is 36.8 °C.

### 4.2 Fitting measured curves

Dense curves (≥ 30 points: the two jet oil runs) are fitted with all five
parameters by bounded non-linear least squares (`scipy.optimize.curve_fit`,
trust-region reflective), bounds
$T_{\mathrm{main}} \in [120, 550]$ °C, $w_{\mathrm{main}} \in [4, 55]$ °C,
$f_\ell \in [0, 0.48]$, $\Delta T_\ell \in [15, 130]$ °C,
$W_{\mathrm{res}} \in [0, 80]$ wt%. Sparse curves (Al-Bayaty, nine points per
heating rate) are fitted with $T_{\mathrm{main}}$ and $w_{\mathrm{main}}$ only,
$f_\ell = W_{\mathrm{res}} = 0$ (`fit_single`); every curve also gets this
single-step fit, which supplies the width prior. Quality is reported as
$R^2 = 1 - \sum (W - \hat W)^2 / \sum (W - \bar W)^2$.

### 4.3 Identifiability and Noack anchoring

A patent oil supplies one number, its Noack $N$. One number identifies one
parameter. The model therefore fixes the shape and solves for location:

- $w_{\mathrm{main}} = \tilde w$, the **median single-step width** of the
  measured curves run at $10 \pm 1$ °C min⁻¹ (jet oil 20.29 °C, jet oil + BHT
  17.14 °C, mineral oil at 10 °C min⁻¹ 29.10 °C), giving $\tilde w = 20.29$ °C;
- $f_\ell = 0$, $W_{\mathrm{res}} = 0$ (a shoulder or residue cannot be
  separated from location with one point);
- $T_{\mathrm{main}}$ is the root of $100 - W(250\ \mathrm{°C}; \boldsymbol\theta) = N$.

In general the root is found by Brent's method (`anchor_t_main`); $W(250)$
rises monotonically with $T_{\mathrm{main}}$, so a bracketed root exists for
$0 < N < 100 - W_{\mathrm{res}}$. With the priors above it has a closed form,

$$
T_{\mathrm{main}} = 250\ \mathrm{°C} + \tilde w \,\ln\!\frac{100 - N}{N}.
$$

Example: GTL base oil 3.0 cSt, $N = 32.48$: $T_{\mathrm{main}} = 250 + 20.29
\ln(67.52/32.48) = 264.85$ °C. The anchored table reproduces every measured
Noack to $9.7\times10^{-8}$ wt% (§8).

### 4.4 Viscosity–volatility law

Fitted by ordinary least squares in log space on the 15 GTL base oils,

$$
\ln N = \ln A + b \ln \mathrm{KV100}
\quad\Rightarrow\quad
N = A\,\mathrm{KV100}^{\,b},\qquad A = 585.9,\ b = -2.645 .
$$

The patents' $1000\,\mathrm{KV100}^{-2.7}$ (US 7,083,713) is a *specification
upper bound*, not a fit: every oil lies below it.

*Heuristic origin of the power-law form.* Across a homologous series of
saturated hydrocarbons, both $\ln p_{\mathrm{sat}}$ at a fixed temperature
(through the near-linear growth of $\Delta H_{\mathrm{vap}}$ with carbon number
$n$) and $\ln \mathrm{KV100}$ are close to linear in $n$. Eliminating $n$
makes $\ln(\text{volatility})$ linear in $\ln \mathrm{KV100}$, i.e. a power
law. The exponent is not the single-compound ratio, because Noack integrates
evaporation over a distribution and saturates as the light end is exhausted;
$b$ is therefore taken as empirical **[the linear-in-$n$ trends need a
citation]**.

### 4.5 Predictive models and prediction intervals

The models predict the anchored $T_{\mathrm{main}}$ (the shape priors are
shared), from which the full curve and Noack follow (`TMainModel`):

- **Power law** (§4.4), fitted on base oils only (where the law holds),
  converted to $T_{\mathrm{main}}$ by §4.3;
- **Support-vector regression**, RBF kernel, $C = 50$, $\varepsilon = 1$ °C,
  on standardised features (KV100, VI, DI wt%);
- **Random forest**, 80 trees, depth ≤ 6, ≥ 2 samples per leaf;
- **Mass balance** (§4.9, `src/blending.py`): the power law for oils without
  a composition (base oils), and for blends the component sum plus the fitted
  DI excess, converted to $T_{\mathrm{main}}$ by §4.3. The power law used for
  unmeasured components and the excess coefficients are refitted inside
  every bootstrap sample, so their uncertainty enters the interval.

For the regression engines, features are restricted to the three every
training oil has. Base-oil composition (paraffins, cycloparaffins) carried no
signal (§2–3); blend composition is used by the mass balance only.

**Prediction interval.** For $b = 1,\dots,B$ ($B = 50$) a bootstrap sample
$\mathcal{S}_b$ of the training oils is drawn with replacement and a model
$m_b$ fitted. Its out-of-bag (OOB) residuals
$\varepsilon_{bj} = T_j - m_b(\mathbf{x}_j)$, $j \notin \mathcal{S}_b$, are
pooled into $\mathcal{E}$, separately for base oils and for blends (oils with
a DI package or a composition): their typical errors differ several-fold, and
a single pool would make base-oil bands too wide and blend bands too narrow
or the reverse. For a new oil $\mathbf{x}_0$, drawing from the pool of its
own kind,

$$
\hat T = \frac1B\sum_b m_b(\mathbf{x}_0),\qquad
T^{*}_{bk} = m_b(\mathbf{x}_0) + \varepsilon^{*}_{bk},\ \ \varepsilon^{*}_{bk}\sim \mathcal{E},\ k = 1..20,
$$

and the $(1-a)$ interval is the $a/2$ and $1-a/2$ percentiles of
$\{T^*_{bk}\}$. Parameter spread alone ($m_b$ only) would describe model
uncertainty but not the scatter of individual oils about any model, and
would undercover; the OOB residual makes it a prediction interval. Because
$W(250)$ is monotone in $T_{\mathrm{main}}$, the interval maps directly to a
Noack interval and a curve band.

**Validation** is leave-one-out: each of the 21 oils is held out, the full
bootstrap ensemble is rebuilt on the other 20, and the held-out Noack is
predicted (§8).

### 4.6 Heating rate: kinetics and the curve shift

**Isoconversional analysis** (`src/kinetics.py`) uses, at each conversion
$\alpha$, the temperatures $T_{\alpha,i}$ reached at heating rates $\beta_i$:

$$
\text{KAS:}\quad \ln\frac{\beta_i}{T_{\alpha,i}^2} = \mathrm{const} - \frac{E_\alpha}{R\,T_{\alpha,i}},
\qquad
\text{FWO:}\quad \ln\beta_i = \mathrm{const} - 1.052\,\frac{E_\alpha}{R\,T_{\alpha,i}} .
$$

Both are model-free: no reaction order is assumed. Coats–Redfern, used by the
source paper, fits one heating rate at a time with an assumed reaction model
and so trades $E$ against reaction order.

**Peak shift.** For a single-step process with activation energy $E$, the
Kissinger condition at the DTG peak $T_p$ is
$\ln(\beta/T_p^2) = \mathrm{const} - E/(R T_p)$. Differentiating,

$$
\frac{dT_p}{d\ln\beta} = \frac{R\,T_p^2}{E + 2 R T_p}.
$$

For a logistic step, $T_p = T_{\mathrm{main}}$ (§4.1). The simulator moves
$T_{\mathrm{main}}$ by $k_\beta \ln(\beta/\beta_0)$ with $k_\beta$ fitted
directly to the five mineral-oil curves (§5.4 compares the two).

### 4.7 What-if layer

Starting from a baseline $\boldsymbol\theta_0$ (predicted or fitted):

- **Viscosity.** New Noack $N' = N_0\,(\mathrm{KV}'/\mathrm{KV}_0)^{b}$ with $b$
  from §4.4; $T_{\mathrm{main}}$ is re-solved by §4.3 keeping the baseline
  shape. Available only when the baseline KV100 is known.
- **Heating rate.** $T_{\mathrm{main}} \mathrel{+}= k_\beta \ln(\beta'/\beta_0)$.
- **Shape assumptions** (light shoulder $f_\ell$, heavy tail $f_h$, residue)
  set directly and labelled as not learned from data.

### 4.8 Antioxidant (BHT) model

(`src/additives.py`.) Let $W_b(T)$ be any baseline curve with residue
$W_{\mathrm{res}}$ and conversion $\alpha = (100 - W_b)/(100 - W_{\mathrm{res}})$,
and $T_b(\alpha)$ its inverse. The treated curve is defined by a temperature
shift at matched conversion:

$$
T_t(\alpha) = T_b(\alpha) + g(d)\;\gamma\!\left(T_b(\alpha)\right)\;\Delta T_1\!\left(T_b(\alpha)\right),
$$

where

- $\Delta T_1(T)$ is the **measured protection curve** of 1 wt% BHT in the jet
  oil: the temperature shift between treated and untreated runs at equal mass
  loss, tabulated against the untreated temperature (`curves.protection_curve`),
  smoothed by a Savitzky–Golay filter (window 15, order 2), held flat outside
  the measured 244–456 °C range;
- $\gamma(T) = \mathrm{clip}\!\left((T - T_{\mathrm{on}})/50\ \mathrm{°C},\,0,\,1\right)$
  is a **mechanism gate**: no effect below $T_{\mathrm{on}}$, full effect
  50 °C above it. $T_{\mathrm{on}} = 250$ °C for hydrocarbon oils, from the
  evaporation/degradation boundary of §3; $T_{\mathrm{on}} = 194$ °C for the
  ester jet oil, so that its measured +1 % run is reproduced;
- $g(d)$ is the **dose response**, $g(1) = 1$ by construction:
  $$
  g_{\mathrm{lin}}(d) = d,\qquad
  g_{\mathrm{sat}}(d) = \frac{d\,(1 + d_{1/2})}{d + d_{1/2}}\ \ (\text{ceiling } 1 + d_{1/2}),
  $$
  with $d$ in wt% and half-saturation dose $d_{1/2}$ (default 0.5 wt%).

Numerically, $T_b(\alpha)$ is obtained by interpolation on 400 conversion
levels; $T_t(\alpha)$ is forced non-decreasing (cumulative maximum) and
interpolated back onto the temperature grid. The residue is left unchanged.

**Why index the shift by temperature, not by conversion.** Indexing by
conversion was tried first. It hands the large early shift (+18 to +25 °C) to
whatever evaporates first, and so predicts that 1 wt% BHT would cut the Noack
of GTL base oil 4.1 cSt from 14.4 to 4.5 wt%. A radical scavenger cannot slow
evaporation, so that result is unphysical. Indexing by temperature with the
mechanism gate leaves Noack unchanged (14.43 → 14.41 wt%) and moves only the
high-temperature, oxidative part of the curve (T50 +17.8 °C, T90 +23.2 °C).

### 4.9 Blend mass balance

For a blend of components $c$ at mass fractions $x_c$ with individual Noack
$N_c$, the ideal-mixing estimate is

$$
\hat N_{\mathrm{blend}} = \sum_c x_c N_c, \qquad
\Delta N = N_{\mathrm{measured}} - \hat N_{\mathrm{blend}} .
$$

FT components use their own measured Noack (FT-4A 14.60, FT-4B 10.89, FT-8B
2.72 wt%); PAOs, which have none in the patent, use the power law at nominal
KV100 (PAO-4 14.97, PAO-8 2.39, PAO-25 0.12, PAO-40 0.03, PAO-100 0.003 wt%).
DI package and PPD (10.65 wt% together) are given zero, so $\Delta N$ is
their contribution plus any non-ideality.

**Excess model.** Let $x_{\mathrm{DI}}$ be the DI-package mass fraction and
$S_{\mathrm{base}} = \sum_c x_c N_c / \sum_c x_c$ the Noack of the base-oil
portion alone. Two forms are fitted to the measured $\Delta N$:

$$
\text{additive:}\quad \Delta N = x_{\mathrm{DI}}\, n_{\mathrm{DI}},
\qquad
\text{interaction:}\quad \Delta N = x_{\mathrm{DI}}\,\bigl(n_0 + n_1 S_{\mathrm{base}}\bigr),
$$

with $n_{\mathrm{DI}}, n_0, n_1 \ge 0$ (non-negative least squares). Both
vanish at $x_{\mathrm{DI}} = 0$, so a plain base-oil mix is never shifted, and
neither can make a blend less volatile than its components. Without the
constraint a two-parameter fit to five resampled blends can swing negative
at the ends of the range; the constraint removed a 2 wt% leave-one-out miss
on the least volatile blend. Fitted on all six blends: $n_{\mathrm{DI}} =
22.8$ wt%; $n_0 = 2.9$ wt%, $n_1 = 2.48$. The interaction form is the default.

PPD (a polymethacrylate) is treated as non-volatile. PAO Noack can
alternatively be taken from supplier datasheets (Chevron Phillips Synfluid
PAO 4: 13.3 wt%; PAO 8: 3.9 wt%; ASTM D5800 **[verify against current
technical data sheets]**); heavier grades use the power law either way.

---

## 5. Results

### 5.1 Base oils: viscosity explains volatility (§2–3, §5)

Leave-one-out on 15 GTL base oils:

| Model | MAE (wt%) | RMSE | $R^2$ |
|---|---|---|---|
| **Power law, KV100 only** | **1.51** | **1.75** | **0.981** |
| Gradient boosting (6 features) | 3.07 | 5.37 | 0.824 |
| Gaussian process, ARD (6 features) | 3.49 | 4.93 | 0.852 |
| Ridge (6 features) | 7.18 | 9.53 | 0.448 |
| Mean | 9.69 | 13.73 | −0.148 |

The ARD Gaussian process, given all six features, assigns 0.993 of its
relevance to KV100 and 0.007 to multicycloparaffins (§5). Residual
correlations of $\ln N$ about the power law: VI −0.005, paraffins −0.273,
monocycloparaffins +0.248, multicycloparaffins +0.424, pour point −0.543
(critical $|r| = 0.516$ at $n = 15$). Figures `1_parity.png`,
`2_power_law.png`, `4_feature_importance.png`.

### 5.2 Measured curves (§8)

| Curve | Fit | Points | β (°C/min) | $T_{\mathrm{main}}$ (°C) | $w_{\mathrm{main}}$ (°C) | $f_\ell$ | $R^2$ |
|---|---|---|---|---|---|---|---|
| Mobil Jet Oil | 5-parameter | 144 | 9.88 | 407.5 | 15.27 | 0.115 | 0.9995 |
| Mobil Jet Oil + 1 % BHT | 5-parameter | 118 | 9.94 | 422.2 | 12.74 | 0.113 | 0.9994 |
| Mineral engine oil | single step | 9 | 5 | 322.0 | 25.72 | — | 0.996 |
| Mineral engine oil | single step | 9 | 10 | 332.0 | 29.10 | — | 0.998 |
| Mineral engine oil | single step | 9 | 20 | 345.0 | 29.80 | — | 0.999 |
| Mineral engine oil | single step | 9 | 30 | 353.9 | 29.60 | — | 0.999 |
| Mineral engine oil | single step | 9 | 40 | 377.5 | 32.06 | — | 0.997 |

The jet oil's light shoulder (11.5 % of mass, ~90 °C before the main step)
is the volatile part of the formulation.

### 5.3 Prediction of held-out oils (§8)

Leave-one-out over 21 anchored oils, Noack scale, 90 % intervals:

| Model | Oils | MAE (wt%) | RMSE | $R^2$ | 90 % coverage |
|---|---|---|---|---|---|
| Mass balance (= power law on base oils) | 15 base | **1.54** | 1.85 | 0.979 | 0.93 |
| Mass balance, interaction excess | 6 blends | **0.63** | 0.74 | 0.960 | 1.00 |
| Mass balance, additive excess | 6 blends | 1.01 | 1.17 | 0.900 | 1.00 |
| Power law | 6 blends | 7.13 | 7.75 | −3.41 | 0.83 |
| SVR | 15 base | 3.57 | 7.17 | 0.687 | 0.93 |
| SVR | 6 blends | 3.87 | 4.02 | −0.18 | 0.83 |
| Random forest | 15 base | 4.27 | 9.24 | 0.480 | 0.87 |
| Random forest | 6 blends | 4.40 | 5.06 | −0.88 | 1.00 |
| **Mass balance, interaction** | **all 21** | **1.28** | 1.61 | 0.979 | 0.95 |
| Power law | all 21 | 3.14 | 4.43 | 0.839 | 0.905 |

On base oils the mass balance has no composition to use and *is* the power
law. On blends it is the only model with $R^2 > 0$; the regression engines,
which see only bulk KV100, VI and DI wt%, cannot represent a blend whose
viscosity comes from a heavy PAO and whose volatility comes from a light base
oil (§6.2). Example: the 10W-30 (GTL 8 + PAO 100), measured 3.65 wt%, held
out — mass balance 2.96 wt% (90 % PI 2.28–4.52), power law 0.75 wt%
(PI 0.30–4.84), SVR 9.75 wt% (PI 2.89–22.09).

Coverage on six blends is a coarse check: 1.00 means six of six, and one
miss would read 0.83.

### 5.4 Kinetics and the heating-rate shift (§6, §8)

| Conversion | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| $E_a$ KAS (kJ/mol) | 121.3 | 115.8 | 108.1 | 111.7 | 106.8 | 112.4 | 112.6 | 108.8 | 111.7 |
| $E_a$ FWO (kJ/mol) | 124.1 | 119.3 | 112.2 | 115.8 | 111.4 | 116.9 | 117.3 | 113.9 | 116.9 |

Mean $E_a$ 112.1 (KAS) and 116.4 kJ mol⁻¹ (FWO), ±6 % over conversion; fit
$R^2$ 0.86–0.97. The source paper's Coats–Redfern values (71.1, 72.5, 75.7,
75.7, 89.0 kJ mol⁻¹ at 5–40 °C min⁻¹) are about 30 % lower and rise 25 % with
heating rate (`5_kinetics.png`).

**Consistency check.** Fitted $T_{\mathrm{main}}$ against $\ln\beta$ gives
$k_\beta = 23.8$ °C ($R^2 = 0.89$ over five rates). The Kissinger relation of
§4.6 at $T_p = 332.0$ °C (605.2 K, the 10 °C min⁻¹ fit) predicts

| $E_a$ source | $dT_p/d\ln\beta$ predicted |
|---|---|
| KAS 112.1 kJ/mol | 24.9 °C |
| FWO 116.4 kJ/mol | 24.1 °C |
| Curve fits (direct) | 23.8 °C |

The curve model's heating-rate behaviour and the model-free kinetics are two
independent readings of Al-Bayaty Table 1; they agree within 4 %.

### 5.5 BHT (§7, §9)

Measured shift of 1 wt% BHT in Mobil Jet Oil, at matched mass loss:

| Mass loss | 1 % | 5 % | 25 % | 50 % | 75 % | 99 % |
|---|---|---|---|---|---|---|
| Untreated $T$ (°C) | 244.0 | 309.2 | 378.1 | 404.9 | 422.7 | 456.2 |
| Treated $T$ (°C) | 261.5 | 334.6 | 398.0 | 420.1 | 434.6 | 465.2 |
| Shift (°C) | +17.6 | +25.4 | +19.9 | +15.2 | +11.9 | +9.0 |

Peak +26.1 °C. Between 150 and 270 °C the treated oil is on average
0.20 wt% *heavier* than the untreated one (`curves.volatility_check`);
evaporation of a 1 % additive would make it ~1.0 wt% lighter. Treated
$T_{\mathrm{main}}$ is 14.7 °C higher (§5.2).

Simulation (§4.8) of 1 wt% BHT on the untreated jet oil, against the measured
treated run over the 1–99 % mass window: RMSE 0.065 wt% (max 0.22 wt%) from
the raw base curve; RMSE 1.73 wt% (max 2.88 wt%) from the sigmoid fit of the
base curve, the difference being the base-curve fit error the app starts from
(`7_bht_simulation.png`).

Simulated doses on anchored oils ($T_{\mathrm{on}} = 250$ °C,
$d_{1/2} = 0.5$ wt%; full table `bht_dose_table.csv`):

| Oil | BHT | Model | Noack | T50 (°C) | T90 (°C) |
|---|---|---|---|---|---|
| GTL base oil 4.1 cSt | 0 | — | 14.43 | 286.1 | 330.7 |
| | 1 % | measured shape | 14.41 | 303.9 | 353.9 |
| | 2 % | saturating / linear | 14.41 / 14.40 | 307.5 / 321.7 | 358.6 / 377.1 |
| 10W-30 (GTL 8 + PAO 100) | 0 | — | 3.65 | 316.4 | 361.0 |
| | 1 % | measured shape | 3.63 | 341.3 | 382.3 |
| | 2 % | saturating / linear | 3.63 / 3.62 | 346.2 / 366.1 | 386.5 / 403.6 |

Only the 1 % rows rest on measurement; at 2 % the two dose models differ by
14–20 °C, which is the size of what one measured dose leaves open.

### 5.6 Blend mass balance (§4)

| Blend | Measured | $\sum x_c N_c$ | Excess $\Delta N$ | Explained |
|---|---|---|---|---|
| 0W-20: GTL 4 + PAO 40 | 14.36 | 10.72 | 3.64 | 75 % |
| 10W-30: GTL 8 + PAO 100 | 3.65 | 2.14 | 1.51 | 59 % |
| 0W-20 all-PAO: PAO 4 + PAO 8 | 7.19 | 6.14 | 1.05 | 85 % |
| 0W-20: GTL 4 + PAO 25 | 13.77 | 10.22 | 3.55 | 74 % |
| 5W-30: GTL 4 + PAO 100 | 9.60 | 7.20 | 2.40 | 75 % |
| 0W-20 all-GTL: GTL 4 + GTL 8 | 8.86 | 6.82 | 2.04 | 77 % |

The excess is positive for every blend, mean 2.36 wt%, and it tracks the
volatility of the base-oil portion: largest for the two GTL 4 blends
(3.6 wt%, $S_{\mathrm{base}} \approx 11.5$–12 wt%), smallest for the GTL 8
blend (1.5 wt%, $S_{\mathrm{base}} = 2.4$ wt%).

Leave-one-blend-out (each blend predicted from the other five; component
Noack values are data, not targets):

| Excess model | PAO Noack from | MAE (wt%) | RMSE | Worst blend |
|---|---|---|---|---|
| **interaction** | power law | **0.56** | 0.68 | 1.25 |
| interaction | datasheet | 0.67 | 0.84 | 1.67 |
| additive | power law | 1.00 | 1.16 | 1.58 |
| additive | datasheet | 1.06 | 1.26 | 1.92 |

Per blend (interaction, power law), predicted − measured: 0W-20 GTL 4 +
PAO 40 −0.47; 10W-30 −0.84; all-PAO 0W-20 +1.25; GTL 4 + PAO 25 −0.49;
5W-30 −0.04; all-GTL 0W-20 +0.26 wt%. The all-PAO blend is the largest miss
under every variant; it is also the blend whose composition is uncertain
(§2.1) and whose components have no measured Noack. Its measured excess is
1.05 wt%, where the fitted form expects about 2.1 wt% at its base-oil
volatility. Datasheet PAO values do not help: they raise its component sum
and shrink its measured excess to 0.71 wt%. With two parameters fitted on six blends and all six at one DI
treat rate, these figures validate the form within that design space only.

---

## 6. Chemistry of the results

### 6.1 Why viscosity alone predicts the volatility of GTL base oils

Within one manufacturing route, viscosity and volatility are two readouts of
the same quantity: the molecular-weight distribution. GTL base oils are
nearly pure iso-paraffins with a small, similar monocycloparaffin content;
cut by viscosity, a higher-viscosity cut is simply heavier molecules, which
have lower vapour pressure. The structural variables the patents emphasise
(mono- vs multi-cycloparaffins) change both viscosity and volatility, but at
0–2.6 % multicycloparaffins their effect on volatility *at fixed viscosity* is
below the noise of 15 oils (§5.1). The patents' claim that multicyclo-
paraffins raise Noack is consistent in sign with the data (+0.424) but not
resolvable; testing it needs Noack on high-naphthene oils such as
Comparative Examples 20 and 21.

### 6.2 Why blends break the law

KV100 of a blend is a (logarithmic) average dominated by the heavy PAO; Noack
is dominated by the light base oil. A 5W-30 of 66 % 4.4 cSt GTL + 23 %
PAO-100 has bulk KV100 11.3 cSt — the viscosity of a base oil with Noack
~1 wt% — yet loses 9.6 wt%, close to the 7.2 wt% its GTL fraction alone
carries (§5.6). The mass balance shows the blends behave nearly as a
superposition of their components, plus a consistent excess of 1–3.6 wt%.
The excess is largest when the light base oil dominates (0W-20 with GTL 4) and
smallest with GTL 8 or PAO. The interaction form captures this as
$\Delta N \approx x_{\mathrm{DI}}(2.9 + 2.48\,S_{\mathrm{base}})$: at 10.35 wt%
DI the blend loses about 0.3 wt% plus a further 26 % of what its base-oil
portion would lose on its own. Two mechanisms would produce a term that
scales with base-oil volatility, and the data cannot separate them:
(i) the DI package's diluent oil co-evaporates more readily from a light
matrix; (ii) a mole-fraction effect: dispersants and detergents add mass
but, at molecular weights of thousands, few moles, so the light base oil
evaporates as though less diluted than its mass fraction says (Raoult's law
acts on mole fractions, the mass balance on mass fractions)
**[hypothesis; verify]**. Measuring the Noack of the DI package alone, and
of one blend at a second DI treat rate, would separate the constant from the
proportional part.

### 6.3 What the activation energy says about mechanism

The mineral oil, under helium, gives $E_a \approx 110$–$120$ kJ mol⁻¹, nearly
constant from 10 to 90 % conversion. That magnitude is close to the
vaporisation enthalpy of C₂₀–C₂₅ paraffins (≈ 100–120 kJ mol⁻¹, e.g.
*n*-eicosane ≈ 102 kJ mol⁻¹ at 298 K) and far below the apparent activation
energy of C–C bond scission in paraffin pyrolysis (typically
≳ 200 kJ mol⁻¹) **[verify both values]**. The mass loss of this oil in inert
gas at 200–450 °C is therefore controlled by **evaporation**, not cracking,
in agreement with the paper's description of "loss in volatility followed by
thermal decomposition" and with the 275–300 °C degradation onset reported for
engine oils (§3). It also explains why Coats–Redfern values drift with heating
rate: fitting a reaction-order model to an evaporation process forces the
reaction order and $E$ to absorb heating-rate effects (thermal lag, and the
different sample masses, 18.6–51.1 mg, used at different rates).

The Kissinger agreement (§5.4) means the simulator's heating-rate correction
is not an arbitrary constant: it follows from the measured activation energy.

### 6.4 How BHT delays mass loss, and why the effect fades

Hydrocarbon and ester oils oxidise by a radical chain **[standard scheme;
cite e.g. a lubricant-oxidation review]**:

$$
\begin{aligned}
&\text{initiation:} && \mathrm{RH} \rightarrow \mathrm{R^\bullet}\\
&\text{propagation:} && \mathrm{R^\bullet} + \mathrm{O_2} \rightarrow \mathrm{ROO^\bullet}\quad(\text{fast})\\
& && \mathrm{ROO^\bullet} + \mathrm{RH} \rightarrow \mathrm{ROOH} + \mathrm{R^\bullet}\quad(\text{rate-limiting})\\
&\text{branching:} && \mathrm{ROOH} \rightarrow \mathrm{RO^\bullet} + {}^\bullet\mathrm{OH}\quad(\text{dominant at high } T)\\
&\text{inhibition:} && \mathrm{ArOH} + \mathrm{ROO^\bullet} \rightarrow \mathrm{ArO^\bullet} + \mathrm{ROOH}\\
& && \mathrm{ArO^\bullet} + \mathrm{ROO^\bullet} \rightarrow \text{non-radical products}
\end{aligned}
$$

BHT (ArOH) donates its phenolic hydrogen to a peroxyl radical faster than the
oil's own C–H bonds do. The resulting phenoxyl radical is stabilised by
delocalisation into the ring and sterically shielded by the two *ortho*
*tert*-butyl groups, so it does not restart chains; it traps a second peroxyl
radical, giving a stoichiometric factor of about two radicals per molecule
**[verify]**. Each molecule is destroyed in the process.

The measured protection curve fits this picture:

- **It is positive from the first percent of mass loss** (+17.6 °C at 244 °C),
  so oxidation contributes to the jet oil's mass loss from the start. That
  only happens if oxygen is present in the purge gas; the workbook does not
  say, and the interpretation depends on it.
- **It peaks early (+25 °C at ~5 % loss) and decays to +9 °C at burnout**: the
  inhibitor is consumed. With more mass lost, more radicals have been
  trapped, less BHT remains, and the later stages are less protected.
- **The additive is not simply boiling off.** BHT boils at ≈ 265 °C, inside
  the 150–270 °C window where the treated oil is *heavier* (+0.20 wt%) than
  the untreated one. If 1 % BHT evaporated it would be ~1 wt% lighter. The
  additive is retained in the oil long enough to act chemically. Loss of BHT
  by evaporation at higher temperatures may still contribute to the decay;
  one pair cannot separate the two.

A gate in temperature (§4.8) is what makes the effect transferable to other
oils without contradiction: it keeps the antioxidant off evaporation, where it
has no mechanism to act, and applies it to the temperature range where oils
degrade.

### 6.5 The ester turbine oil versus hydrocarbon oils

The jet oil loses almost nothing by 250 °C (0.04 wt%) and has its main step at
407 °C, about 75 °C above the mineral oil and 60–155 °C above the GTL base
oils. This is the expected consequence of a high-molecular-weight polyol-ester
base without β-hydrogens (§2.5): low vapour pressure and no low-temperature
elimination route. Its 11.5 % light shoulder, ~90 °C ahead of the main step,
is most likely its additive system and any lighter ester components
**[speculative without the formulation]**.

---

## 7. Limitations and threats to validity

1. **Single-point training data.** 21 training oils supply one number each;
   their curve *shape* is a prior taken from three measured curves at
   ~10 °C min⁻¹. The width prior combines a hydrocarbon oil (29.1 °C) and an
   ester oil (17.1–20.3 °C); its value is a median of three, not a
   population estimate.
2. **Noack as a ramp reading** (§3). Fitted $T_{\mathrm{main}}$ of patent oils
   is "the ramp location that reproduces D6375 Noack", not a measured peak.
3. **Blends rest on six oils with one DI package at one treat rate.** The
   mass balance predicts them to 0.56–0.63 wt% (§5.3, §5.6), but its excess
   term has two parameters fitted on those six, the package is undisclosed,
   and its scaling with DI treat rate is assumed. A blend with a viscosity
   modifier (olefin copolymer) or an ester co-base is outside what was
   trained.
4. **One BHT dose, one oil, one run each.** The dose response beyond 1 wt% is
   assumed; transfer from an ester to a hydrocarbon oil is untested; run-to-run
   repeatability of oil TGA ($T_{\max}$ within ±2 °C, Rostek & Babiak 2017) is
   inside the measured shift. The purge gas is unknown.
5. **The mechanism gate** ($T_{\mathrm{on}}$ = 250 °C, 50 °C width) is set from
   a literature temperature range, not fitted, and is exposed as a setting.
6. **Heating-rate data** come from one mineral oil with sample masses varying
   1.8-fold between rates; thermal lag is confounded with kinetics.
7. **Patent data quality.** The all-PAO 0W-20 appears twice with different
   stated compositions (§2.1); one patent family republishes the same examples
   under different numbers, and rows were de-duplicated on measured values.
8. **PAO volatility** in the mass balance is estimated from the GTL law, not
   measured; this matters for PAO-4 and PAO-8 only. Supplier datasheet values
   (13.3 and 3.9 wt%) are offered as an alternative and change the blend MAE
   from 0.56 to 0.67 wt%.

Data that would remove the largest uncertainties, in order of value:
(i) TGA Noack of the DI package and of a high-naphthene Group III oil;
(ii) BHT at 0.25, 0.5 and 2 wt% in the same oil, and one hydrocarbon oil with
and without BHT, all in a recorded atmosphere; (iii) full multi-rate curves for
a GTL base oil to replace the shape prior.

---

## 8. Reproducibility

```
python -m venv .venv && .venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python analysis/run.py          # all numbers and figures (~2 min)
.venv\Scripts\streamlit run simulator/app.py  # interactive simulator
```

| Item | Where |
|---|---|
| All source data, with names and sources | `src/datasets.py` |
| Curve model, fits, anchoring, ensembles | `src/curve_params.py` |
| BHT model | `src/additives.py` |
| Blend mass balance, component library | `src/blending.py` |
| Isoconversional kinetics | `src/kinetics.py` |
| Protection curve, smoothing, DTG | `src/curves.py` |
| Vendor-file reader (paired runs) | `src/io_tga.py` |
| Numbers cited as §n | `analysis/results/report.txt` |
| Tables | `analysis/results/*.csv` |
| Figures 1–7 | `analysis/figures/*.png` |

Random seeds are fixed (`--seed 0`; bootstrap seed 200).

---

## 9. Sources

Used directly (data or statements traced in the code):

1. Chevron U.S.A. Inc., *Lubricating base oils with high monocycloparaffins
   and low multicycloparaffins* (title as printed in the header **[verify]**), US 7,083,713 B2 (same examples as
   US 7,282,134 B2 and WO 2005/066319).
2. Chevron U.S.A. Inc., *Fischer-Tropsch derived lubricant base oil and
   polyalphaolefin blends* (title as filed **[verify]**), US 7,476,645 B2.
   Tables VI–IX; Example 2 names the PAO products and the DI/PPD treat rates.
3. S. A. Al-Bayaty, *Kinetic studies on thermal degradation of automotive
   lubricant oils and estimation soot content by TGA*, Wasit J. Sci. Med.
   8(1) (2015) 42–51. Table 1; experimental conditions.
4. E. Rostek, M. Babiak, *Thermogravimetric analysis in the synthetic engine
   oil 5W-30*, Combustion Engines 170(3) (2017) 188–192,
   doi:10.19206/CE-2017-332. Mass-loss regimes; repeatability; summary of
   Lehrle et al.
5. ExxonMobil, *Mobil Jet Oil II* product data sheet (KV100 5.1 mm² s⁻¹;
   MIL-PRF-23699 STD approval).
6. ASTM D5800 (Noack, evaporation loss); ASTM D6375 (TGA Noack); ASTM D5967
   (soot by TGA).
7. Chevron Phillips Chemical, Synfluid® PAO 4 cSt and PAO 8 cSt typical
   properties (Noack 13.3 and 3.9 wt%, ASTM D5800), as listed by the
   distributor ChemPoint; ExxonMobil SpectraSyn™ 4, Noack < 14.0 wt%
   **[verify against the manufacturers' current technical data sheets]**.
   Used only for the optional "datasheet" PAO source in §4.9.

Not yet harvested: WO 2005/066314 A1 (finished lubricants, Table IV). The
available PDF is a scan without a text layer.

To be added for statements marked **[verify]**: a source for Pt/SAPO-11
hydroisomerisation chemistry; PAO manufacture; DI package composition;
vaporisation enthalpies of C₂₀–C₂₅ paraffins (NIST Chemistry WebBook);
paraffin pyrolysis activation energies; hindered-phenol antioxidant
mechanism and stoichiometric factor; the Kissinger method (Kissinger, Anal.
Chem. 1957); KAS and FWO methods; the original Lehrle et al. study.
