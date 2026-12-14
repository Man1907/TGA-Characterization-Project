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
   7.16 wt% on average and in every case (§4). Twelve blends from two patents
   (three different DI packages) were checked against a mass balance in which
   each component evaporates at its own volatility. The components explain
   29–92 % of each blend's Noack, and the excess is positive in all twelve (§4b).
   **The excess depends on which DI package is used:** per unit DI it is
   2.0–2.6 wt% for one package and 6.5–35 wt% for another, so a single
   "DI excess" cannot be transferred between packages. Fitted package by
   package, component sum plus a non-negative excess predicts held-out blends
   with MAE 0.42 wt% (leave-one-blend-out, 11 blends whose package has other
   blends). For a package never seen, the error rises to 1.8 wt% (worst
   3.7). Inside the full bootstrap pipeline the mass balance reaches 0.66 wt%
   on 12 blends, against 6.7 wt% for the viscosity law and 3.1 wt% for the
   best machine-learning model (§8). Within each package the DI treat rate
   never varies, so the scaling with treat rate is still assumed.
3. **A logistic curve model with one anchored parameter per oil** reproduces
   every measured Noack exactly (max error $10^{-7}$ wt%, §8), fits the real
   multi-point curves with $R^2 = 0.996$–$0.9995$, and carries calibrated
   uncertainty: 90 % prediction intervals cover 92.6 % of held-out oils with
   the mass-balance engine and 91.7 % with the power law (§8).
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
| 0W-20 all-GTL engine oil: GTL 4.4 (DI package B) | Fully synthetic PCMO | WO 2005/066314, Table IV, Ex. 6 | 6.366 | 165 | 11.00 |
| 5W-20 all-GTL engine oil: GTL 6.3 (DI package C) | Fully synthetic PCMO | Ex. 8 | — | — | 3.1 |
| 5W-30 all-GTL engine oil: GTL 6.3 + GTL 9.8 (DI package C) | Fully synthetic PCMO | Ex. 9 | — | — | 2.9 |
| 10W-30 all-GTL engine oil: GTL 6.3 + GTL 9.8 (DI package C) | Fully synthetic PCMO | Ex. 10 | — | — | 2.0 |
| 10W-50 engine oil: GTL 6.3 + Group II 600R + OCP VI improver | Part-synthetic PCMO | Ex. 11 | 17.05 | 157 | 6.24 |
| 15W-50 engine oil: GTL 6.3 + Group II 600R + OCP VI improver | Part-synthetic PCMO | Ex. 12 | 19.07 | 149 | 6.31 |
| Mobil Jet Oil (aviation turbine oil), ± 1 % BHT | Synthetic ester gas-turbine oil, MIL-PRF-23699 class | supplied data (`data/jet_oil.xlsx`) | not recorded¹ | — | — |
| Mineral gasoline-engine oil (Jumbo Oils) | Fresh mineral automotive engine oil | Al-Bayaty 2015 | not reported | — | — |

PCMO = passenger-car motor oil. ¹ The workbook does not name the grade. If it
is Mobil Jet Oil II, the manufacturer's datasheet gives KV100 5.1 mm² s⁻¹,
27.6 mm² s⁻¹ at 40 °C, and approval to MIL-PRF-23699 STD.

**A data note on the all-PAO 0W-20.** US 7,476,645 Table VIII, column 1,
prints "FT-4A 31.83 wt%, PAO-8 57.52 wt%". Table IX gives the all-PAO 0W-20
as "PAO-4 31.83 wt%, PAO-8 57.52 wt%", and every measured property of the two
columns is identical (KV100 7.555, VI 145, Noack 7.19, CCS 5534 cP, MRV
11,768 cP); only the HFRR wear results differ. The text says Table VIII's
blends are at least 70 wt% FT oil, which a 31.83 wt% FT-4A column would break
either way, while Table IX and its text call the sample all-PAO. The same
sample is reported twice and "FT-4A" in Table VIII is read here as a misprint
for PAO-4. With the other reading, leave-one-blend-out MAE moves from 0.42 to
0.49 wt% (§5.6).

**WO 2005/066314 Table IV** (a scanned document, read from the page images)
names its base oils by that application's example numbers and Chevron sample
IDs. Matched against the sample IDs in US 7,282,134: "Example 2" (NGQ9608,
KV100 4.415, VI 147) is US 7,282,134 Example 6 (FT-4B), and "Example 5"
(NGQ9988) is Example 11. "Example 4" carries the ID NGQ9998, which appears in
no table. WO Table III's Example 4 is NGQ9941, US 7,282,134 Example 10
(Noack 2.8 wt%), and that value is used **[ID mismatch in the source]**. Two
non-patent oils complete the compositions: Chevron GTL Base Oil 9.8 (KV100
9.83, VI 163; no Noack published, power-law estimate 1.39 wt%) and Chevron
600R (Group II, Noack 2 wt% by CEC-L-40 on the Chevron data sheet). Example 7
reports no Noack and is not used.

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
at 250 °C (power-law estimate 0.03 and 0.003 wt%, §5.6). The manufacturer's
2015 Synfluid brochure gives the 1-decene (C10) PAO 4 cSt as KV100 3.8 cSt,
Noack 13.6 wt%, and the C10 PAO 8 cSt as KV100 7.8 cSt, Noack 3.8 wt%. These
are the grades of the patent's era; the later C12-based "HVI" grades are
less volatile. No Noack is published for the 25–100 cSt grades.

### 2.4 Formulated engine oils

Each US 7,476,645 blend is base oil(s) + PAO + 10.35 wt% of an unnamed "standard passenger
car detergent-inhibitor (DI) additive package" + 0.3 wt% pour-point
depressant (PPD); no viscosity-index improver was added (US 7,476,645,
Example 2). A passenger-car DI package generally contains overbased calcium
or magnesium sulfonate/phenate detergents (the source of sulphated ash),
polyisobutylene-succinimide dispersants, zinc dialkyldithiophosphate (ZDDP)
antiwear agent, aminic and/or phenolic antioxidants, and friction modifiers,
delivered in a mineral **diluent (carrier) oil** **[verify typical package
composition]**. The diluent is the most volatile part of the package and is
the likely origin of the blend excess found in §5.6.

WO 2005/066314 (the same applicant, the same GTL base oils) blends seven
engine oils with three commercial passenger-car packages: "PCMO DI Pkg. #1"
at 10.35 wt% (taken here to be the US 7,476,645 package, called **A**; same
treat rate and PPD), #2 at 13.4 wt% (**B**) and #3 at 11.3 wt% (**C**). The
10W-50 and 15W-50 also carry 10 wt% of an olefin-copolymer (OCP)
viscosity-index improver (VII), which is sold as a polymer in a light diluent
oil.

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

**Validation** is leave-one-out: each of the 27 oils is held out, the full
bootstrap ensemble is rebuilt on the other 26, and the held-out Noack is
predicted (§8). Three WO blends have no printed KV100 or VI. The regression
engines and the power law cannot predict them, so those engines are scored
on 24 oils.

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

GTL components use their own measured TGA Noack (FT-4A 14.60, FT-4B 10.89,
GTL 6.3 #10 2.80, #11 3.19, FT-8B 2.72 wt%). PAO 4 and PAO 8 use the
manufacturer's values (13.6 and 3.8 wt%, §2.3); the heavier PAOs, which have
none, use the power law at nominal KV100 (PAO-25 0.12, PAO-40 0.03, PAO-100
0.003 wt%). The power law also gives GTL 9.8 (1.39 wt%), and Chevron 600R
uses its data sheet (2 wt%, CEC-L-40). DI package, VII and PPD are given zero,
so $\Delta N$ is their contribution plus any non-ideality.

**Excess model.** Let $x_{\mathrm{DI}}$ and $x_{\mathrm{VII}}$ be the
DI-package and VII mass fractions, $p$ the DI package, and
$S_{\mathrm{base}} = \sum_c x_c N_c / \sum_c x_c$ the Noack of the base-oil
portion alone. The excess is

$$
\Delta N = x_{\mathrm{DI}}\, f_p(S_{\mathrm{base}}) + x_{\mathrm{VII}}\, n_{\mathrm{VII}},
\qquad
f_p = n_{0,p} \ \ \text{(additive)},\quad
f_p = n_{0,p} + n_{1,p} S_{\mathrm{base}} \ \ \text{(interaction)},
$$

with every coefficient $\ge 0$, all fitted jointly by non-negative least
squares. In the interaction form a package gets the slope $n_{1,p}$ only if
at least four training blends carry it; in practice only package A does. Both
forms vanish at $x_{\mathrm{DI}} = x_{\mathrm{VII}} = 0$, so a plain base-oil
mix is never shifted, and neither can make a blend less volatile than its
components. Without the constraint a two-parameter fit to five resampled
blends can swing negative at the ends of the range.

Fitted on all twelve blends (interaction, the default):

| Term | Fitted value | Blends |
|---|---|---|
| Package A | $x_{\mathrm{DI}}(2.1 + 2.47\,S_{\mathrm{base}})$ | 8 |
| Package B | $x_{\mathrm{DI}} \times 12.0$ | 1 |
| Package C | $x_{\mathrm{DI}} \times 2.3$ | 3 |
| OCP VII | $x_{\mathrm{VII}} \times 35.3$ | 2 |
| Unknown package | $x_{\mathrm{DI}} \times 11.0$ (mean of A, B, C) | — |

$n_{\mathrm{VII}} = 35$ wt% means the VII concentrate behaves as if a third
of it evaporated by 250 °C, consistent with a polymer delivered in light
diluent oil **[hypothesis; the two blends cannot separate it from package A's
term]**. For a package with no training blends, the mean of the fitted
packages' average $f_p$ is used. Leave-one-package-out testing (§5.6) shows
what that costs.

PPD (a polymethacrylate) is treated as non-volatile. The PAO source can be
switched to the power law at nominal KV100 (PAO-4 14.97, PAO-8 2.39 wt%).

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

Leave-one-out over 27 anchored oils, Noack scale, 90 % intervals. Three WO
blends have no KV100/VI, so the KV-based engines see 9 blends; the mass
balance is shown on both sets:

| Model | Oils | MAE (wt%) | RMSE | $R^2$ | 90 % coverage |
|---|---|---|---|---|---|
| Mass balance (= power law on base oils) | 15 base | **1.53** | 1.77 | 0.981 | 0.93 |
| SVR | 15 base | 3.54 | 7.45 | 0.662 | 0.93 |
| Random forest | 15 base | 4.41 | 9.14 | 0.491 | 0.87 |
| **Mass balance, interaction excess** | **12 blends** | **0.66** | 0.91 | 0.949 | 0.92 |
| Mass balance, additive excess | 12 blends | 0.71 | 0.97 | 0.941 | 1.00 |
| Mass balance, interaction excess | 9 blends with KV100 | 0.85 | — | — | 0.89 |
| Power law | 9 blends with KV100 | 6.73 | 7.19 | −3.53 | 0.89 |
| SVR | 9 blends with KV100 | 3.11 | 3.54 | −0.10 | 0.89 |
| Random forest | 9 blends with KV100 | 3.14 | 4.00 | −0.41 | 1.00 |
| **Mass balance, interaction** | **all 27** | **1.14** | 1.45 | 0.979 | 0.93 |
| Power law | all 24 | 3.48 | 4.62 | 0.802 | 0.92 |

On base oils the mass balance has no composition to use and *is* the power
law. On blends it is the only model with $R^2 > 0$; the regression engines,
which see only bulk KV100, VI and DI wt%, cannot represent a blend whose
viscosity comes from a heavy PAO or a VI improver and whose volatility comes
from a light base oil (§6.2). Example: the 10W-30 (GTL 8 + PAO 100), measured
3.65 wt%, held out: mass balance 2.99 wt% (90 % PI 2.27–5.81), power law
0.79 wt%, SVR 10.3 wt%, random forest 7.2 wt%.

Coverage on 9–12 blends is a coarse check: each miss moves it by 0.08–0.11.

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

PAO 4 and PAO 8 from the manufacturer's datasheet. "Per unit DI" is
$\Delta N / x_{\mathrm{DI}}$; it is not defined for the two VII blends.

| Blend | Pkg | DI wt% | Measured | $\sum x_c N_c$ | Excess $\Delta N$ | Per unit DI | Explained |
|---|---|---|---|---|---|---|---|
| 0W-20: GTL 4 + PAO 40 | A | 10.35 | 14.36 | 10.72 | 3.64 | 35.2 | 75 % |
| 10W-30: GTL 8 + PAO 100 | A | 10.35 | 3.65 | 2.14 | 1.51 | 14.6 | 59 % |
| 0W-20 all-PAO: PAO 4 + PAO 8 | A | 10.35 | 7.19 | 6.51 | 0.68 | 6.5 | 91 % |
| 0W-20: GTL 4 + PAO 25 | A | 10.35 | 13.77 | 10.22 | 3.55 | 34.3 | 74 % |
| 5W-30: GTL 4 + PAO 100 | A | 10.35 | 9.60 | 7.20 | 2.40 | 23.2 | 75 % |
| 0W-20 all-GTL: GTL 4 + GTL 8 | A | 10.35 | 8.86 | 6.82 | 2.04 | 19.7 | 77 % |
| WO 0W-20: GTL 4.4 | B | 13.4 | 11.00 | 9.40 | 1.60 | 12.0 | 85 % |
| WO 5W-20: GTL 6.3 | C | 11.3 | 3.10 | 2.83 | 0.27 | 2.4 | 91 % |
| WO 5W-30: GTL 6.3 + GTL 9.8 | C | 11.3 | 2.90 | 2.67 | 0.23 | 2.0 | 92 % |
| WO 10W-30: GTL 6.3 + GTL 9.8 | C | 11.3 | 2.00 | 1.71 | 0.29 | 2.6 | 86 % |
| WO 10W-50: GTL 6.3 + 600R + 10 % VII | A | 10.35 | 6.24 | 1.97 | 4.27 | — | 32 % |
| WO 15W-50: GTL 6.3 + 600R + 10 % VII | A | 10.35 | 6.31 | 1.84 | 4.47 | — | 29 % |

The excess is positive for every blend. Within package A it tracks the
volatility of the base-oil portion: largest for the two GTL 4 blends
(3.6 wt%, $S_{\mathrm{base}} \approx 11.5$–12 wt%), smallest for the PAO and
GTL 8 blends. **Between packages it differs by an order of magnitude.**
Package B on the GTL 4.4 base oil adds 12 wt% per unit DI; package A on
similar GTL 4 blends adds 20–35. Package C adds 2.0–2.6 on GTL 6.3 blends,
where package A's fitted form would expect about 10. The 10 % VII adds about
2.6–2.8 wt% beyond package A's own excess.

Two held-out tests (component Noack values are data, not targets):

- *within package*: leave-one-blend-out, each blend predicted from the
  other eleven, with its package still represented (11 blends; package B
  has only one blend and cannot be tested this way);
- *unknown package*: every blend of one package is held out at once and
  predicted as an unknown package, from the mean excess of the others.

| Excess model | PAO Noack from | MAE within | RMSE within | Worst within | MAE unknown pkg | Worst unknown pkg |
|---|---|---|---|---|---|---|
| **interaction** | datasheet | **0.42** | 0.65 | 1.72 | 1.78 | 3.73 |
| interaction | power law | 0.51 | 0.81 | 2.24 | 1.81 | 3.73 |
| additive | datasheet | 0.63 | 0.94 | 1.95 | 1.82 | 3.73 |
| additive | power law | 0.68 | 1.04 | 2.37 | 1.84 | 3.73 |

Per blend (interaction, datasheet), within package, predicted − measured:
the six US blends −0.61, −0.86, +1.72 (all-PAO), −0.61, −0.13, +0.16; the
package C blends −0.01, +0.05, −0.04; the VII blends ±0.24 wt%. Treated as an
unknown package, package C blends come out 1.4–1.5 wt% too high and the VII
blends 3.5–3.7 too low (their VII term is lost with package A).

The all-PAO blend is still the largest within-package miss. Its measured
excess (0.68 wt%) is the smallest of package A, and its composition is the
uncertain one (§2.1). Read as Table VIII prints it, the within MAE becomes
0.49 wt%, so the reading matters less than the blend itself. Datasheet PAO
values are now the default: they are manufacturer figures, and they lower
the MAE from 0.51 to 0.42 wt%.

What these tests support: inside a known package, at the treat rate it was
measured at, the blend Noack is predicted to about 0.4–0.5 wt%. For an
unknown package the honest error is about 2 wt%, worst case near 4.
Treat-rate scaling is untested in every package.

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
superposition of their components, plus an excess that depends on the
additive package. For package A the excess is largest when the light base
oil dominates (0W-20 with GTL 4) and smallest with GTL 8 or PAO. The
interaction form captures this as
$\Delta N \approx x_{\mathrm{DI}}(2.1 + 2.47\,S_{\mathrm{base}})$: at 10.35 wt%
DI the blend loses about 0.2 wt% plus a further 26 % of what its base-oil
portion would lose on its own. Package C adds only 0.3 wt% at 11.3 wt% DI.
Commercial packages differ in diluent-oil content and grade, and the
light-end content of the diluent is the most direct explanation for a
tenfold spread **[hypothesis; the patents do not disclose package
composition]**. Two mechanisms would produce a term that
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

1. **Single-point training data.** 27 training oils supply one number each;
   their curve *shape* is a prior taken from three measured curves at
   ~10 °C min⁻¹. The width prior combines a hydrocarbon oil (29.1 °C) and an
   ester oil (17.1–20.3 °C); its value is a median of three, not a
   population estimate.
2. **Noack as a ramp reading** (§3). Fitted $T_{\mathrm{main}}$ of patent oils
   is "the ramp location that reproduces D6375 Noack", not a measured peak.
3. **Blends rest on twelve oils, three DI packages, each at one treat rate.**
   Within a known package the mass balance predicts them to 0.42 wt%
   (§5.6), but the packages are undisclosed, and package B has a single
   blend. Package A in the WO blends is assumed to be the US 7,476,645
   package. Scaling with DI treat rate is assumed. For an unknown package the
   error is about 1.8 wt% (worst 3.7). The VII term rests on two blends with
   the same VII level, and an ester co-base is outside what was trained.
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
   WO 2005/066314 is a scan read by eye, and one of its sample IDs (NGQ9998)
   matches no table (§2.1).
8. **Component volatility not measured by TGA.** PAO 4 and PAO 8 use
   manufacturer values measured by ASTM D5800 (the Noack evaporator), not
   D6375; Chevron 600R uses CEC-L-40; GTL 9.8 and the heavy PAOs use the GTL
   power law. Switching the PAOs to the power law moves the within-package
   MAE from 0.42 to 0.51 wt%.

Data that would remove the largest uncertainties, in order of value:
(i) TGA Noack of a DI package alone, and of one blend at a second treat rate
of the same package; TGA Noack of a high-naphthene Group III oil;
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
7. Chevron Phillips Chemical, *Synfluid® PAO: designed for extreme
   performance* (brochure, 2015), cpchem.com. C10-based PAO 4 cSt: KV100 3.8,
   VI 124, Noack 13.6 wt%; C10 PAO 8 cSt: KV100 7.8, VI 138, Noack 3.8 wt%.
   Default PAO source of §4.9. (Distributor listings give 13.3 and 3.9 wt%.)
8. Chevron U.S.A. Inc., *Fischer-Tropsch derived base oils, finished
   lubricants* (title as filed **[verify]**), WO 2005/066314 A1. Table IV,
   Examples 6 and 8–12 (pages 48–50 of the scan); text page 48 for GTL Base
   Oil 9.8 and the Group II oils.
9. Chevron, *Chevron Neutral Oil 600R* technical data sheet (Noack 2 wt%,
   CEC-L-40-A-93; Group II). KV100 about 11.9 cSt **[verify]**; KV100 is not
   used by the mass balance.

To be added for statements marked **[verify]**: a source for Pt/SAPO-11
hydroisomerisation chemistry; PAO manufacture; DI package composition;
vaporisation enthalpies of C₂₀–C₂₅ paraffins (NIST Chemistry WebBook);
paraffin pyrolysis activation energies; hindered-phenol antioxidant
mechanism and stoichiometric factor; the Kissinger method (Kissinger, Anal.
Chem. 1957); KAS and FWO methods; the original Lehrle et al. study.
