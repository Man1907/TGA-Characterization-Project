#!/usr/bin/env python3
"""
Lubricant TGA prediction. One command, metrics and graphs.

    python analysis/run.py                (from the repo root, or anywhere)

Writes analysis/results/*.csv, analysis/results/report.txt and
analysis/figures/*.png.
"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from src import datasets as D, evaluate as E, figures as F, kinetics as K
from src import curves as C, models as M, curve_params as CP, additives as A
from src import blending as B

pd.set_option("display.width", 200)
LINE = "=" * 72


def section(t, fh):
    for s in ("", LINE, t, LINE):
        print(s); fh.write(s + "\n")


def say(s, fh):
    print(s); fh.write(str(s) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jet-oil", default=str(ROOT / "data" / "jet_oil.xlsx"))
    ap.add_argument("--outdir", default=str(HERE / "results"))
    ap.add_argument("--figdir", default=str(HERE / "figures"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    Path(a.outdir).mkdir(exist_ok=True); Path(a.figdir).mkdir(exist_ok=True)
    figs = []

    with open(Path(a.outdir) / "report.txt", "w") as fh:
        # ---------------------------------------------------------- 1
        section("1. DATA", fh)
        oils = D.base_oils(True); bl = D.blends()
        say(f"base oils with TGA Noack : {len(oils)}  (sources: "
            f"{', '.join(sorted(oils.source.unique()))})", fh)
        say(f"formulated blends        : {len(bl)}", fh)
        say(f"Noack range              : {oils.noack_wt_pct.min():.2f} to "
            f"{oils.noack_wt_pct.max():.2f} wt%  (sd {oils.noack_wt_pct.std():.2f})", fh)
        say(f"features                 : {', '.join(M.FEATURES)}", fh)

        # ---------------------------------------------------------- 2
        section("2. NOACK PREDICTION, leave-one-out on 15 base oils", fh)
        tbl, preds = E.compare(oils, M.zoo(seed=a.seed), M.FEATURES, M.TARGET)
        say(tbl.round(4).to_string(index=False), fh)
        tbl.to_csv(Path(a.outdir) / "metrics.csv", index=False)
        best = tbl.model.iloc[0]
        base_mae = float(tbl.loc[tbl.model == "mean", "mae"].iloc[0])
        say(f"\nbest: {best}  ({(1-tbl.mae.iloc[0]/base_mae)*100:.0f}% better "
            f"than predicting the mean)", fh)
        pl_mae = float(tbl.loc[tbl.model == "power_law_kv", "mae"].iloc[0])
        ml = tbl[~tbl.model.isin(["mean", "power_law_kv"])]
        if len(ml) and pl_mae <= ml.mae.min():
            say("NOTE: no ML model beats the one-parameter viscosity power law.", fh)
            say("      Report that. Composition adds nothing on this data.", fh)
        figs.append(F.parity(oils, preds, M.TARGET, a.figdir, best))

        # ---------------------------------------------------------- 3
        section("3. PHYSICAL BASELINE", fh)
        pl = M.PowerLawKV().fit(oils[["kv100"]], oils[M.TARGET])
        say(f"fitted law: {pl!r}", fh)
        say(f"in-sample R2: {E.metrics(oils[M.TARGET], pl.predict(oils[['kv100']]))['r2']:.4f}", fh)
        say("\nresidual correlation with composition (what ML would have to use):", fh)
        res = np.log(oils[M.TARGET]) - np.log(pl.predict(oils[["kv100"]]))
        crit = 2.0 / np.sqrt(len(oils))
        for f in [c for c in M.FEATURES if c != "kv100"]:
            s = pd.concat([oils[f], res], axis=1).dropna()
            if len(s) >= 6:
                r = np.corrcoef(s.iloc[:, 0], s.iloc[:, 1])[0, 1]
                say(f"  {f:18s} n={len(s):2d}  r={r:+.3f}"
                    f"{'  *' if abs(r) > crit else ''}", fh)
        say(f"  (* = |r| above the 5% critical value {crit:.3f}; with "
            f"{len(M.FEATURES)-1} features tested, expect one by chance)", fh)
        figs.append(F.power_law(oils, pl, a.figdir))

        # ---------------------------------------------------------- 4
        section("4. EXTRAPOLATION TO FORMULATED BLENDS", fh)
        bl = bl.assign(pred=pl.predict(bl[["kv100"]]))
        bl["error"] = bl.pred - bl.noack_wt_pct
        say(bl[["name","kv100","noack_wt_pct","pred","error"]]
            .round(2).to_string(index=False), fh)
        say(f"\nMAE on blends {bl.error.abs().mean():.2f} wt%  vs "
            f"{pl_mae:.2f} wt% on base oils", fh)
        say(f"bias {bl.error.mean():+.2f} wt% -- the law under-predicts every blend.", fh)
        say("A blend's viscosity is a weighted average; its volatility is set by", fh)
        say("the lightest component. One number cannot carry both.", fh)
        figs.append(F.blend_extrapolation(bl, a.figdir))

        # ---------------------------------------------------------- 4b
        section("4b. BLEND MASS BALANCE (src/blending.py)", fh)
        mass_balance_section(a, pl, fh)

        # ---------------------------------------------------------- 5
        section("5. WHAT THE GP USED", fh)
        gp = M.zoo(seed=a.seed)["gpr"].fit(oils[M.FEATURES], oils[M.TARGET])
        ls = gp.named_steps["e"].length_scales()
        if ls is not None and len(ls) == len(M.FEATURES):
            inv = (1/np.asarray(ls)); inv = inv/inv.sum()
            for f, v in sorted(zip(M.FEATURES, inv), key=lambda t: -t[1]):
                say(f"  {f:18s} {v:.3f}", fh)
            figs.append(F.importance(ls, M.FEATURES, a.figdir))

        # ---------------------------------------------------------- 6
        section("6. ISOCONVERSIONAL KINETICS (mineral oil, 5 heating rates)", fh)
        ea = K.isoconversional(D.kinetics_table())
        say(ea.round(2).to_string(index=False), fh)
        say(f"\nKAS mean {ea.ea_kas.mean():.1f} kJ/mol, FWO mean "
            f"{ea.ea_fwo.mean():.1f}, spread {ea.ea_kas.min():.0f}-"
            f"{ea.ea_kas.max():.0f} (+/-{(ea.ea_kas.max()-ea.ea_kas.min())/2/ea.ea_kas.mean()*100:.0f}%)", fh)
        say("published Coats-Redfern: 71.1, 72.5, 75.7, 75.7, 89.0 -- those drift", fh)
        say("25% with heating rate, which is an instrument setting, not chemistry.", fh)
        ea.to_csv(Path(a.outdir) / "kinetics_ea.csv", index=False)
        figs.append(F.kinetics(ea, a.figdir))

        # ---------------------------------------------------------- 7
        jo = D.jet_oil(a.jet_oil)
        if jo:
            section("7. ADDITIVE EFFECT (Mobil Jet Oil, +1% BHT)", fh)
            b, t = jo["base"], jo["bht_1pct"]
            vc = C.volatility_check(b, t)
            say(f"volatility check {vc['window_c']} C: mean diff "
                f"{vc['mean_diff_pct']:+.2f}% (pure evaporation would give "
                f"{vc['expected_if_evaporating']:+.1f}%) -> {vc['verdict']}", fh)
            pc = C.protection_curve(b, t)
            for L in (1, 5, 25, 50, 75, 99):
                r = pc.iloc[int(np.argmin(np.abs(pc.loss_pct - L)))]
                say(f"  {L:3.0f}% loss  base {r.t_base_c:6.1f}  treated "
                    f"{r.t_treated_c:6.1f}  shift {r.shift_c:+6.1f} C", fh)
            say(f"\npeak protection {pc.shift_c.max():+.1f} C, decaying to "
                f"{pc.shift_c.iloc[-1]:+.1f} C -- the additive is consumed as it works.", fh)
            pc.to_csv(Path(a.outdir) / "protection_curve.csv", index=False)
            figs.append(F.protection(b, t, pc, a.figdir))
        else:
            section("7. ADDITIVE EFFECT -- skipped", fh)
            say(f"no file at {a.jet_oil}. Put the paired-run workbook there.", fh)

        # ---------------------------------------------------------- 8
        section("8. CURVE PARAMETERS FOR THE APP (simulator/app.py)", fh)
        curve_section(a, fh)

        # ---------------------------------------------------------- 9
        section("9. BHT SIMULATION (src/additives.py)", fh)
        f = bht_section(a, fh)
        if f:
            figs.append(f)

        section("OUTPUT", fh)
        say(f"{a.outdir}/metrics.csv, kinetics_ea.csv, report.txt,", fh)
        say(f"{a.outdir}/curve_training_table.csv, reference_curve_fits.csv, "
            f"curve_model_loo.csv, bht_dose_table.csv,", fh)
        say(f"{a.outdir}/blend_mass_balance.csv, blend_mass_balance_loo.csv", fh)
        for p in figs:
            say(f"  {p}", fh)


def mass_balance_section(a, pl, fh):
    """Component sum + DI excess, US7476645 Tables VII-IX; leave-one-blend-out."""
    mb = B.breakdown(pl)
    say("component Noack (wt%) in brackets; FT oils measured, PAOs from the", fh)
    say("base-oil power law at nominal KV100 (the patent gives no PAO Noack):", fh)
    for r in mb.itertuples():
        say(f"  {r.sample_id:18s} {r.components}", fh)
    say("", fh)
    say(mb[["sample_id", "measured", "component_sum", "excess", "share_explained"]]
        .round(2).to_string(index=False), fh)
    say(f"\ncomponents explain {mb.share_explained.min():.0%}-"
        f"{mb.share_explained.max():.0%} of blend Noack; the excess is always positive,", fh)
    say(f"mean {mb.excess.mean():.2f} wt% for 10.35 wt% DI package.", fh)
    mb.to_csv(Path(a.outdir) / "blend_mass_balance.csv", index=False)

    for em in B.EXCESS_MODELS:
        m = B.MassBalance(em).fit(B.blend_rows(), pl)
        say(f"fitted on all 6, {em:11s}: {m.describe()}", fh)

    summ, per = B.loo(pl)
    say("\nleave-one-blend-out (Noack wt%), both excess forms x both PAO sources:", fh)
    say(summ.round(3).to_string(index=False), fh)
    say("\nper-blend error (predicted - measured):", fh)
    say(per.pivot_table(index="sample_id", columns=["excess_model", "pao_source"],
                        values="error").round(2).to_string(), fh)
    per.to_csv(Path(a.outdir) / "blend_mass_balance_loo.csv", index=False)
    g = summ.set_index(["excess_model", "pao_source"])
    i_, a_ = g.loc[("interaction", "power_law")], g.loc[("additive", "power_law")]
    say(f"\n'interaction' (the default) beats 'additive' here: MAE {i_.mae:.2f} vs "
        f"{a_.mae:.2f}, worst blend {i_.max_abs:.2f} vs {a_.max_abs:.2f} wt%.", fh)
    say("Both are fitted by non-negative least squares (excess >= 0). Caveat: all", fh)
    say("six blends carry the same 10.35 wt% DI, so the x_DI scaling of either", fh)
    say("form is assumed, and the interaction form spends 2 parameters on 6 blends.", fh)
    d_ = g.loc[("interaction", "datasheet")]
    say(f"PAO datasheet values (Synfluid PAO 4: 13.3, PAO 8: 3.9 wt%, ASTM D5800)", fh)
    say(f"give MAE {d_.mae:.2f} vs {i_.mae:.2f} with the power law; they move only "
        f"the all-PAO blend.", fh)


def curve_section(a, fh):
    """Raw-curve fits, priors, anchored training table and LOO of the app's models."""
    ref = CP.reference_curves(a.jet_oil)
    say("raw curves (least-squares fits):", fh)
    say(ref[["sample_id", "fit", "n_points", "heating_rate", "T_main", "w_main",
             "f_light", "ash_pct", "r2", "w_single", "noack_250c_pct"]]
        .round(3).to_string(index=False), fh)
    ref.to_csv(Path(a.outdir) / "reference_curve_fits.csv", index=False)

    w = CP.width_prior(ref); k = CP.beta_shift_coef(ref)
    say(f"\nwidth prior w_main = {w:.2f} C (median single-step width, raw curves "
        f"at 10 +/- 1 C/min)", fh)
    say(f"heating-rate shift dT_main/dln(beta) = {k:.1f} C (Al-Bayaty, 5 rates)", fh)

    tt = CP.training_table(w)
    err = (tt.noack_implied - tt.noack_measured).abs().max()
    say(f"\nanchored training rows: {len(tt)} ({(tt.kind == 'base_oil').sum()} base "
        f"oils, {(tt.kind == 'blend').sum()} blends)", fh)
    say(f"anchor self-check: max |implied - measured Noack| = {err:.2e} wt%"
        f"  {'OK' if err <= 0.01 else 'FAIL'}", fh)
    tt.to_csv(Path(a.outdir) / "curve_training_table.csv", index=False)

    say("\nleave-one-out over all anchored rows; T_main prediction converted to "
        "Noack;\n90% interval = 50 bootstraps + out-of-bag residuals:", fh)
    rows, per = [], []
    variants = [(e, {}) for e in CP.ENGINES]
    variants.insert(1, (CP.MASS_BALANCE + " [additive]", dict(excess_model="additive")))
    for label, kw in variants:
        eng = CP.MASS_BALANCE if label.startswith(CP.MASS_BALANCE) else label
        pred, lo, hi = np.empty(len(tt)), np.empty(len(tt)), np.empty(len(tt))
        for i in range(len(tt)):
            tr = tt.drop(index=tt.index[i])
            ens = CP.bootstrap_ensemble(tr, eng, w, n_boot=50, seed=a.seed + 200, **kw)
            tm, _, (tlo, thi) = CP.predict_interval(
                ens, tt.iloc[i][CP.FEATURES + ["components"]])
            pred[i] = CP.noack_of([tm, w, 0, 45, 0])
            lo[i], hi[i] = CP.noack_of([thi, w, 0, 45, 0]), CP.noack_of([tlo, w, 0, 45, 0])
        y = tt.noack_measured.to_numpy()
        cover = (y >= lo) & (y <= hi)
        for kind in ("base_oil", "blend", "all"):
            s = np.ones(len(tt), bool) if kind == "all" else (tt.kind == kind).to_numpy()
            rows.append(dict(engine=label, rows=kind, **E.metrics(y[s], pred[s]),
                             ci90_coverage=cover[s].mean()))
        per.append(pd.DataFrame(dict(sample_id=tt.sample_id, engine=label,
                                     measured=y, predicted=pred, lo90=lo, hi90=hi)))
    m = pd.DataFrame(rows)
    say(m[["engine", "rows", "n", "mae", "rmse", "r2", "ci90_coverage"]]
        .round(3).to_string(index=False), fh)
    pd.concat(per).to_csv(Path(a.outdir) / "curve_model_loo.csv", index=False)
    say("\nThe power law is fitted on base oils only, so its blend rows are", fh)
    say("extrapolation (section 4). SVR/RF see di_pct and learn the blend offset", fh)
    say("from 6 rows. The mass balance is the power law on base oils, and on", fh)
    say("blends the component sum + DI excess (section 4b), with the excess", fh)
    say("refitted inside every bootstrap. Intervals are point-model spread +", fh)
    say("out-of-bag residuals, pooled separately for base oils and blends.", fh)


def bht_section(a, fh):
    """Reproduction of the measured 1 % run, and what other doses would assume."""
    prof, _ = A.measured_protection(a.jet_oil)
    if prof is None:
        say(f"no file at {a.jet_oil}; skipped", fh)
        return None
    ref = CP.reference_curves(a.jet_oil)
    jb = ref[(ref.material == "jet_oil") & (ref.bht_pct == 0)].iloc[0]
    p = jb[CP.PARAMS].to_numpy(float)
    v = A.validate(a.jet_oil, fitted_base=lambda x: CP.sigmoid_tga(x, *p))
    say("1 wt% BHT applied to the untreated jet oil, compared with the measured", fh)
    say(f"+1% BHT run (1-99 % mass window; t_on = {prof['t_on_ester']:.0f} C):", fh)
    say(v.round(3).to_string(), fh)
    say("'raw base' checks the transform itself; 'fitted base' adds the sigmoid", fh)
    say("fit error of the base curve, which is what the app starts from.", fh)

    T = np.linspace(40, 650, 611)
    tt = CP.training_table(CP.width_prior(ref))
    pick = ["US7282134-Ex4", "US7282134-Ex16", "10W30-FT8B-PAO100"]
    rows = []
    for sid in pick:
        r = tt[tt.sample_id == sid].iloc[0]
        W = CP.sigmoid_tga(T, *r[CP.PARAMS].to_numpy(float))
        for model in A.DOSE_MODELS:
            for d in (0.0, 0.25, 0.5, 1.0, 2.0):
                Wt = A.apply_bht(T, W, prof, d, model)
                q = lambda L: float(np.interp(100 - L, Wt[::-1], T[::-1]))
                rows.append(dict(oil=r["name"], model=model, bht_pct=d,
                                 g=A.dose_factor(d, model),
                                 noack=100 - float(np.interp(250, T, Wt)),
                                 t50_c=q(50), t90_c=q(90)))
    dt = pd.DataFrame(rows)
    dt.to_csv(Path(a.outdir) / "bht_dose_table.csv", index=False)
    say("\nsimulated doses on anchored oils (t_on = 250 C, d_half = 0.5 wt%):", fh)
    say(dt.round(2).to_string(index=False), fh)
    say("\nNoack barely moves: the gate keeps BHT off evaporation below 250 C.", fh)
    say("Only the 1 % rows rest on measurement; the rest depend on the assumed", fh)
    say("dose model, which one measured dose cannot pick.", fh)
    jo = D.jet_oil(a.jet_oil)
    return F.bht_simulation(jo["base"], jo["bht_1pct"], prof, a.figdir)


if __name__ == "__main__":
    main()
