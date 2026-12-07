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
        say("\nmass balance: each component at its own Noack, mass-weighted", fh)
        mb = blend_mass_balance(pl)
        say(mb.round(2).to_string(index=False), fh)
        say(f"\nbase oils alone explain {mb.share_explained.min():.0%}-"
            f"{mb.share_explained.max():.0%} of blend Noack; the excess is always "
            f"positive, mean {mb.excess.mean():.2f} wt%,", fh)
        say(f"MAE {np.mean(np.abs(mb.excess - mb.excess.mean())):.2f} wt% around that "
            f"mean -- a starting model for the blend-feature milestone.", fh)
        mb.to_csv(Path(a.outdir) / "blend_mass_balance.csv", index=False)
        figs.append(F.blend_extrapolation(bl, a.figdir))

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
            f"curve_model_loo.csv, bht_dose_table.csv", fh)
        for p in figs:
            say(f"  {p}", fh)


def blend_mass_balance(pl):
    """Linear mixing of component volatilities, US7476645 Tables VII-IX.

    FT base oils use their own measured Noack (Table VI); PAOs, which have no
    Noack in the patent, use the GTL power law at their nominal KV100 -- an
    approximation for PAO-4 and PAO-8, negligible for PAO-25 and heavier. The
    excess over this sum is what the DI package (10.35 wt%), PPD (0.3 wt%) and
    any non-ideal co-evaporation add.
    """
    meas = {"FT-4A": 14.60, "FT-4B": 10.89, "FT-8B": 2.72}
    kv = {"PAO-4": 4.0, "PAO-8": 8.0, "PAO-25": 25.0, "PAO-40": 40.0, "PAO-100": 100.0}
    nk = lambda c: meas[c] if c in meas else float(
        pl.predict(pd.DataFrame({"kv100": [kv[c]]}))[0])
    comps = {  # sample_id -> [(component, wt%)], from the patent tables
        "0W20-FT4A-PAO40":   [("FT-4A", 73.36), ("PAO-40", 15.99)],
        "10W30-FT8B-PAO100": [("FT-8B", 78.50), ("PAO-100", 10.85)],
        "FT4A-PAO8":         [("PAO-4", 31.83), ("PAO-8", 57.52)],   # = Table IX all-PAO
        "FT4A-PAO25":        [("FT-4A", 69.87), ("PAO-25", 19.47)],
        "FT4B-PAO100":       [("FT-4B", 66.15), ("PAO-100", 23.20)],
        "allFTBO-0W20":      [("FT-4B", 53.74), ("FT-8B", 35.61)],
    }
    rows = []
    for r in D.blends().itertuples():
        base = sum(w / 100 * nk(c) for c, w in comps[r.sample_id])
        rows.append(dict(name=r.name, measured=r.noack_wt_pct, base_oil_sum=base,
                         excess=r.noack_wt_pct - base,
                         share_explained=base / r.noack_wt_pct))
    return pd.DataFrame(rows)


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
    for eng in CP.ENGINES:
        pred, lo, hi = np.empty(len(tt)), np.empty(len(tt)), np.empty(len(tt))
        for i in range(len(tt)):
            tr = tt.drop(index=tt.index[i])
            ens = CP.bootstrap_ensemble(tr, eng, w, n_boot=50, seed=a.seed + 200)
            tm, _, (tlo, thi) = CP.predict_interval(ens, tt.iloc[i][CP.FEATURES])
            pred[i] = CP.noack_of([tm, w, 0, 45, 0])
            lo[i], hi[i] = CP.noack_of([thi, w, 0, 45, 0]), CP.noack_of([tlo, w, 0, 45, 0])
        y = tt.noack_measured.to_numpy()
        cover = (y >= lo) & (y <= hi)
        for kind in ("base_oil", "blend", "all"):
            s = np.ones(len(tt), bool) if kind == "all" else (tt.kind == kind).to_numpy()
            rows.append(dict(engine=eng, rows=kind, **E.metrics(y[s], pred[s]),
                             ci90_coverage=cover[s].mean()))
        per.append(pd.DataFrame(dict(sample_id=tt.sample_id, engine=eng,
                                     measured=y, predicted=pred, lo90=lo, hi90=hi)))
    m = pd.DataFrame(rows)
    say(m[["engine", "rows", "n", "mae", "rmse", "r2", "ci90_coverage"]]
        .round(3).to_string(index=False), fh)
    pd.concat(per).to_csv(Path(a.outdir) / "curve_model_loo.csv", index=False)
    say("\nThe power law is fitted on base oils only, so its blend rows are", fh)
    say("extrapolation (section 4). SVR/RF see di_pct and learn the blend offset", fh)
    say("from 6 rows. Intervals are point-model spread + out-of-bag residuals.", fh)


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
