"""All plots. Every function saves a PNG and returns its path."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams.update({"figure.facecolor":"white","axes.facecolor":"white",
                     "font.size":9,"axes.titlesize":10,"axes.grid":True,
                     "grid.alpha":0.25})
C = dict(meas="#1f4e79", pred="#c1121f", alt="#e85d04", ref="#7209b7")


def _save(fig, outdir, name):
    p = Path(outdir) / name
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig)
    return str(p)


def parity(df, preds, target, outdir, best):
    """Predicted vs measured for every model, best model highlighted."""
    y = df[target].to_numpy(float)
    n = len(preds)
    fig, axes = plt.subplots(1, n, figsize=(3.0*n, 3.2), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    lim = [0, max(y.max(), max(p.max() for p in preds.values()))*1.1]
    for ax, (name, p) in zip(axes, preds.items()):
        ax.plot(lim, lim, color="k", lw=0.8, ls="--")
        ax.scatter(y, p, s=34, color=C["pred"] if name == best else C["meas"],
                   alpha=.85, edgecolor="white", lw=.6)
        r2 = 1 - np.sum((p-y)**2)/np.sum((y-y.mean())**2)
        ax.set_title(f"{name}\nR2 = {r2:.3f}" + ("  (best)" if name==best else ""))
        ax.set_xlabel("measured Noack (wt%)"); ax.set_xlim(lim); ax.set_ylim(lim)
    axes[0].set_ylabel("predicted (wt%)")
    fig.suptitle("Leave-one-out predictions, 15 Fischer-Tropsch base oils", y=1.02)
    return _save(fig, outdir, "1_parity.png")


def power_law(df, model, outdir):
    """The physical baseline, with the patent's specification bound for context."""
    kv, y = df.kv100.to_numpy(float), df.noack_wt_pct.to_numpy(float)
    g = np.linspace(kv.min()*.95, kv.max()*1.05, 200)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.scatter(kv, y, s=44, color=C["meas"], zorder=3, label="measured")
    a1.plot(g, model.A_*g**model.b_, color=C["pred"], lw=2,
            label=f"fit: {model.A_:.0f}·KV$^{{{model.b_:.2f}}}$")
    a1.plot(g, 1000*g**-2.7, color="grey", ls="--", lw=1.3,
            label="patent bound 1000·KV$^{-2.7}$")
    a1.set_xlabel("KV100 (cSt)"); a1.set_ylabel("Noack (wt%)")
    a1.set_title("Volatility is almost entirely a function of viscosity")
    a1.legend(fontsize=7.5)
    res = np.log(y) - (np.log(model.A_) + model.b_*np.log(kv))
    a2.axhline(0, color="k", lw=.8)
    a2.scatter(kv, res, s=40, color=C["ref"])
    a2.set_xlabel("KV100 (cSt)"); a2.set_ylabel("log residual")
    a2.set_title("Residual: what composition would have to explain")
    return _save(fig, outdir, "2_power_law.png")


def blend_extrapolation(bl, outdir):
    """Base-oil law applied to formulated blends. It fails, and that is the point."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(bl))
    a1.bar(x-0.2, bl.noack_wt_pct, .4, color=C["meas"], label="measured")
    a1.bar(x+0.2, bl.pred, .4, color=C["pred"], label="base-oil law")
    a1.set_xticks(x); a1.set_xticklabels(bl.sample_id, rotation=30, ha="right", fontsize=7)
    a1.set_ylabel("Noack (wt%)"); a1.legend(fontsize=8)
    a1.set_title("Formulated blends: the law under-predicts every one")
    a2.scatter(bl.noack_wt_pct, bl.pred, s=55, color=C["alt"], zorder=3)
    lim = [0, bl.noack_wt_pct.max()*1.15]
    a2.plot(lim, lim, "k--", lw=.8); a2.set_xlim(lim); a2.set_ylim(lim)
    a2.set_xlabel("measured (wt%)"); a2.set_ylabel("predicted (wt%)")
    a2.set_title(f"MAE {np.mean(np.abs(bl.pred-bl.noack_wt_pct)):.2f} wt%, all low")
    return _save(fig, outdir, "3_blend_extrapolation.png")


def importance(ls, features, outdir):
    """Inverse ARD length scale. Short length scale = informative feature."""
    inv = 1.0/np.asarray(ls, float); inv = inv/inv.sum()
    o = np.argsort(inv)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.barh(np.array(features)[o], inv[o], color=C["meas"])
    ax.set_xlabel("relative importance (1 / ARD length scale)")
    ax.set_title("What the Gaussian process actually used")
    return _save(fig, outdir, "4_feature_importance.png")


def kinetics(ea, outdir, cr=(71.1, 72.5, 75.7, 75.7, 89.0)):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(ea.conversion, ea.ea_kas, "o-", color=C["meas"], label="KAS")
    a1.plot(ea.conversion, ea.ea_fwo, "s--", color=C["alt"], label="FWO")
    a1.axhline(np.mean(cr), color="grey", ls=":", lw=1.4,
               label=f"paper's Coats-Redfern mean ({np.mean(cr):.0f})")
    a1.set_xlabel("conversion"); a1.set_ylabel("Ea (kJ/mol)")
    a1.set_title("Isoconversional Ea varies with conversion, not with beta")
    a1.legend(fontsize=8)
    a2.plot([5,10,20,30,40], cr, "o-", color=C["pred"], label="Coats-Redfern (paper)")
    a2.axhline(ea.ea_kas.mean(), color=C["meas"], ls="--",
               label=f"KAS mean ({ea.ea_kas.mean():.0f})")
    a2.set_xlabel("heating rate (°C/min)"); a2.set_ylabel("Ea (kJ/mol)")
    a2.set_title("Ea should not depend on the instrument setting")
    a2.legend(fontsize=8)
    return _save(fig, outdir, "5_kinetics.png")


def protection(base, treated, pc, outdir, labels=("base oil","+1% BHT")):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.plot(base.mass_pct, base.temperature_c, lw=1.8, color=C["meas"], label=labels[0])
    a1.plot(treated.mass_pct, treated.temperature_c, lw=1.8, color=C["pred"], label=labels[1])
    a1.set_xlim(150, 520); a1.set_xlabel("Mass %"); a1.set_ylabel("Temperature (°C)")
    a1.set_title("TG curves"); a1.legend()
    a2.plot(pc.loss_pct, pc.shift_c, lw=2, color=C["ref"]); a2.axhline(0, color="k", lw=.8)
    i = int(pc.shift_c.idxmax())
    a2.annotate(f"peak {pc.shift_c[i]:+.1f} °C", xy=(pc.loss_pct[i], pc.shift_c[i]),
                xytext=(12, -16), textcoords="offset points", fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=.8))
    a2.set_xlabel("Mass loss (%)"); a2.set_ylabel("Temperature shift (°C)")
    a2.set_title("Protection decays as the antioxidant is consumed")
    return _save(fig, outdir, "6_additive_protection.png")


def bht_simulation(base, treated, prof, outdir):
    """Measured pair, the 1 % simulation, and assumed other doses."""
    from .additives import apply_bht
    T = np.linspace(150, 520, 741)
    W = np.interp(T, base.temperature_c, base.mass_pct)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.plot(base.temperature_c, base.mass_pct, lw=1.8, color=C["meas"], label="base (measured)")
    a1.plot(treated.temperature_c, treated.mass_pct, "o", ms=3, color=C["pred"],
            alpha=.5, label="+1% BHT (measured)")
    a1.plot(T, apply_bht(T, W, prof, 1.0, t_on=prof["t_on_ester"]), color="k", lw=1.2,
            ls="--", label="+1% BHT (simulated)")
    a1.set_xlim(200, 500); a1.set_xlabel("Temperature (°C)"); a1.set_ylabel("Mass %")
    a1.set_title("Jet oil: simulation reproduces the measured dose"); a1.legend(fontsize=8)
    for d, c in ((0.25, "#9ecae1"), (0.5, "#6baed6"), (1.0, "#2171b5"), (2.0, "#08306b")):
        a2.plot(T, apply_bht(T, W, prof, d, "saturating", t_on=prof["t_on_ester"]),
                color=c, lw=1.6, label=f"{d:g}%" + (" (measured)" if d == 1 else " (assumed)"))
    a2.plot(T, W, color=C["meas"], lw=1, ls=":", label="0%")
    a2.set_xlim(200, 500); a2.set_xlabel("Temperature (°C)"); a2.set_ylabel("Mass %")
    a2.set_title("Other doses: saturating model, d_half = 0.5 wt% (assumed)")
    a2.legend(fontsize=8)
    return _save(fig, outdir, "7_bht_simulation.png")
