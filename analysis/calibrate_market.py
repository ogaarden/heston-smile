"""Calibrate every model to the SPX surface (full surface and near-the-money);
figures for smiles, errors by maturity, ATM-skew term structure and forward variance.

    python analysis/calibrate_market.py
"""
from __future__ import annotations

import numpy as np

from common import (C, INK, INK2, LABEL, MUTED, RES, atm_skew, core, data, load_market, model_skew,
                    plt, save, save_json)

ROUGH_STEPS = 160

# key -> (library model, extra kwargs builder, initial guess builder, description)
def specs(ns, fv):
    return [
        ("heston", "heston", {}, None, "Heston (5)"),
        ("bates", "bates", {}, None, "Bates: Heston + log-normal jumps (8)"),
        ("rough_param", "rough", {}, None, "Rough Heston, kappa-theta parametrisation (6)"),
        ("rough_ns", "rough_ns", {}, [0.7, -0.66, 0.3, 0.8, *ns], "Rough Heston, Nelson-Siegel input curve (8)"),
        ("rough_ns_h05", "rough_ns", {"fixed": {"H": 0.5}}, [1.2, -0.68, 0.5, 2.5, *ns],
         "same, H fixed at 1/2 = Heston with time-dependent theta (7)"),
        ("rough_fv", "rough_fv", {"fv": fv}, None, "Rough Heston, kappa = 0, xi0 from variance swaps (3)"),
        ("rough_fv_h05", "rough_fv", {"fv": fv, "fixed": {"H": 0.5}}, None, "same, H fixed at 1/2 (2)"),
    ]


def near_atm(cal, min_delta=0.10):
    near = cal[cal.delta.abs() >= min_delta].reset_index(drop=True)
    near["weight"] = near.groupby("T")["weight"].transform(lambda w: w / w.sum()) / near["T"].nunique()
    return near


def run(universe, quotes, ns, fv):
    short = (quotes["T"] < 30 / 365).to_numpy()
    out, fits = {}, {}
    for key, model, kw, init, desc in specs(ns, fv):
        c = core.calibrate(model, quotes, init=init, n_starts=6, rough_steps=ROUGH_STEPS, **kw)
        e = c.model_iv - quotes.iv.to_numpy()
        free = [n for n in c.names if n not in kw.get("fixed", {})]
        out[key] = dict(description=desc, params=c.as_dict(), std_err=dict(zip(c.names, c.std_err)),
                        n_free=len(free), rmse=c.rmse_iv, mae=c.mae_iv, max=c.max_iv,
                        rmse_short=float(np.sqrt(np.nanmean(e[short] ** 2))),
                        rmse_long=float(np.sqrt(np.nanmean(e[~short] ** 2))),
                        seconds=c.seconds, evaluations=c.evaluations, corr=c.corr.tolist(), names=c.names)
        fits[key] = c
        print(f"  [{universe}] {key:13s} RMSE {100 * c.rmse_iv:.3f} (short {100 * out[key]['rmse_short']:.3f},"
              f" long {100 * out[key]['rmse_long']:.3f})  {c.seconds:5.1f}s  {np.round(c.params, 4)}")
    return out, fits


def per_expiry_rmse(q, iv):
    return q.assign(err=(iv - q.iv) ** 2).groupby("T")["err"].mean().pipe(np.sqrt)


def main():
    full, cal, ns, fv = load_market()
    near = near_atm(cal)
    print(f"surface: {len(cal)} quotes / {cal['T'].nunique()} expiries ({cal['T'].min() * 365:.0f}d-"
          f"{cal['T'].max() * 365:.0f}d); near-ATM subset {len(near)} quotes")
    res_full, fit_full = run("full", cal, ns, fv)
    res_near, fit_near = run("near", near, ns, fv)
    sk = atm_skew(full)
    slope = np.polyfit(np.log(sk["T"]), np.log(sk.psi), 1)
    save_json(dict(full=res_full, near_atm=res_near,
                   meta=dict(n_quotes=len(cal), n_quotes_near=len(near),
                             expiries_days=sorted((cal["T"].unique() * 365).round(1).tolist()),
                             ns_forward_variance=list(ns), rate=float(full["rate"].iloc[0]),
                             skew_slope=float(slope[0]), skew_H=float(0.5 + slope[0]),
                             snapshot=str(data.latest_snapshot("SPX").name))),
              "calibration.json")

    main3 = [("heston", "heston"), ("bates", "bates"), ("rough", "rough_ns")]

    # ---------------- smiles (full-surface fits) ----------------
    Ts = np.sort(cal["T"].unique())
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.6))
    for ax, T in zip(axes.flat, Ts):
        g = cal[cal["T"] == T].sort_values("k")
        x = g.k / np.sqrt(T)
        ax.fill_between(x, 100 * g.iv_bid, 100 * g.iv_ask, color="#d9d8d3", lw=0, label="Market bid-ask")
        ax.plot(x, 100 * g.iv, "o", ms=2.6, color=INK, label="Market mid")
        F, D = g.F.iloc[0], g.D.iloc[0]
        kk = np.linspace(g.k.min(), g.k.max(), 80)
        K = F * np.exp(kk)
        isc = (K >= F).astype(int)
        for key, rk in main3:
            mdl = {"heston": "heston", "bates": "bates", "rough": "rough_ns"}[key]
            pr = core.price(mdl, fit_full[rk].params, T, F, D, K, isc, ROUGH_STEPS)
            ax.plot(kk / np.sqrt(T), 100 * core.implied_vol(pr, F, K, T, D, isc), color=C[key], lw=1.5,
                    label=LABEL[key])
        ax.set_title(f"{T * 365:.0f} days", fontsize=9.5)
        ax.tick_params(labelsize=7.5)
    for ax in axes[-1]:
        ax.set_xlabel(r"log-moneyness / $\sqrt{T}$")
    for ax in axes[:, 0]:
        ax.set_ylabel("implied vol (%)")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"SPX implied volatility ({len(cal)} OTM quotes, 12 expiries): market vs calibrated models",
                 y=1.055, fontsize=12.5, fontweight="semibold", color=INK)
    fig.tight_layout()
    save(fig, "smiles.png")

    # ---------------- RMSE by expiry, both universes ----------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=False)
    for ax, (q, fits, res, title) in zip(axes, [(cal, fit_full, res_full, "Full surface (|delta| >= 2%)"),
                                                (near, fit_near, res_near, "Near the money (|delta| >= 10%)")]):
        for key, rk in main3:
            r = per_expiry_rmse(q, fits[rk].model_iv)
            ax.plot(r.index * 365, 100 * r.values, "-o", color=C[key], ms=4.2, lw=1.5,
                    label=f"{LABEL[key]}: {100 * res[rk]['rmse']:.2f}")
        spr = q.assign(s=(q.iv_ask - q.iv_bid) / 2).groupby("T")["s"].median()
        ax.plot(spr.index * 365, 100 * spr.values, ":", color=MUTED, lw=1.3, label="median half bid-ask")
        ax.set_xscale("log")
        ax.set_xlabel("days to expiry")
        ax.set_title(title)
        ax.legend(fontsize=7.8, title="overall RMSE (vol pts)", title_fontsize=7.8)
    axes[0].set_ylabel("IV RMSE (vol points)")
    save(fig, "rmse_by_expiry.png")

    # ---------------- ATM skew term structure ----------------
    tgrid = np.geomspace(sk["T"].min(), sk["T"].max(), 36)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.loglog(sk["T"] * 365, sk.psi, "o", color=INK, ms=4, label=f"SPX market ({len(sk)} expiries)", zorder=5)
    ax.loglog(tgrid * 365, np.exp(np.polyval(slope, np.log(tgrid))), color=INK2, lw=1, ls="--",
              label=rf"power law: $\psi \propto \tau^{{{slope[0]:.2f}}}$, i.e. $H \approx {0.5 + slope[0]:.2f}$")
    for key, rk in main3:
        # Same estimator as for the market: local quadratic fit of model IVs at the market strikes.
        mdl = {"heston": "heston", "bates": "bates", "rough": "rough_ns"}[key]
        miv = core.surface_iv(mdl, fit_near[rk].params, full, ROUGH_STEPS)
        ms = atm_skew(full.assign(iv=miv))
        ax.loglog(ms["T"] * 365, ms.psi, color=C[key], lw=1.8, label=f"{LABEL[key]} (near-ATM fit)")
    ax.set_xlabel("days to expiry")
    ax.set_ylabel(r"ATM skew  $\psi(\tau) = -\partial\sigma/\partial k\,|_{k=0}$")
    ax.set_title("The ATM skew term structure is a power law")
    ax.legend(fontsize=8)
    save(fig, "skew_term_structure.png")

    # ---------------- forward variance ----------------
    g = full.groupby("T").agg(vs=("vs_var", "first"))
    atm = sk.set_index("T")["atm"]
    tt = np.geomspace(3 / 365, g.index.max(), 200)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.plot(g.index * 365, 100 * np.sqrt(g.vs), "o", ms=3.5, color=C["heston"],
            label="variance-swap vol (VIX method)")
    ax.plot(atm.index * 365, 100 * atm.values, "s", ms=3, color=C["bates"], label="ATM implied vol")
    ax.plot(tt * 365, 100 * np.sqrt(data.ns_total_variance(tt, *ns) / tt), color=C["heston"], lw=1.6,
            label="Nelson-Siegel fit (term vol)")
    ax.plot(tt * 365, 100 * np.sqrt(data.ns_forward_variance(tt, *ns)), color=C["rough"], lw=1.6,
            label=r"forward variance $\sqrt{\xi_0(t)}$")
    ax.set_xscale("log")
    ax.set_xlabel("days")
    ax.set_ylabel("volatility (%)")
    ax.set_title("Term structure: model-free variance swaps and the fitted forward-variance curve")
    ax.legend(fontsize=8)
    save(fig, "forward_variance.png")
    np.savez(RES / "fits.npz", **{f"full_{k}": v.params for k, v in fit_full.items()},
             **{f"near_{k}": v.params for k, v in fit_near.items()})
    print(f"market skew power law: slope {slope[0]:.3f} -> H = {0.5 + slope[0]:.3f}")


if __name__ == "__main__":
    main()
