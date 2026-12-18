"""Out-of-sample tests: does a model calibrated on part of the surface price the rest?

A. Extrapolation to the short end: calibrate on expiries >= 45 days, price every
   expiry < 30 days (no short-dated information is used, including in the
   forward-variance input).
B. Interpolation: calibrate on every other expiry of the 12-expiry surface, price
   all remaining expiries of the full 44-expiry surface.

    python analysis/out_of_sample.py
"""
from __future__ import annotations

import numpy as np

from calibrate_market import near_atm
from common import C, INK2, LABEL, MUTED, core, data, load_market, plt, save, save_json

STEPS = 160
MODELS = [("heston", "heston"), ("bates", "bates"), ("rough", "rough_ns")]


def fit_and_test(train, test, ns):
    out = {}
    for key, model in MODELS:
        init = [0.7, -0.66, 0.3, 0.8, *ns] if model == "rough_ns" else None
        c = core.calibrate(model, train, init=init, n_starts=6, rough_steps=STEPS)
        iv = core.surface_iv(model, c.params, test, STEPS)
        e = iv - test.iv.to_numpy()
        near = (test.delta.abs() >= 0.10).to_numpy()
        per = test.assign(e2=e ** 2).groupby("T")["e2"].mean().pipe(np.sqrt)
        per_n = test[near].assign(e2=e[near] ** 2).groupby("T")["e2"].mean().pipe(np.sqrt)
        out[key] = dict(params=c.as_dict(), train_rmse=c.rmse_iv,
                        test_rmse=float(np.sqrt(np.nanmean(e ** 2))),
                        test_rmse_near=float(np.sqrt(np.nanmean(e[near] ** 2))),
                        test_bias=float(np.nanmean(e)),
                        per_expiry=dict(T=per.index.tolist(), rmse=per.values.tolist()),
                        per_expiry_near=dict(T=per_n.index.tolist(), rmse=per_n.values.tolist()))
        print(f"    {key:7s} train {100 * c.rmse_iv:.2f}  test {100 * out[key]['test_rmse']:.2f} "
              f"(near-ATM {100 * out[key]['test_rmse_near']:.2f}, bias {100 * out[key]['test_bias']:+.2f})")
    return out


def main():
    full, cal, ns, fv = load_market()
    results = {}

    print("A. extrapolation: train >= 45d, test < 30d")
    train = data.select_expiries(full[full["T"] >= 45 / 365], n=8).reset_index(drop=True)
    train["weight"] /= train["T"].nunique()
    g = train.groupby("T")["vs_var"].first()
    ns_train = data.fit_forward_variance(g.index.to_numpy(), g.to_numpy())
    test = full[full["T"] < 30 / 365].reset_index(drop=True)
    for univ, tr in [("full", train), ("near", near_atm(train))]:
        print(f"  [{univ}] {len(tr)} train quotes, {len(test)} test quotes ({test['T'].nunique()} expiries)")
        results[f"extrapolation_{univ}"] = fit_and_test(tr, test, ns_train)

    print("B. interpolation: train on every other expiry")
    Ts = np.sort(cal["T"].unique())
    tr = cal[cal["T"].isin(Ts[::2])].reset_index(drop=True)
    tr["weight"] = tr["weight"] * cal["T"].nunique() / tr["T"].nunique()
    te = full[~full["T"].isin(Ts[::2])].reset_index(drop=True)
    print(f"  {len(tr)} train quotes, {len(te)} test quotes ({te['T'].nunique()} expiries)")
    results["interpolation"] = fit_and_test(tr, te, ns)
    save_json(results, "out_of_sample.json")

    # ---------------- figure ----------------
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    ax = axes[0]
    for key, _ in MODELS:
        p = results["extrapolation_near"][key]["per_expiry_near"]
        ax.plot(np.array(p["T"]) * 365, 100 * np.array(p["rmse"]), "-o", ms=3.5, color=C[key], label=LABEL[key])
    tn = test[test.delta.abs() >= 0.10]
    spr = tn.assign(s=(tn.iv_ask - tn.iv_bid) / 2).groupby("T")["s"].median()
    ax.plot(spr.index * 365, 100 * spr.values, ":", color=MUTED, label="median half bid-ask")
    ax.set_xlabel("days to expiry (all unseen)")
    ax.set_ylabel("IV RMSE, near ATM (vol points)")
    ax.set_title("A. Near-ATM fit on >= 45 days, predicting < 30 days")
    ax.legend(fontsize=7.8)

    # (results key, metric, label): like-for-like train/test universes
    panels = [("A. Short-end extrapolation",
               [("extrapolation_full", "test_rmse", "full -> full"),
                ("extrapolation_near", "test_rmse_near", "near-ATM -> near-ATM")]),
              ("B. Interpolation between expiries",
               [("interpolation", "test_rmse", "full -> full"), ("interpolation", "test_rmse_near", "full -> near-ATM")])]
    for ax, (title, keys) in zip(axes[1:], panels):
        xs = np.arange(len(keys))
        w = 0.25
        for i, (key, _) in enumerate(MODELS):
            vals = [100 * results[k][key][metric] for k, metric, _ in keys]
            bars = ax.bar(xs + (i - 1) * w, vals, width=w * 0.92, color=C[key], label=LABEL[key])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5,
                        color=INK2)
        ax.set_xticks(xs, [lab for _, _, lab in keys], fontsize=8)
        ax.set_ylabel("test IV RMSE (vol points)")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[2].legend(fontsize=7.8)
    fig.tight_layout()
    save(fig, "out_of_sample.png")


if __name__ == "__main__":
    main()
