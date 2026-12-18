"""Model risk: models that agree on vanillas disagree on path-dependent products.

Heston and rough Heston (Volterra form) are both calibrated to the same
near-the-money SPX surface, then used to price 6-month products by Monte Carlo on
the same engine (H = 1/2 is the Heston limit of the hybrid scheme):
  * down-and-in put, strike 100%, barrier 85% of the forward, daily monitoring
  * forward-start ATM call, strike fixed in 3 months, expiry in 6 months
    (quoted as the implied *forward* volatility it corresponds to)
  * cliquet: sum of monthly returns, each capped at +3% and floored at -3%, floored at 0

Every exotic estimate uses the 6-month ATM European on the *same paths* as a
control variate, anchored to the *market* price of that European (optimal beta;
market ATM vol interpolated in total variance). This removes the Monte Carlo
discretisation bias and the small vanilla mismatch between the two calibrations,
so the remaining difference is due to the dynamics, as in vanilla-relative pricing
on a desk.

    python analysis/model_risk.py
"""
from __future__ import annotations

import numpy as np

from common import C, INK2, LABEL, RES, atm_skew, core, data, plt, save, save_json

T, N_STEPS, N_PATHS = 0.5, 252, 100_000  # two steps per trading day


def ns_curve(b0, b1, b2, tau, t_max=3.0, knots=80):
    """Python twin of hs::nelsonSiegelCurve (bucket averages on a geometric grid)."""
    def W(t):
        x = t / tau
        e = np.exp(-x)
        return b0 * t + b1 * tau * (1 - e) + b2 * tau * (1 - e * (1 + x))
    t = 1e-3 * (t_max / 1e-3) ** (np.arange(knots) / (knots - 1))
    w = W(t)
    xi = np.diff(np.concatenate([[0.0], w])) / np.diff(np.concatenate([[0.0], t]))
    return t, np.maximum(xi, 1e-6)


def products(X):
    """Payoffs per path (unit forward) from log-forward paths X (n_paths, N_STEPS + 1)."""
    F = np.exp(X)
    FT = F[:, -1]
    half = N_STEPS // 2
    month = N_STEPS // 6
    m = F[:, ::month]
    r = m[:, 1:] / m[:, :-1] - 1.0
    return {
        "Down-and-in put (K = 100%, B = 85%)": (np.where(F[:, ::2].min(axis=1) <= 0.85,
                                                         np.maximum(1.0 - FT, 0.0), 0.0), "put"),
        "Forward-start ATM call (3m -> 6m)": (np.maximum(FT / F[:, half] - 1.0, 0.0), "call"),
        "Cliquet (monthly, cap/floor 3%)": (np.maximum(np.clip(r, -0.03, 0.03).sum(axis=1), 0.0), "call"),
    }


def cv_estimate(y, x, x_true):
    """Control-variate estimate of E[y] with control x of known mean x_true."""
    c = np.cov(y, x)
    beta = c[0, 1] / c[1, 1]
    z = y - beta * (x - x_true)
    return z.mean(), z.std() / np.sqrt(len(z)), beta


def fwd_vol(price, tau=T / 2):
    """Implied forward vol of a forward-start ATM call (unit notional, zero rates)."""
    return float(core.implied_vol([price], 1.0, 1.0, tau, 1.0, 1)[0])


def market_atm_vol(T_target):
    full = data.load_surface(data.latest_snapshot())
    a = atm_skew(full)
    w = a.atm ** 2 * a["T"]
    return float(np.sqrt(np.interp(T_target, a["T"], w) / T_target))


def main():
    sig_mkt = market_atm_vol(T)
    mkt = core.black_price([sig_mkt], 1.0, 1.0, T, 1.0, 1)[0]  # ATM: call = put on unit forward
    fits = np.load(RES / "fits.npz")
    hes, rns = fits["near_heston"], fits["near_rough_ns"]
    nu, rho, H, kappa, b0, b1, b2, tau = rns
    curve = ns_curve(b0, b1, b2, tau)
    sims = {
        "heston": (core.mc_paths([*hes, 0.5], T, N_STEPS, N_PATHS, seed=11), ("heston", hes, None)),
        "rough": (core.mc_paths([nu, rho, H, kappa], T, N_STEPS, N_PATHS, seed=11, fv=curve),
                  ("rough_ns", rns, None)),
    }
    table, vanilla = {}, {}
    for key, (X, (model, p, _)) in sims.items():
        FT = np.exp(X[:, -1])
        euro = {"call": np.maximum(FT - 1.0, 0.0), "put": np.maximum(1.0 - FT, 0.0)}
        four = {"call": core.price(model, p, T, 1.0, 1.0, [1.0], [1], 200)[0],
                "put": core.price(model, p, T, 1.0, 1.0, [1.0], [0], 200)[0]}
        vanilla[key] = dict(mc=100 * euro["call"].mean(), fourier=100 * four["call"],
                            atm_iv=100 * core.implied_vol([four["call"]], 1, 1, T, 1, 1)[0])
        table[key] = {}
        for name, (y, ctl) in products(X).items():
            raw = y.mean()
            est, se, beta = cv_estimate(y, euro[ctl], mkt)
            table[key][name] = dict(raw=100 * raw, price=100 * est, se=100 * se, beta=beta)
        fs = table[key]["Forward-start ATM call (3m -> 6m)"]
        fs["forward_vol"] = 100 * fwd_vol(fs["price"] / 100)
        print(f"  {key}: E[F_T] = {FT.mean():.5f}; ATM call MC {vanilla[key]['mc']:.4f} vs Fourier "
              f"{vanilla[key]['fourier']:.4f} (% of F), 6m ATM IV {vanilla[key]['atm_iv']:.2f}%")
    for n in table["heston"]:
        a, b = table["heston"][n], table["rough"][n]
        print(f"  {n:38s} Heston {a['price']:.4f}±{2 * a['se']:.4f}  rough {b['price']:.4f}±{2 * b['se']:.4f}"
              f"  diff {100 * (b['price'] / a['price'] - 1):+5.1f}%   (raw MC diff {100 * (b['raw'] / a['raw'] - 1):+.1f}%)")
    print(f"  forward vol 3m->6m: Heston {table['heston']['Forward-start ATM call (3m -> 6m)']['forward_vol']:.2f}%, "
          f"rough {table['rough']['Forward-start ATM call (3m -> 6m)']['forward_vol']:.2f}%")
    print(f"  market 6m ATM vol {100 * sig_mkt:.2f}% (control-variate anchor)")
    save_json(dict(params=dict(heston=hes.tolist(), rough_ns=rns.tolist()), prices=table, vanilla=vanilla,
                   market_atm_vol=100 * sig_mkt,
                   setup=dict(T=T, steps=N_STEPS, paths=N_PATHS,
                              control_variate="6m ATM European on same paths, anchored to market price")),
              "model_risk.json")

    names = list(table["heston"])
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    y = np.arange(len(names))
    for off, key in [(-0.18, "heston"), (0.18, "rough")]:
        vals = np.array([table[key][n]["price"] for n in names])
        ses = np.array([table[key][n]["se"] for n in names])
        ax.barh(y + off, vals, height=0.34, color=C[key], xerr=2 * ses, label=LABEL[key],
                error_kw=dict(lw=0.8, capsize=2))
        for yy, v in zip(y + off, vals):
            ax.text(v, yy, f"  {v:.3f}", va="center", fontsize=7.8, color=INK2)
    xmax = ax.get_xlim()[1] * 1.12
    ax.set_xlim(0, xmax)
    for yy, n in zip(y, names):
        a, b = table["heston"][n]["price"], table["rough"][n]["price"]
        ax.text(xmax, yy, f"{100 * (b / a - 1):+.1f}%", va="center", ha="right", fontsize=9,
                fontweight="semibold", color=INK2)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("price, % of forward (control-variate MC, 2 s.e. bars)")
    v = vanilla
    ax.set_title(f"Same vanillas (anchored to market 6m ATM vol {100 * sig_mkt:.2f}%), different exotic prices",
                 fontsize=10)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.grid(axis="y", visible=False)
    save(fig, "model_risk.png")


if __name__ == "__main__":
    main()
