"""Numerical validation figures: convergence of the fractional Adams scheme, Fourier
vs Monte Carlo for the rough model, and timings.

    python analysis/validation.py
"""
from __future__ import annotations

import time

import numpy as np

from common import C, INK, INK2, MUTED, core, plt, save, save_json


def atm_iv(model, p, T, steps, fv=None):
    pr = core.price(model, p, T, 1.0, 1.0, [1.0], [1], steps, fv)
    return core.implied_vol(pr, 1.0, 1.0, T, 1.0, 1)[0]


def main():
    out = {}
    # ---- 1. Adams convergence (rough Heston, kappa-theta form) ----
    ns_ = np.array([25, 50, 100, 200, 400, 800])
    conv = {}
    for H in [0.05, 0.1, 0.25, 0.5]:
        p = [1.0, 0.04, 0.5, -0.7, 0.04, H]
        for T in [0.05, 1.0]:
            ref = atm_iv("rough", p, T, 3200)
            err = [abs(atm_iv("rough", p, T, n) - ref) for n in ns_]
            conv[f"H={H},T={T}"] = err
    out["adams_convergence"] = dict(n=ns_.tolist(), err=conv)
    times = {}
    K = np.exp(np.linspace(-0.3, 0.15, 40))
    isc = (K >= 1).astype(int)
    for name, model, p, steps in [("Heston", "heston", [1.5, 0.04, 0.6, -0.7, 0.03], 0),
                                  ("Bates", "bates", [1.5, 0.04, 0.6, -0.7, 0.03, 0.2, -0.1, 0.1], 0),
                                  ("Rough Heston n=100", "rough", [1.0, 0.04, 0.5, -0.7, 0.04, 0.1], 100),
                                  ("Rough Heston n=200", "rough", [1.0, 0.04, 0.5, -0.7, 0.04, 0.1], 200),
                                  ("Rough Heston n=400", "rough", [1.0, 0.04, 0.5, -0.7, 0.04, 0.1], 400)]:
        reps = 20
        t0 = time.perf_counter()
        for _ in range(reps):
            core.price(model, p, 0.5, 1.0, 1.0, K, isc, steps or 200)
        times[name] = 1e3 * (time.perf_counter() - t0) / reps
        print(f"  {name:20s} {times[name]:7.2f} ms for 40 strikes of one maturity")
    out["timing_ms_40_strikes"] = times

    # ---- 2. Fourier vs MC ----
    xi = (np.array([0.1, 0.3, 1.0]), np.array([0.02, 0.03, 0.04]))
    p = [0.4, -0.7, 0.15]
    T = 0.25
    k = np.linspace(-0.25, 0.12, 16)
    Kf = np.exp(k)
    c = (Kf >= 1).astype(int)
    f_iv = core.implied_vol(core.price("rough_fv", p, T, 1, 1, Kf, c, 400, xi), 1, Kf, T, 1, c)
    mc = {}
    for n in [50, 100, 200, 400]:
        pr, se = core.mc_rough(p, T, 1, 1, Kf, c, n_steps=n, n_paths=200_000, seed=3, fv=xi)
        iv = core.implied_vol(pr, 1, Kf, T, 1, c)
        vega = core.black_price(iv + 1e-4, 1, Kf, T, 1, c) - core.black_price(iv, 1, Kf, T, 1, c)
        mc[n] = (iv, 1e-4 * se / vega)
        print(f"  MC n={n:3d}: max |IV_MC - IV_Fourier| = {100 * np.nanmax(np.abs(iv - f_iv)):.3f} vol pts "
              f"(2 s.e. ~ {200 * np.nanmax(1e-4 * se / vega):.3f})")
    out["mc_vs_fourier"] = {str(n): dict(max_abs_iv_err=float(np.nanmax(np.abs(v[0] - f_iv))),
                                         max_2se=float(2 * np.nanmax(v[1]))) for n, v in mc.items()}

    # ---- 3. MC discretisation bias at the money vs number of steps ----
    nsteps = np.array([25, 50, 100, 200, 400, 800, 1600])
    f_atm = atm_iv("rough_fv", p, T, 800, xi)
    bias, bias_se = [], []
    for n in nsteps:
        pr, se = core.mc_rough(p, T, 1, 1, [1.0], [1], n_steps=int(n), n_paths=100_000, seed=3, fv=xi)
        iv = core.implied_vol(pr, 1, 1.0, T, 1, 1)[0]
        vega = core.black_price([iv + 1e-4], 1, 1.0, T, 1, 1)[0] - core.black_price([iv], 1, 1.0, T, 1, 1)[0]
        bias.append(iv - f_atm)
        bias_se.append(1e-4 * se[0] / vega)
        print(f"  MC n={n:5d}: ATM IV bias {100 * bias[-1]:+.3f} vol pts (s.e. {100 * bias_se[-1]:.3f})")
    slope = np.polyfit(np.log(nsteps), np.log(np.abs(bias)), 1)[0]
    print(f"  MC ATM bias decays like n^{slope:.2f}")
    out["mc_bias"] = dict(n=nsteps.tolist(), bias=bias, se=bias_se, slope=float(slope), fourier_atm=f_atm)
    save_json(out, "validation.json")

    # ---------------- figure ----------------
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.2))
    axes = [axs[0, 0], axs[0, 1], axs[1, 1]]
    ax = axs[1, 0]
    b, bse = 100 * np.array(bias), 100 * np.array(bias_se)
    ax.errorbar(nsteps, b, yerr=2 * bse, fmt="o", ms=4.5, color=C["rough"], capsize=2, label="MC - Fourier, ATM (2 s.e.)")
    ax.plot(nsteps, np.exp(np.polyval(np.polyfit(np.log(nsteps), np.log(b), 1), np.log(nsteps))), color=INK2,
            lw=1, ls="--", label=rf"fit $\propto n^{{{slope:.2f}}}$ (vanishes as $n \to \infty$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Monte Carlo time steps n (T = 3 months)")
    ax.set_ylabel("ATM implied-vol bias (vol points)")
    ax.set_title("MC truncation bias decays slowly; Fourier is the limit")
    ax.legend(fontsize=8)
    ax = axes[0]
    cols = {0.05: C["bates"], 0.1: C["rough"], 0.25: C["heston"], 0.5: C["extra"]}
    for key, err in conv.items():
        H = float(key.split(",")[0][2:])
        T = float(key.split("T=")[1])
        ax.loglog(ns_, np.maximum(100 * np.array(err), 1e-7), "-o" if T == 1.0 else "--s", ms=3.5, color=cols[H],
                  lw=1.4, label=f"H={H:g}, T={T:g}" if True else None)
    ax.loglog(ns_, 100 * ns_ ** -2.0, color=MUTED, lw=1, ls=":", label=r"$\propto n^{-2}$")
    ax.set_xlabel("Adams time steps n")
    ax.set_ylabel("|ATM IV error| (vol points)")
    ax.set_title("Fractional Riccati solver: second-order convergence")
    ax.legend(fontsize=6.8, ncol=2)

    ax = axes[1]
    ax.plot(k, 100 * f_iv, color=INK, lw=1.8, label="Fourier (COS + fractional Riccati)")
    for n, col in [(50, C["bates"]), (100, C["extra"]), (400, C["rough"])]:
        iv, se = mc[n]
        ax.errorbar(k, 100 * iv, yerr=200 * se, fmt="o", ms=3.5, color=col, capsize=2, lw=1,
                    label=f"Monte Carlo, {n} steps (2 s.e.)")
    ax.set_xlabel("log-moneyness")
    ax.set_ylabel("implied vol (%)")
    ax.set_title("Rough Heston (H = 0.15): Fourier vs hybrid-scheme MC")
    ax.legend(fontsize=7.3)

    ax = axes[2]
    names = list(times)
    vals = [times[n] for n in names]
    bars = ax.barh(names, vals, color=[C["heston"], C["bates"], C["rough"], C["rough"], C["rough"]], height=0.6)
    for b, v in zip(bars, vals):
        ax.text(v, b.get_y() + b.get_height() / 2, f" {v:.1f} ms", va="center", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("time to price 40 strikes of one maturity (ms)")
    ax.set_title("Speed (8 threads)")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "validation.png")


if __name__ == "__main__":
    main()
