"""Identifiability of the roughness parameter H.

1. Profile RMSE(H): fix H on a grid, recalibrate everything else.
   - kappa = 0 forward-variance model (term structure fixed from variance swaps):
     H is the *only* difference between the rough and the classical model.
   - kappa free (Nelson-Siegel input curve): H competes with mean reversion.
2. RMSE over the (H, kappa) plane: the ridge that makes H hard to pin down.
3. Gauss-Newton parameter correlations of the Heston fit.

    python analysis/identifiability.py
"""
from __future__ import annotations

import numpy as np

from calibrate_market import near_atm
from common import C, INK, INK2, MUTED, core, load_json, load_market, plt, save, save_json

STEPS = 120


def kappa_h_grid(near, ns, kap, Hg):
    """RMSE over the (H, kappa) plane. Each cell is calibrated from several starting
    points (left neighbour, lower neighbour, default) and keeps the best: warm starts
    along one axis alone get stuck in the flat valleys this figure is about."""
    grid = np.full((len(kap), len(Hg)), np.nan)
    params = {}
    for i, k in enumerate(kap):
        for j, H in enumerate(Hg):
            inits = [[0.7, -0.66, H, k, *ns]]
            if j > 0:
                inits.append(params[(i, j - 1)])
            if i > 0:
                inits.append(params[(i - 1, j)])
            best = None
            for init in inits:
                init = list(init)
                init[2], init[3] = H, k
                c = core.calibrate("rough_ns", near, fixed={"H": H, "kappa": k}, init=init, n_starts=2,
                                   rough_steps=STEPS)
                if best is None or c.rmse_iv < best.rmse_iv:
                    best = c
            params[(i, j)] = list(best.params)
            grid[i, j] = best.rmse_iv
        print(f"  kappa={k:.2f}: " + " ".join(f"{100 * v:.3f}" for v in grid[i]), flush=True)
    return grid


def main():
    import sys
    full, cal, ns, fv = load_market()
    near = near_atm(cal)
    Hs = np.array([0.03, 0.06, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5])
    kap = np.array([0.0, 0.5, 1.0, 2.0, 4.0])
    Hg = np.array([0.05, 0.1, 0.2, 0.35, 0.5])
    if "--plot-only" in sys.argv:
        d = load_json("identifiability.json")
        return plot(d["profile"], np.array(d["grid"]["kappa"]), np.array(d["grid"]["H"]),
                    np.array(d["grid"]["rmse"]))
    if "--grid-only" in sys.argv:  # reuse the stored H profiles
        prof = load_json("identifiability.json")["profile"]
        grid = kappa_h_grid(near, ns, kap, Hg)
        save_json(dict(profile=prof, grid=dict(kappa=kap.tolist(), H=Hg.tolist(), rmse=grid.tolist())),
                  "identifiability.json")
        return plot(prof, kap, Hg, grid)
    prof = {}
    for name, q in [("full", cal), ("near", near)]:
        r_fv, r_ns = [], []
        init_fv, init_ns = None, [0.7, -0.66, 0.3, 0.8, *ns]
        for H in Hs[::-1]:  # warm start from the classical end
            a = core.calibrate("rough_fv", q, fixed={"H": H}, init=init_fv, n_starts=2, rough_steps=STEPS, fv=fv)
            b = core.calibrate("rough_ns", q, fixed={"H": H}, init=init_ns, n_starts=3, rough_steps=STEPS)
            init_fv, init_ns = list(a.params), list(b.params)
            r_fv.append(a.rmse_iv)
            r_ns.append(b.rmse_iv)
            print(f"  [{name}] H={H:.2f}  kappa=0: {100 * a.rmse_iv:.3f}   kappa free: {100 * b.rmse_iv:.3f} "
                  f"(kappa={b.params[3]:.2f})")
        prof[name] = dict(H=Hs.tolist(), rmse_fv=r_fv[::-1], rmse_ns=r_ns[::-1])

    save_json(dict(profile=prof), "identifiability.json")  # checkpoint before the grid
    grid = kappa_h_grid(near, ns, kap, Hg)
    save_json(dict(profile=prof, grid=dict(kappa=kap.tolist(), H=Hg.tolist(), rmse=grid.tolist())),
              "identifiability.json")
    plot(prof, kap, Hg, grid)


def plot(prof, kap, Hg, grid):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.1), gridspec_kw=dict(width_ratios=[1.15, 1, 0.95]))
    ax = axes[0]
    for name, ls in [("near", "-"), ("full", "--")]:
        p = prof[name]
        tag = "near-ATM" if name == "near" else "full surface"
        ax.plot(p["H"], 100 * np.array(p["rmse_fv"]), ls, color=C["rough"], marker="o", ms=3.5,
                label=f"κ = 0, term structure fixed ({tag})")
        ax.plot(p["H"], 100 * np.array(p["rmse_ns"]), ls, color=C["heston"], marker="s", ms=3.5,
                label=f"κ free ({tag})")
    cal_json = load_json("calibration.json")
    ax.axvline(cal_json["meta"]["skew_H"], color=INK2, lw=1, ls=":")
    ax.text(cal_json["meta"]["skew_H"] + 0.008, 1.75, "model-free H\nfrom skew slope", fontsize=7.5,
            color=INK2, va="top")
    ax.set_xlabel("H (fixed)")
    ax.set_ylabel("IV RMSE (vol points)")
    ax.set_title("Profile of the fit over H")
    ax.legend(fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

    ax = axes[1]
    im = ax.imshow(100 * grid, origin="lower", aspect="auto", cmap="Blues_r",
                   extent=[-0.5, len(Hg) - 0.5, -0.5, len(kap) - 0.5])
    ax.set_xticks(range(len(Hg)), [f"{h:g}" for h in Hg])
    ax.set_yticks(range(len(kap)), [f"{k:g}" for k in kap])
    for i in range(len(kap)):
        for j in range(len(Hg)):
            v = 100 * grid[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v < np.nanpercentile(100 * grid, 35) else INK)
    ax.set_xlabel("H")
    ax.set_ylabel("κ (mean reversion)")
    ax.set_title("Near-ATM RMSE over (H, κ): a ridge")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="vol points")

    ax = axes[2]
    h = cal_json["full"]["heston"]
    corr = np.array(h["corr"])
    names = h["names"]
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=45)
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(corr[i, j]) > 0.6 else INK)
    ax.set_title("Heston: parameter correlations")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    save(fig, "identifiability.png")


if __name__ == "__main__":
    main()
