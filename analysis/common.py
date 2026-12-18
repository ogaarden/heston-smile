"""Shared paths, data loading and figure style for the analysis scripts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from hestonsmile import core, data  # noqa: E402,F401

FIG = REPO / "docs" / "figures"
RES = REPO / "docs" / "results"
FIG.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

# Validated categorical palette (fixed order; see dataviz reference palette).
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
C = {
    "heston": "#2a78d6",    # slot 1 blue
    "bates": "#eb6834",     # slot 2 orange
    "rough": "#1baf7a",     # slot 3 aqua
    "extra": "#eda100",     # slot 4 yellow
    "market": INK,
}
LABEL = {
    "heston": "Heston",
    "bates": "Bates (Heston + jumps)",
    "rough": "Rough Heston",
    "rough_h05": "Same model, H = 1/2",
}


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "semibold",
        "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 2.0,
        "font.family": "DejaVu Sans", "figure.dpi": 110, "savefig.dpi": 160,
    })


style()


def save(fig, name: str):
    path = FIG / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path.relative_to(REPO)}")


def save_json(obj, name: str):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    (RES / name).write_text(json.dumps(obj, indent=2, default=conv))
    print(f"  wrote {(RES / name).relative_to(REPO)}")


def load_json(name: str):
    return json.loads((RES / name).read_text())


# ---------------------------------------------------------------------------
def snapshot_path():
    return data.latest_snapshot("SPX")


def load_market(n_expiries: int = 12):
    """(full surface, calibration surface, NS forward-variance params, fv curve)."""
    full = data.load_surface(snapshot_path())
    g = full.groupby("T")["vs_var"].first()
    ns = data.fit_forward_variance(g.index.to_numpy(), g.to_numpy())
    fv = data.forward_variance_curve(g.index.to_numpy(), g.to_numpy())
    cal = data.select_expiries(full, n=n_expiries).reset_index(drop=True)
    cal["weight"] = cal["weight"] / cal["T"].nunique()  # each expiry: equal total weight
    return full, cal, ns, fv


def atm_skew(df, iv_col: str = "iv", width: float = 1.0, vol_guess: float = 0.15):
    """ATM skew psi(T) = -d sigma / d k at k = 0 from a local quadratic fit on
    |k| < width * vol_guess * sqrt(T). Returns DataFrame T, psi, atm."""
    import pandas as pd

    rows = []
    for T, g in df.groupby("T"):
        m = g[(g.k.abs() < width * vol_guess * np.sqrt(T)) & np.isfinite(g[iv_col])]
        if len(m) < 5:
            continue
        A = np.column_stack([np.ones(len(m)), m.k, m.k ** 2])
        c, *_ = np.linalg.lstsq(A, m[iv_col].to_numpy(), rcond=None)
        rows.append((T, -c[1], c[0]))
    return pd.DataFrame(rows, columns=["T", "psi", "atm"])


def model_skew(model, params, Ts, F=1.0, rough_steps=200, fv=None, vol_guess=0.15):
    """Model ATM skew by central differences of model IV at k = +/- h."""
    out = []
    for T in Ts:
        h = 0.05 * vol_guess * np.sqrt(T)
        K = F * np.exp(np.array([-h, 0.0, h]))
        pr = core.price(model, params, T, F, 1.0, K, [0, 1, 1], rough_steps, fv)
        iv = core.implied_vol(pr, F, K, T, 1.0, [0, 1, 1])
        out.append((-(iv[2] - iv[0]) / (2 * h), iv[1]))
    return np.array(out)
