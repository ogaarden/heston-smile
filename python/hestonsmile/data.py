"""Option-surface data pipeline: download -> forwards from parity -> clean OTM surface.

    python -m hestonsmile.data                 # snapshot ^SPX now into data/snapshots/
    python -m hestonsmile.data --ticker SPY

Design choices (each one removes a hard-coded assumption of the old pipeline):
* Forwards and discounting come from put-call parity, C - P = D (F - K). The
  slope (-D) is only well identified on long expiries, so one rate is taken from
  those; each expiry's forward is then F = K + (C - P)/D on near-the-money strikes.
  No dividend yield or interest rate is assumed anywhere.
* Only out-of-the-money options are kept (puts below F, calls above): they are the
  liquid side and carry all the information (ITM prices are parity-redundant).
* Quotes need a two-sided market, a bounded relative spread and |delta| >= 2%.
* Each expiry gets equal total weight; within an expiry, quotes are weighted by
  the inverse of their bid-ask spread in implied-vol units (clipped).
* Model-free variance swaps (CBOE VIX method) per expiry feed a Nelson-Siegel
  forward-variance curve.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import core

REPO = Path(__file__).resolve().parents[2]
SNAPSHOTS = REPO / "data" / "snapshots"


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def download_chain(ticker: str = "^SPX", max_days: int = 900) -> tuple[pd.DataFrame, float, pd.Timestamp]:
    """All option quotes of `ticker` with expiry within `max_days`. Returns (raw, spot, asof)."""
    import yfinance as yf

    tk = yf.Ticker(ticker)
    asof = pd.Timestamp.now(tz="UTC").floor("s")
    hist = tk.history(period="5d", interval="1d")
    spot = float(hist["Close"].iloc[-1])
    rows = []
    for exp in tk.options:
        days = (pd.Timestamp(exp, tz="UTC") - asof).days
        if days < 0 or days > max_days:
            continue
        ch = tk.option_chain(exp)
        for typ, df in (("call", ch.calls), ("put", ch.puts)):
            d = df[["contractSymbol", "strike", "bid", "ask", "lastPrice", "volume", "openInterest",
                    "impliedVolatility", "lastTradeDate"]].copy()
            d["expiry"], d["type"] = exp, typ
            rows.append(d)
    raw = pd.concat(rows, ignore_index=True)
    raw["asof"] = asof
    raw["spot"] = spot
    return raw, spot, asof


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def year_fraction(expiry: str, asof: pd.Timestamp, root: str = "SPX") -> float:
    """ACT/365 to the settlement time. SPX: PM-settled weeklies (16:00 ET); we use
    16:00 America/New_York for all expiries (the AM/PM distinction is < 0.3 days)."""
    t = pd.Timestamp(expiry).tz_localize("America/New_York") + pd.Timedelta(hours=16)
    return (t.tz_convert("UTC") - asof).total_seconds() / (365.0 * 86400.0)


def _parity_pairs(calls: pd.DataFrame, puts: pd.DataFrame, n_atm: int = 20) -> pd.DataFrame:
    m = calls.merge(puts, on="strike", suffixes=("_c", "_p"))
    m = m[(m.bid_c > 0) & (m.bid_p > 0) & (m.ask_c > m.bid_c) & (m.ask_p > m.bid_p)]
    m = m.assign(diff=0.5 * (m.bid_c + m.ask_c) - 0.5 * (m.bid_p + m.ask_p),
                 spr=(m.ask_c - m.bid_c) + (m.ask_p - m.bid_p))
    # Strikes closest to the parity-implied ATM point (|C - P| small) are most reliable.
    return m.loc[m["diff"].abs().nsmallest(min(len(m), n_atm)).index]


def parity_forward(calls: pd.DataFrame, puts: pd.DataFrame) -> tuple[float, float, int]:
    """Weighted LS fit of C - P = D F - D K. Returns (F, D, n strikes)."""
    m = _parity_pairs(calls, puts)
    if len(m) < 4:
        raise ValueError("not enough strikes for parity")
    w = 1.0 / np.maximum(m.spr.to_numpy(), 1e-3) ** 2
    A = np.column_stack([np.ones(len(m)), -m.strike.to_numpy()])
    W = np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(A * W, m["diff"].to_numpy() * W[:, 0], rcond=None)
    DF, D = coef
    return DF / D, D, len(m)


def forward_given_discount(calls: pd.DataFrame, puts: pd.DataFrame, D: float) -> float:
    """F = K + (C - P)/D averaged over near-ATM strikes (precision-weighted)."""
    m = _parity_pairs(calls, puts)
    w = 1.0 / np.maximum(m.spr.to_numpy(), 1e-3) ** 2
    return float(np.sum(w * (m.strike.to_numpy() + m["diff"].to_numpy() / D)) / np.sum(w))


def discount_curve(raw: pd.DataFrame, asof: pd.Timestamp, min_T: float = 0.25) -> float:
    """A single continuously-compounded rate from the long expiries, where the
    parity slope dC-P/dK = -D is well identified (wide strike range). Short-dated
    slopes are dominated by bid-ask noise, so they are not used."""
    rates, wts = [], []
    for exp, g in raw.groupby("expiry"):
        T = year_fraction(exp, asof)
        if T < min_T:
            continue
        try:
            _, D, _ = parity_forward(g[g.type == "call"], g[g.type == "put"])
        except ValueError:
            continue
        if 0.5 < D < 1.0:
            rates.append(-np.log(D) / T)
            wts.append(T)
    if not rates:
        return 0.0
    rates, wts = np.array(rates), np.array(wts)
    order = np.argsort(rates)
    cw = np.cumsum(wts[order]) / wts.sum()
    return float(rates[order][np.searchsorted(cw, 0.5)])  # weighted median: robust


def variance_swap(puts: pd.DataFrame, calls: pd.DataFrame, F: float, D: float, T: float) -> float:
    """Model-free fair variance (CBOE VIX methodology) from the full OTM strip:
        var = 2/T * sum dK/K^2 * Q(K) / D  -  (F/K0 - 1)^2 / T,
    K0 = first listed strike below F; the strip is truncated after two
    consecutive zero bids on each side, as in the VIX white paper."""
    def side(df, ascending):
        df = df.sort_values("strike", ascending=ascending)
        keep, zeros = [], 0
        for _, r in df.iterrows():
            if r.bid <= 0:
                zeros += 1
                if zeros >= 2:
                    break
                continue
            zeros = 0
            keep.append((r.strike, 0.5 * (r.bid + r.ask)))
        return keep

    K0 = puts[puts.strike <= F].strike.max()
    if not np.isfinite(K0):
        return np.nan
    p = side(puts[puts.strike < K0], ascending=False)
    c = side(calls[calls.strike > K0], ascending=True)
    atm = calls[calls.strike == K0].merge(puts[puts.strike == K0], on="strike", suffixes=("_c", "_p"))
    if atm.empty or len(p) < 3 or len(c) < 3:
        return np.nan
    q0 = 0.25 * (atm.bid_c + atm.ask_c + atm.bid_p + atm.ask_p).iloc[0]
    strip = sorted(p + [(K0, q0)] + c)
    K = np.array([k for k, _ in strip])
    Q = np.array([q for _, q in strip])
    dK = np.gradient(K)  # central differences; one-sided at the ends (VIX convention)
    return float(2.0 / T * np.sum(dK / K ** 2 * Q) / D - (F / K0 - 1.0) ** 2 / T)


def ns_total_variance(T, b0, b1, b2, tau):
    """Total variance w(T) = int_0^T xi(t) dt for the Nelson-Siegel forward variance
    xi(t) = b0 + b1 e^{-t/tau} + b2 (t/tau) e^{-t/tau}."""
    x = np.asarray(T) / tau
    e = np.exp(-x)
    return b0 * np.asarray(T) + b1 * tau * (1 - e) + b2 * tau * (1 - e * (1 + x))


def ns_forward_variance(t, b0, b1, b2, tau):
    x = np.asarray(t) / tau
    return b0 + b1 * np.exp(-x) + b2 * x * np.exp(-x)


def fit_forward_variance(T: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Fit Nelson-Siegel forward variance to variance-swap variances by least squares
    in volatility units (sqrt(w/T) vs the VS vol). Differencing raw total variances
    of adjacent expiries amplifies quote noise ~10x; a 4-parameter smooth curve does
    not. Returns (b0, b1, b2, tau)."""
    from scipy.optimize import least_squares

    T, var = np.asarray(T, float), np.asarray(var, float)
    ok = np.isfinite(var) & (var > 0)
    T, vol = T[ok], np.sqrt(var[ok])

    def res(p):
        b0, b1, b2, tau = p
        w = ns_total_variance(T, b0, b1, b2, tau)
        xi = ns_forward_variance(np.linspace(0, T.max(), 200), b0, b1, b2, tau)
        pen = 10.0 * np.minimum(xi - 1e-4, 0.0)  # forward variance must stay positive
        return np.concatenate([np.sqrt(np.maximum(w, 1e-12) / T) - vol, pen])

    best = None
    for tau0 in (0.05, 0.2, 0.8):
        r = least_squares(res, [vol[-1] ** 2, vol[0] ** 2 - vol[-1] ** 2, 0.0, tau0],
                          bounds=([1e-4, -1.0, -1.0, 0.005], [1.0, 1.0, 1.0, 5.0]))
        if best is None or r.cost < best.cost:
            best = r
    return best.x


def forward_variance_curve(T: np.ndarray, var: np.ndarray, n_knots: int = 80,
                           t_max: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise-constant discretisation of the fitted Nelson-Siegel xi0, on a grid
    that is dense at the short end (where the curve moves fastest)."""
    p = fit_forward_variance(T, var)
    t_max = t_max or 1.2 * float(np.nanmax(T))
    edges = np.concatenate([[0.0], np.geomspace(1e-3, t_max, n_knots)])
    # bucket value = average of xi over the bucket (preserves total variance exactly)
    w = ns_total_variance(edges[1:], *p) - np.concatenate([[0.0], ns_total_variance(edges[1:-1], *p)])
    xi = w / np.diff(edges)
    return edges[1:], np.maximum(xi, 1e-5)


def clean_surface(raw: pd.DataFrame, min_days: float = 5, max_days: float = 760,
                  max_rel_spread: float = 0.35, min_delta: float = 0.02,
                  max_per_expiry: int = 40) -> pd.DataFrame:
    asof = pd.Timestamp(raw["asof"].iloc[0])
    spot = float(raw["spot"].iloc[0])
    r = discount_curve(raw, asof)
    out = []
    for exp, g in raw.groupby("expiry"):
        T = year_fraction(exp, asof)
        if not (min_days / 365 <= T <= max_days / 365):
            continue
        calls, puts = g[g.type == "call"], g[g.type == "put"]
        D = float(np.exp(-r * T))
        try:
            F = forward_given_discount(calls, puts, D)
            npar = len(_parity_pairs(calls, puts))
        except (ValueError, ZeroDivisionError):
            continue
        if npar < 4:
            continue
        if not (0.5 < D <= 1.0 + 1e-6 and 0.7 * spot < F < 1.4 * spot):
            continue
        vs = variance_swap(puts, calls, F, D, T)
        otm = pd.concat([puts[puts.strike < F], calls[calls.strike >= F]])
        otm = otm[(otm.bid > 0) & (otm.ask > otm.bid)].copy()
        otm["mid"] = 0.5 * (otm.bid + otm.ask)
        otm = otm[(otm.ask - otm.bid) / otm["mid"] <= max_rel_spread]
        if otm.empty:
            continue
        is_call = (otm.type == "call").to_numpy().astype(int)
        K = otm.strike.to_numpy(float)
        iv = core.implied_vol(otm["mid"].to_numpy(), F, K, T, D, is_call)
        iv_b = core.implied_vol(otm.bid.to_numpy(), F, K, T, D, is_call)
        iv_a = core.implied_vol(otm.ask.to_numpy(), F, K, T, D, is_call)
        k = np.log(K / F)
        d1 = (-k + 0.5 * iv ** 2 * T) / (iv * np.sqrt(T))
        delta = np.where(is_call == 1, norm.cdf(d1), norm.cdf(d1) - 1.0)
        df = pd.DataFrame(dict(expiry=exp, T=T, K=K, F=F, D=D, is_call=is_call,
                               bid=otm.bid.to_numpy(), ask=otm.ask.to_numpy(), price=otm["mid"].to_numpy(),
                               iv=iv, iv_bid=iv_b, iv_ask=iv_a, k=k, delta=delta,
                               volume=otm.volume.to_numpy(), oi=otm.openInterest.to_numpy(),
                               n_parity=npar, vs_var=vs))
        df = df[np.isfinite(df.iv) & (np.abs(df.delta) >= min_delta) & (df.iv < 2.0)]
        # Thin very dense strike grids (SPX: 5-pt spacing) evenly in log-moneyness.
        if len(df) > max_per_expiry:
            df = df.sort_values("k")
            grid = np.linspace(df.k.min(), df.k.max(), max_per_expiry)
            idx = np.unique(np.searchsorted(df.k.to_numpy(), grid).clip(0, len(df) - 1))
            df = df.iloc[idx]
        if len(df) < 5:
            continue
        spr = (df.iv_ask - df.iv_bid).to_numpy()
        spr = np.where(np.isfinite(spr) & (spr > 0), spr, np.nanmedian(spr))
        w = np.clip(np.median(spr) / spr, 0.25, 4.0)
        df["weight"] = w / w.sum()
        out.append(df)
    surf = pd.concat(out, ignore_index=True).sort_values(["T", "K"]).reset_index(drop=True)
    surf["rate"] = r
    surf.attrs.update(spot=spot, asof=str(asof), rate=r)
    return surf


def select_expiries(surf: pd.DataFrame, n: int = 12, min_days: float = 7) -> pd.DataFrame:
    """Keep ~n expiries spread uniformly in log(T) (calibration-sized surface)."""
    Ts = np.sort(surf["T"].unique())
    Ts = Ts[Ts >= min_days / 365]
    if len(Ts) <= n:
        keep = Ts
    else:
        target = np.exp(np.linspace(np.log(Ts[0]), np.log(Ts[-1]), n))
        keep = np.unique([Ts[np.argmin(np.abs(np.log(Ts) - np.log(t)))] for t in target])
    s = surf[surf["T"].isin(keep)].copy()
    s.attrs.update(surf.attrs)
    return s


# ---------------------------------------------------------------------------
def clean_raw_file(raw_path: Path) -> Path:
    """Re-run the cleaning step on a stored raw snapshot (fully reproducible)."""
    raw = pd.read_csv(raw_path)
    raw["asof"] = pd.to_datetime(raw["asof"], utc=True)
    surf = clean_surface(raw)
    surf_path = Path(str(raw_path).replace("_raw.csv.gz", "_surface.csv"))
    surf.to_csv(surf_path, index=False)
    return surf_path


def snapshot(ticker: str = "^SPX") -> Path:
    raw, spot, asof = download_chain(ticker)
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    tag = ticker.replace("^", "")
    stamp = asof.strftime("%Y-%m-%d")
    raw_path = SNAPSHOTS / f"{tag}_{stamp}_raw.csv.gz"
    raw.to_csv(raw_path, index=False)
    surf = clean_surface(raw)
    surf_path = SNAPSHOTS / f"{tag}_{stamp}_surface.csv"
    surf.to_csv(surf_path, index=False)
    print(f"{ticker} spot={spot:.2f} asof={asof} -> {len(raw)} raw quotes, "
          f"{len(surf)} clean OTM quotes over {surf['T'].nunique()} expiries")
    print(f"  {raw_path.relative_to(REPO)}\n  {surf_path.relative_to(REPO)}")
    return surf_path


def load_surface(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def surface_forward_variance(surf: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """xi0 curve from the variance-swap column of a (full, unselected) surface."""
    g = surf.groupby("T")["vs_var"].first()
    return forward_variance_curve(g.index.to_numpy(), g.to_numpy())


def latest_snapshot(tag: str = "SPX") -> Path:
    files = sorted(SNAPSHOTS.glob(f"{tag}_*_surface.csv"))
    if not files:
        raise FileNotFoundError("no snapshot - run: python -m hestonsmile.data")
    return files[-1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ticker", default="^SPX")
    ap.add_argument("--from-raw", help="re-clean a stored *_raw.csv.gz instead of downloading")
    args = ap.parse_args()
    if args.from_raw:
        print(clean_raw_file(Path(args.from_raw)))
    else:
        snapshot(args.ticker)
