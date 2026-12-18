"""Is volatility rough? Estimate H from the time series of S&P 500 volatility
(Gatheral, Jaisson & Rosenbaum 2018), independently of any option model.

    m(q, D) = E |log s_{t+D} - log s_t|^q  ~  D^{q H}

* Spot volatility proxy: daily Parkinson (high-low range) volatility of ^GSPC.
  A one-day range estimate is noisy; additive i.i.d. noise in log s adds a
  constant 2 eta^2 to m(2, D), which flattens the scaling and biases a naive
  estimate of H towards 0 ("spurious roughness"). We therefore also fit
  m(2, D) = 2 eta^2 + c D^{2H} jointly.
* VIX: an implied (30-day forward) volatility -- smooth, so a cross-check, not a
  spot-vol estimate.
* Stability: H re-estimated on rolling 4-year windows.

    python analysis/roughness_timeseries.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from common import C, INK, INK2, MUTED, REPO, plt, save, save_json

TS = REPO / "data" / "timeseries"
LAGS = np.arange(1, 51)


def load(ticker: str) -> pd.DataFrame:
    TS.mkdir(parents=True, exist_ok=True)
    path = TS / f"{ticker.replace('^', '')}.csv.gz"
    if not path.exists():
        import yfinance as yf
        h = yf.Ticker(ticker).history(period="max", auto_adjust=False)
        h.index = h.index.tz_localize(None).normalize()
        h[["Open", "High", "Low", "Close"]].to_csv(path)
    return pd.read_csv(path, index_col=0, parse_dates=True)


def moments(logv: np.ndarray, qs, lags=LAGS) -> np.ndarray:
    return np.array([[np.mean(np.abs(logv[d:] - logv[:-d]) ** q) for d in lags] for q in qs])


def naive_H(logv, lags=np.arange(1, 21)) -> float:
    m2 = moments(logv, [2.0], lags)[0]
    return np.polyfit(np.log(lags), np.log(m2), 1)[0] / 2.0


def noise_corrected_H(logv, lags=LAGS):
    m2 = moments(logv, [2.0], lags)[0]

    def f(d, eta2, c, H):
        return 2 * eta2 + c * d ** (2 * H)

    p, cov = curve_fit(f, lags, m2, p0=[0.05, 0.05, 0.1], bounds=([0, 0, 0.005], [5, 5, 1.0]),
                       sigma=m2, maxfev=20000)  # relative errors
    return p, np.sqrt(np.diag(cov))


def main():
    spx = load("^GSPC")
    spx = spx[spx.index >= "2000-01-01"]
    spx = spx[(spx.High > spx.Low) & (spx.Low > 0)]
    park = np.sqrt(np.log(spx.High / spx.Low) ** 2 / (4 * np.log(2)) * 252)
    logv = np.log(park.to_numpy())
    vix = load("^VIX")
    vix = vix[vix.index >= "2000-01-01"]
    logvix = np.log(vix.Close.to_numpy())

    qs = [0.5, 1.0, 1.5, 2.0, 3.0]
    M = moments(logv, qs, np.arange(1, 21))
    zeta = [np.polyfit(np.log(np.arange(1, 21)), np.log(m), 1)[0] for m in M]
    H_naive = naive_H(logv)
    (eta2, c, H_nc), se = noise_corrected_H(logv)
    H_vix = naive_H(logvix)
    (_, _, H_vix_nc), se_vix = noise_corrected_H(logvix)
    print(f"Parkinson vol: naive H = {H_naive:.3f}; noise-corrected H = {H_nc:.3f} +/- {se[2]:.3f} "
          f"(noise sd of log-vol {np.sqrt(eta2):.3f})")
    print(f"VIX:           naive H = {H_vix:.3f}; noise-corrected H = {H_vix_nc:.3f} +/- {se_vix[2]:.3f}")
    print("zeta_q / q:", np.round(np.array(zeta) / np.array(qs), 3))

    # rolling windows
    roll = []
    dates = spx.index
    for start in pd.date_range("2000-01-01", dates[-1] - pd.DateOffset(years=4), freq="6MS"):
        msk = (dates >= start) & (dates < start + pd.DateOffset(years=4))
        try:
            (_, _, h), _ = noise_corrected_H(logv[msk])
        except RuntimeError:
            h = np.nan
        roll.append((start + pd.DateOffset(years=2), h, naive_H(logv[msk])))
    roll = pd.DataFrame(roll, columns=["mid", "H_nc", "H_naive"])
    print(f"rolling 4y noise-corrected H: median {roll.H_nc.median():.3f}, "
          f"IQR [{roll.H_nc.quantile(.25):.3f}, {roll.H_nc.quantile(.75):.3f}]")
    save_json(dict(H_naive=H_naive, H_noise_corrected=H_nc, H_noise_corrected_se=se[2], noise_sd=np.sqrt(eta2),
                   H_vix_naive=H_vix, H_vix_noise_corrected=H_vix_nc, zeta_over_q=dict(zip(map(str, qs), np.array(zeta) / np.array(qs))),
                   rolling_median=roll.H_nc.median(), rolling_iqr=[roll.H_nc.quantile(.25), roll.H_nc.quantile(.75)],
                   sample=[str(spx.index[0].date()), str(spx.index[-1].date())], n_days=len(spx)),
              "roughness_timeseries.json")

    # ---------------- figure ----------------
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0))
    ax = axes[0]
    ax.semilogy(spx.index, park, color=C["heston"], lw=0.5, alpha=0.8, label="daily Parkinson vol")
    ax.semilogy(vix.index, vix.Close / 100, color=C["bates"], lw=0.7, alpha=0.9, label="VIX / 100")
    ax.set_title("S&P 500 volatility, 2000-today")
    ax.set_ylabel("volatility (log scale)")
    ax.legend(fontsize=8)

    ax = axes[1]
    m2 = moments(logv, [2.0])[0]
    ax.loglog(LAGS, m2, "o", ms=3.5, color=C["heston"], label=r"$m(2,\Delta)$, Parkinson log-vol")
    dd = np.linspace(1, LAGS[-1], 100)
    ax.loglog(dd, 2 * eta2 + c * dd ** (2 * H_nc), color=C["heston"], lw=1.3,
              label=rf"$2\eta^2 + c\Delta^{{2H}}$, $H={H_nc:.2f}$")
    ax.loglog(dd, c * dd ** (2 * H_nc), color=C["heston"], lw=1, ls="--", label="signal part only")
    mv = moments(logvix, [2.0])[0]
    ax.loglog(LAGS, mv, "s", ms=3, color=C["bates"], label=rf"$m(2,\Delta)$, log VIX (naive $H={H_vix:.2f}$)")
    ax.set_xlabel(r"lag $\Delta$ (trading days)")
    ax.set_ylabel(r"$E|\log\sigma_{t+\Delta}-\log\sigma_t|^2$")
    ax.set_title("Scaling of log-volatility increments")
    ax.legend(fontsize=7.3)

    ax = axes[2]
    ax.plot(roll.mid, roll.H_nc, "-o", ms=3.5, color=C["rough"], label="noise-corrected")
    ax.plot(roll.mid, roll.H_naive, "-", color=MUTED, lw=1.2, label="naive (biased low)")
    ax.axhline(0.5, color=INK2, lw=1, ls=":")
    ax.text(roll.mid.iloc[0], 0.47, "Brownian / classical models: H = 1/2", fontsize=7.5, color=INK2, va="top")
    ax.set_ylim(0, 0.55)
    ax.set_ylabel("H")
    ax.set_title("H on rolling 4-year windows")
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    save(fig, "roughness_timeseries.png")


if __name__ == "__main__":
    main()
