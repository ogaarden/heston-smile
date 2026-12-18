## Headline
| question | evidence | result |
|---|---|---|
| Is SPX volatility rough? | ATM-skew term structure, all 44 expiries (5 days – 1.6 years) | ψ(τ) ∝ τ^-0.41 ⇒ **H ≈ 0.09** (model-free) |
| | S&P 500 realised volatility 2000–2026, noise-corrected | **H = 0.13 ± 0.01**; rolling 4y median 0.14 |
| Does roughness improve the fit when *only H* differs? | κ = 0 model, identical forward-variance curve | near-ATM RMSE **0.88** (H = 0.07) vs 2.04 (H = ½) vol pts |
| Best near-the-money fit (8 params) | 218 quotes, 12 expiries | rough **0.27** vs Heston 0.36, Bates 0.35 vol pts |
| Best full-surface fit | 466 quotes incl. deep OTM puts | Bates 0.63 (jumps price the crash wing) |
| Is H identifiable from options? | profile over H, (H, κ) grid | only with the term structure pinned; with free mean reversion H trades off against κ (calibrated H = 0.34) |
| Predicting unseen short expiries (< 30d) from a ≥ 45d fit | near-ATM → near-ATM | rough **0.48** vs Heston 0.74, Bates 1.02 vol pts |
| | full surface → full surface | Heston **1.02** vs Bates 1.43, rough 1.99 vol pts |
| Do models that agree on vanillas agree on exotics? | same 6m ATM anchor, control-variate MC | forward-start **+2.1%** (forward vol 15.38% vs 15.71%), cliquet **+2.3%**, down-and-in put within noise |

## Calibration (IV RMSE, vol points)
| model | free params | H | RMSE full surface | RMSE near ATM | near ATM < 30d | near ATM ≥ 30d |
|---|---:|---:|---:|---:|---:|---:|
| Heston | 5 | – | 0.82 | **0.36** | 0.47 | 0.28 |
| Bates (Heston + jumps) | 8 | – | 0.63 | **0.35** | 0.49 | 0.26 |
| Rough Heston, κθ form | 6 | 0.36 | 0.80 | **0.32** | 0.42 | 0.26 |
| Rough Heston, Volterra form | 8 | 0.34 | 0.80 | **0.27** | 0.40 | 0.17 |
| ↳ same with H = ½ (classical) | 7 | ½ | 0.86 | **0.33** | 0.48 | 0.20 |
| Rough Heston, κ = 0, ξ₀ from var. swaps | 3 | 0.07 | 1.09 | **0.88** | 0.92 | 0.86 |
| ↳ same with H = ½ (classical) | 2 | ½ | 2.21 | **2.04** | 1.84 | 2.14 |

## Out of sample (test IV RMSE, vol points)
| model | extrapolation full → full | extrapolation near-ATM → near-ATM | interpolation full → full | interpolation full → near-ATM |
|---|---:|---:|---:|---:|
| Heston | 1.02 | **0.74** | 0.88 | 0.70 |
| Bates | 1.43 | **1.02** | 0.71 | 0.57 |
| Rough Heston (Volterra form) | 1.99 | **0.48** | 0.86 | 0.67 |

## Model risk
| product (6 months, % of forward) | Heston | rough Heston | difference |
|---|---:|---:|---:|
| Down-and-in put (K = 100%, B = 85%) | 3.488 ± 0.014 | 3.472 ± 0.015 | -0.4% |
| Forward-start ATM call (3m -> 6m) | 3.068 ± 0.028 | 3.133 ± 0.028 | +2.1% |
| Cliquet (monthly, cap/floor 3%) | 3.081 ± 0.013 | 3.153 ± 0.013 | +2.3% |
