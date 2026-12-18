# Is SPX volatility rough? Pricing, calibration and model risk with Heston, Bates and rough Heston

*Technical report accompanying the `hestonsmile` library. Every number and figure is
reproduced by `python analysis/run_all.py` from the data snapshot stored in
`data/snapshots/` (SPX options, 4 November 2026).*

---

## 1. Question and summary

Classical stochastic-volatility models (Heston, Bates) drive variance with a Brownian
motion, i.e. Hurst exponent $H = 1/2$. Since Gatheral, Jaisson & Rosenbaum (2018),
a large literature argues that volatility is *rough*, $H \approx 0.1$. This project
asks three practical questions on one day of S&P 500 index options:

1. **Is roughness visible in the data**, independently of any pricing model?
2. **Does a rough model fit and predict the option surface better** than Heston and
   Bates, and is $H$ actually identifiable from option prices?
3. **Does it matter** - do models that agree on vanillas disagree on exotics?

**Short answers.**

1. **Yes.** The SPX at-the-money skew follows one power law $\psi(\tau)\propto\tau^{-0.41}$
   from 5 days to 1.6 years ($H \approx 0.09$, no model involved), and the time series of
   S&P 500 volatility since 2000 gives $H = 0.13 \pm 0.01$ after correcting for
   measurement noise.
2. **It depends on what is held fixed - and that is the point.** When the rough and the
   classical model share the same forward-variance curve, so that $H$ is the *only*
   difference, roughness cuts the near-the-money error by more than half. With all
   parameters free, the rough model (Volterra form) gives the best near-the-money fit,
   0.27 vs 0.36 (Heston) and 0.35 (Bates) vol points with as many parameters as Bates, and
   it is the best at predicting unseen short expiries near the money (0.48 vs 0.74 and
   1.02). But $H$ is then poorly identified: it trades off against mean reversion along
   a ridge, and the calibrated value (0.34) is far from the model-free one. On the full
   surface, deep out-of-the-money puts favour jumps (Bates 0.63 vs 0.80), and Heston
   extrapolates the full surface best.
3. **Moderately.** Anchored to the same market vanilla, the two models disagree by
   about 2% on a forward-start option and on a cliquet (forward vol 15.38% vs 15.71%),
   which is several times the Monte Carlo error; a down-and-in put is model-insensitive.

**What this means for practice.** Roughness is a robust feature of the data, but "rough
Heston" is not a free lunch: its square-root variance dynamics constrain the wings, and
its roughness parameter is only identified when the term structure is pinned from
elsewhere (variance swaps). The right model depends on the product: near-the-money and
short-dated risk favour the rough model, crash-wing risk favours jumps.

---

## 2. Models

All models are specified through the characteristic function of
$X_T = \log(F_T/F_0)$, where $F$ is the forward to the option's expiry, so rates and
dividends never enter the pricer (Section 4 infers forwards from put-call parity).

| model | variance dynamics | parameters |
|---|---|---|
| Heston | $dV = \kappa(\theta - V)dt + \sigma\sqrt{V}\,dW$ | $\kappa,\theta,\sigma,\rho,v_0$ |
| Bates | Heston + compound-Poisson log-normal jumps in $F$ | $+\lambda,\mu_J,\sigma_J$ |
| Rough Heston (El Euch & Rosenbaum 2019) | $V_t = v_0 + \int_0^t K(t-s)\big[\kappa(\theta-V_s)ds + \sigma\sqrt{V_s}\,dW_s\big]$ | $\kappa,\theta,\sigma,\rho,v_0,H$ |
| Rough Heston, affine Volterra form | $V_t = g_0(t) - \int_0^t K(t-s)\big[\kappa V_s ds - \nu\sqrt{V_s}\,dW_s\big]$ | $\nu,\rho,H,\kappa$ + curve $g_0$ |

with the fractional kernel $K(t) = t^{H-1/2}/\Gamma(H+1/2)$. $H = 1/2$ gives $K \equiv 1$:
the rough models then **reduce exactly to Heston** (with a time-dependent mean level in
the Volterra form, $g_0' = \kappa\theta(t)$). This nesting is what makes $H$ testable.

**Characteristic function of the rough models.** By the affine Volterra theory
(Abi Jaber, Larsson & Pulido 2019),
$$\log \mathbb{E}\, e^{iuX_T} = \int_0^T F\big(u, h(u, T-s)\big)\, g_0(s)\, ds,\qquad
F(u,h) = -\tfrac12(u^2+iu) + (i\rho\nu u - \kappa)h + \tfrac12\nu^2 h^2,$$
where $h$ solves the **fractional Riccati equation** $D^{H+1/2} h = F(u,h)$, $h(u,0)=0$.
For the $\kappa\theta$ form ($g_0(t) = v_0 + \int_0^t K(t-s)\kappa\theta\,ds$) this collapses to
$\log\phi = \kappa\theta\, I^1 h(T) + v_0\, I^{1-\alpha}h(T)$, and because
$I^{\alpha}D^{\alpha}h = h$ we have $I^{1-\alpha}h = I^1 F(u,h)$: both terms are ordinary
integrals of quantities already on the time grid. For $\kappa = 0$, $g_0(t) = \mathbb{E}[V_t]$
is the forward-variance curve $\xi_0(t)$.

The Riccati equation is integrated with the fractional Adams predictor-corrector of
Diethelm, Ford & Freed (2002), $O(n^2)$ per frequency $u$, parallelised over $u$ with OpenMP.

## 3. Numerical methods

**COS pricing** (Fang & Oosterlee 2008). The density of $X_T$ is expanded in a cosine
series on $[c_1 - L\sqrt{c_2+\sqrt{c_4}},\ c_1 + L\sqrt{c_2+\sqrt{c_4}}]$, $L = 10$; one set of
characteristic-function evaluations prices every strike of a maturity. Puts are
priced by COS and calls by parity (bounded payoff, robust to wide ranges). The
truncation range is placed on $\log(F_T/F_0)$ and the payoff coefficients are computed
relative to the forward, i.e. the strike-robust variant of Le Floc'h (2020), which keeps
far in- and out-of-the-money strikes accurate. The
series is truncated adaptively once $|\phi(u_k)| < 10^{-13}$ for four consecutive terms
(cap 4096 terms) - slowly decaying characteristic functions (high vol-of-vol, low
$v_0$) need ~3000 terms, typical ones < 300.

*Cumulants.* For Bates and the rough models the cumulants are obtained from the
characteristic function alone, by fitting $\log\phi(u)$ at $u = d, 2d, 3d$ with a
polynomial that eliminates the 5th/6th-order terms (within 0.02% of the exact $c_2$).
For Heston, $c_1$ and $c_2$ are closed form. **The closed-form Heston $c_2$ published by
Fang & Oosterlee (2008, Table 11) is wrong**, as already pointed out by Le Floc'h (2020,
Appendix B): checked against the published table (MPRA paper 9319) and 40-digit
differentiation of the characteristic function, it gives 0.030905 instead of 0.031571 for
the paper's own test case and is off by up to a factor of four over 200 random parameter
sets. Le Floc'h's corrected formula is exact to 40 digits and is what the library uses
(falling back to the numerical cumulants when $\kappa T < 10^{-3}$, where the closed form
cancels catastrophically). The original prototype in `legacy/` used a garbled version of
the published formula, which made its truncation range far too narrow.

**Monte Carlo.** The hybrid scheme of Bennedsen, Lunde & Pakkanen (2017) adapted to the
Volterra Heston SDE: the singular kernel on the most recent step is integrated exactly
(bivariate Gaussian), older steps use the cell-averaged kernel; $H = 1/2$ reduces to an
Euler scheme for Heston. Antithetic variates; deterministic per seed irrespective of
thread count. Like every Euler-type scheme with positive-part truncation it is biased
upwards when $V$ often hits zero (large $\nu$, small $H$); the bias decays with the
number of steps (Figure V, centre) and is documented rather than hidden.

**Calibration.** Vega-scaled price residuals $r_i = \sqrt{w_i}\,(P^{\text{model}}_i - P^{\text{mkt}}_i)/\mathcal V_i
\approx \sqrt{w_i}\,(\sigma^{\text{model}}_i - \sigma^{\text{mkt}}_i)$ are minimised by
Levenberg-Marquardt (Nielsen damping, forward-difference Jacobian) in an
unconstrained space $p = \ell + (u-\ell)\,\mathrm{sigmoid}(x)$, so box constraints hold
without penalty terms. In particular there is **no Feller penalty**: calibrated index
parameters violate the Feller condition and nothing in the pricer requires it. A short
multi-start phase (6 candidates x 10 iterations) precedes the final refinement. Gauss-Newton
standard errors and parameter correlations are reported in natural units. Each expiry
receives equal total weight; within an expiry quotes are weighted by the inverse of their
bid-ask spread in vol units (clipped to [1/4, 4] x median).

## 4. Data

`python -m hestonsmile.data` stores the full SPX chain (18 102 quotes, 51 expiries) and
builds a clean surface:

* **Forwards and discounting from put-call parity**, not assumptions. A single rate is
  inferred from the long expiries, where the slope $\partial(C-P)/\partial K = -D$ is well
  identified (4.9%); each expiry's forward then follows from the near-the-money strikes
  ($F = K + (C-P)/D$, precision-weighted). Short-dated parity slopes are dominated by
  bid-ask noise (they imply "rates" of up to 80%) and are not used.
* Out-of-the-money options only, two-sided markets, relative spread <= 35%, $|\Delta| \ge 2\%$,
  dense SPX strike grids thinned to 40 per expiry evenly in log-moneyness.
* **Model-free variance swaps** for every expiry with the CBOE VIX methodology, and a
  Nelson-Siegel forward-variance curve
  $\xi_0(t) = b_0 + b_1e^{-t/\tau} + b_2\tfrac{t}{\tau}e^{-t/\tau}$ fitted to them (differencing
  raw total variances of adjacent expiries amplifies quote noise roughly tenfold).

Result: 1 702 quotes over 44 expiries (5 days - 1.6 years); calibration uses 12 expiries
spread uniformly in $\log T$ (466 quotes; 218 with $|\Delta| \ge 10\%$, "near the money").

## 5. Validation

Every pricer is tested against an independent reference (`tests/test_main.cpp`, 16 tests,
122 checks, ~10 s):

| check | reference | result |
|---|---|---|
| Heston COS, Fang-Oosterlee benchmark | 5.785155450 | error 4e-8 |
| Heston closed-form $c_1$, $c_2$ (Le Floc'h 2020) | 40-digit differentiation of the CF | < 1e-15 (Fang-Oosterlee $c_2$: 2% off) |
| Heston COS, 3 parameter sets incl. Feller-violating, T up to 3y | Gil-Pelaez quadrature; Lewis formula in 40-digit mpmath | < 2e-5 |
| Bates COS | Merton (1976) series | < 1e-5 |
| Rough Heston, H = 1/2 | Heston closed form (CF and prices) | < 1e-4 |
| Rough Heston, Volterra form with κ, H = 1/2, $g_0 = v_0 + \kappa\theta t$ | Heston | < 2e-3 |
| Rough Heston, H = 0.1, n = 200 vs 800 steps | self-convergence | < 0.05 vol pts |
| Rough Heston Fourier vs Monte Carlo (both forms) | hybrid-scheme MC, 100-200k paths | within 4 s.e. |
| Calibration round trips (Heston; rough Heston recovers H = 0.12) | synthetic surfaces | IV RMSE < 2e-5 |

![Validation](figures/validation.png)

*Figure V. Top left: the fractional Adams scheme converges at second order in the
number of steps for every H. Top right and bottom left: Monte Carlo converges to the
Fourier price, but slowly - the ATM bias of the truncated hybrid scheme decays like
$n^{-0.39}$ (still 0.37 vol points at 1 600 steps for a 3-month option with H = 0.15),
which is exactly why a Fourier pricer for rough Heston is valuable. Bottom right: 40
strikes of one maturity are priced in 0.6 ms (Heston) and 3.3 ms (rough Heston, 200 steps).*

## 6. Is volatility rough? Model-free evidence

![Skew term structure](figures/skew_term_structure.png)

*Figure 1. ATM skew $\psi(\tau) = -\partial\sigma/\partial k|_{k=0}$ for all 44 expiries
(local quadratic fit; the same estimator is applied to model implied vols). The market
follows $\tau^{-0.41}$ over 2.5 decades of maturity. In a classical model the skew tends
to a constant as $\tau \to 0$; Heston and Bates indeed flatten below two weeks. Rough
volatility predicts $\psi \propto \tau^{H-1/2}$; the slope gives $H \approx 0.09$.*

![Roughness from the time series](figures/roughness_timeseries.png)

*Figure 2. S&P 500 volatility 2000-2026 (daily Parkinson range estimator, 6 751 days).
Centre: $m(2,\Delta) = \mathbb{E}|\log\sigma_{t+\Delta} - \log\sigma_t|^2$ is a power law
in the lag plus a constant from measurement noise (noise s.d. of log-vol 0.25). Ignoring
the noise gives a spuriously rough $H = 0.08$; fitting $2\eta^2 + c\Delta^{2H}$ gives
$H = 0.13 \pm 0.01$. Right: on rolling 4-year windows $H$ has median 0.14 (IQR
0.09-0.25) and never approaches 1/2. The VIX, a 30-day average of forward variance,
is smoother ($H \approx 0.35$) as expected.*

Both lines of evidence agree with Gatheral, Jaisson & Rosenbaum: $H \approx 0.1$.

## 7. Calibration

![Smiles](figures/smiles.png)

*Figure 3. Full-surface calibrations (466 quotes, 12 expiries). All three models
capture the bulk of the surface; the differences sit in the short-dated wings.*

| model | free params | H | RMSE full surface | RMSE near ATM | near ATM < 30d | near ATM ≥ 30d |
|---|---:|---:|---:|---:|---:|---:|
| Heston | 5 | – | 0.82 | 0.36 | 0.47 | 0.28 |
| Bates (Heston + jumps) | 8 | – | **0.63** | 0.35 | 0.49 | 0.26 |
| Rough Heston, κθ form | 6 | 0.36 | 0.80 | 0.32 | 0.42 | 0.26 |
| Rough Heston, Volterra form | 8 | 0.34 | 0.80 | **0.27** | **0.40** | **0.17** |
| ↳ same with H = ½ (classical) | 7 | ½ | 0.86 | 0.33 | 0.48 | 0.20 |
| Rough Heston, κ = 0, ξ₀ from variance swaps | 3 | 0.07 | 1.09 | 0.88 | 0.92 | 0.86 |
| ↳ same with H = ½ (classical) | 2 | ½ | 2.21 | 2.04 | 1.84 | 2.14 |

*IV RMSE in vol points; median half bid-ask spread is 0.05-0.1 vol points. Near ATM =
$|\Delta| \ge 10\%$ (218 quotes).*

![RMSE by expiry](figures/rmse_by_expiry.png)

*Figure 4. Error by maturity. Left: on the full surface Bates wins at almost every
maturity - its jumps price the deep out-of-the-money puts. Right: near the money the
rough model is best at most maturities and clearly at the long end, where Heston and
Bates break down (the skew decays as a power law, not exponentially).*

Two nested comparisons isolate the role of $H$:

* **Term structure pinned (κ = 0, ξ₀ from variance swaps).** The models differ *only* in
  $H$. Roughness reduces the error from 2.04 to 0.88 vol points near the money (2.21 to
  1.09 on the full surface), with $H = 0.07$ and $0.14$ respectively - consistent with the
  model-free estimates. The absolute level of this 3-parameter model is limited by the
  variance-swap curve, which carries the wing (and jump) premium that a square-root
  diffusion cannot reproduce near the money.
* **Everything free (Volterra form, Nelson-Siegel input curve).** Setting $H = 1/2$ raises
  the near-the-money error from 0.27 to 0.33 and the full-surface error from 0.80 to 0.86.

## 8. Identifiability of H

![Identifiability](figures/identifiability.png)

*Figure 5. Left: profile of the fit over a fixed H. With the term structure pinned
(green) the minimum is at H ≈ 0.06-0.15, close to the model-free value (dotted). With
mean reversion free (blue) the profile is flat between H ≈ 0.25 and 0.4. Centre: near-ATM
error over (H, κ) is a diagonal ridge - more mean reversion is compensated by a
larger H (κ = 0 → H ≈ 0.2, κ = 1 → H ≈ 0.35, κ = 4 → H = ½). Both mechanisms make the
skew decay with maturity, and a single day of prices cannot separate them. Right: the
Heston fit shows the classic κ-θ (-0.78) and κ-σ (0.71) correlations.*

This is the most practically relevant finding: **a calibrated $H$ is not a measurement
of roughness** unless something else pins the term structure of the skew. The
model-free skew slope and the time series are better estimators; a calibration should
take $H$ (or the forward-variance curve) as an input.

## 9. Out of sample

![Out of sample](figures/out_of_sample.png)

| model | extrapolation full → full | extrapolation near-ATM → near-ATM | interpolation full → full | interpolation full → near-ATM |
|---|---:|---:|---:|---:|
| Heston | **1.02** | 0.74 | 0.88 | 0.70 |
| Bates | 1.43 | 1.02 | **0.71** | **0.57** |
| Rough Heston (Volterra form) | 1.99 | **0.48** | 0.86 | 0.67 |

*Figure 6 / table. A: models calibrated on expiries ≥ 45 days price the 18 unseen
expiries < 30 days (701 quotes; the forward-variance input also uses only long expiries).
Near the money the rough model extrapolates the short end best - it carries the
power-law skew into maturities it never saw - while Bates, whose jumps were fitted to
long-dated wings, extrapolates worst. On the full surface Heston is the most robust;
the rough model's square-root wings are the weak point. B: calibrated on every other
expiry of the 12, priced on the 38 others: Bates is best, Heston and rough similar.*

## 10. Model risk

![Model risk](figures/model_risk.png)

| product (6 months, % of forward) | Heston | rough Heston | difference |
|---|---:|---:|---:|
| Down-and-in put (K = 100%, B = 85%) | 3.488 ± 0.014 | 3.472 ± 0.015 | −0.4% |
| Forward-start ATM call (3m → 6m) | 3.068 ± 0.028 | 3.133 ± 0.028 | +2.1% |
| Cliquet (monthly, cap/floor 3%) | 3.081 ± 0.013 | 3.153 ± 0.013 | +2.3% |

*Figure 7 / table (± 2 s.e.). Both models are calibrated to the same near-the-money
surface and priced on the same Monte Carlo engine (252 steps, 100 000 paths). Each
estimate uses the 6-month ATM European on the same paths as a control variate anchored
to the market price, which removes the discretisation bias of Figure V and the residual
vanilla mismatch (0.2 vol points) between the two calibrations. What remains is due to
the dynamics: products that depend on forward volatility (forward start, cliquet) are
priced 2% higher by the rough model (forward vol 15.71% vs 15.38%); the barrier, which
mostly depends on the terminal smile, is not.*

## 11. Limitations and next steps

* **One day of data.** Calibration stability, P&L of hedges and parameter dynamics need a
  history of surfaces. `python -m hestonsmile.data` stores a dated snapshot; running it
  daily builds that history. Historical option data (e.g. OptionMetrics) would allow a
  proper hedging study.
* **European SPX only.** Single-stock options are American; the pipeline would need an
  early-exercise adjustment.
* **Rough Heston is one rough model.** Its square-root vol-of-vol ties skew to the
  variance level. Rough Bergomi (lognormal vol-of-vol) is the natural next model; it has
  no characteristic function, so its calibration would use a neural-network surrogate
  trained on Monte Carlo prices (deep calibration, Horvath, Muguruza & Tomas 2021) - the
  Monte Carlo engine here is the data generator.
* **Monte Carlo for rough models.** The positive-part bias decays like $n^{-0.4}$; a
  positivity-preserving scheme (e.g. multifactor "lifted" approximations with implicit
  steps) would make exotic pricing cheaper.
* **Variance swaps** are computed from a discrete, truncated strip and inherit its bias;
  the jump/wing premium in the variance-swap level is one reason the 3-parameter κ = 0
  model cannot match the ATM level exactly.

## References

See the [README](../README.md#references).
