#pragma once
// Black-Scholes / Black-76 utilities in forward form.
//
// All prices are expressed through the forward F = S e^{(r-q)T} and the
// discount factor D = e^{-rT}, so dividends, repo and rates never have to be
// hard-coded: they are absorbed into (F, D), which we infer from put-call parity.

namespace hs {

double normCdf(double x);
double normPdf(double x);

// Black-76 price of a European option. isCall=false gives a put.
double blackPrice(double F, double K, double T, double D, double sigma, bool isCall);

// dPrice/dsigma.
double blackVega(double F, double K, double T, double D, double sigma);

// Implied volatility from a price. Returns NaN if the price violates the
// no-arbitrage bounds. Robust: safeguarded Newton on total volatility with a
// bisection fallback, always run on the out-of-the-money side of parity.
double impliedVol(double price, double F, double K, double T, double D, bool isCall);

}  // namespace hs
