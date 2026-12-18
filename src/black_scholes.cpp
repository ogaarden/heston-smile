#include "hs/black_scholes.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace hs {

namespace {
constexpr double kInvSqrt2Pi = 0.39894228040143267794;

// Undiscounted Black call on unit forward: c(k, s) with k = log(K/F), s = sigma*sqrt(T).
double normCall(double k, double s) {
    if (s <= 0.0) return std::max(1.0 - std::exp(k), 0.0);
    double d1 = -k / s + 0.5 * s;
    double d2 = d1 - s;
    return normCdf(d1) - std::exp(k) * normCdf(d2);
}
}  // namespace

double normCdf(double x) { return 0.5 * std::erfc(-x * 0.70710678118654752440); }

double normPdf(double x) { return kInvSqrt2Pi * std::exp(-0.5 * x * x); }

double blackPrice(double F, double K, double T, double D, double sigma, bool isCall) {
    double s = sigma * std::sqrt(std::max(T, 0.0));
    double call = D * F * normCall(std::log(K / F), s);
    return isCall ? call : call - D * (F - K);
}

double blackVega(double F, double K, double T, double D, double sigma) {
    if (sigma <= 0.0 || T <= 0.0) return 0.0;
    double sqT = std::sqrt(T);
    double d1 = (std::log(F / K) + 0.5 * sigma * sigma * T) / (sigma * sqT);
    return D * F * normPdf(d1) * sqT;
}

double impliedVol(double price, double F, double K, double T, double D, bool isCall) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (!(price > 0.0) || !(T > 0.0) || !(F > 0.0) || !(K > 0.0) || !(D > 0.0)) return nan;

    // Convert to an undiscounted OTM price on unit forward: OTM options carry
    // all the information and avoid catastrophic cancellation for deep ITM.
    double k = std::log(K / F);
    double c = price / (D * F);                       // normalised price of given type
    if (!isCall) c += 1.0 - std::exp(k);              // -> normalised call via parity
    double intrinsic = std::max(1.0 - std::exp(k), 0.0);
    if (c <= intrinsic + 1e-14 || c >= 1.0) return nan;

    // Work in total volatility s = sigma sqrt(T); bracket [lo, hi].
    double lo = 1e-8, hi = 10.0;
    // Initial guess (Brenner-Subrahmanyam near ATM, safe elsewhere).
    double s = std::clamp(2.5066282746310002 * (c - 0.5 * intrinsic), 0.05, 2.0);
    if (std::abs(k) > 0.2) s = std::max(s, std::sqrt(2.0 * std::abs(k)));

    for (int it = 0; it < 100; ++it) {
        double f = normCall(k, s) - c;
        if (std::abs(f) < 1e-14) break;
        if (f > 0.0) hi = s; else lo = s;
        double d1 = -k / s + 0.5 * s;
        double vega = normPdf(d1);                    // dc/ds on unit forward
        double next = (vega > 1e-14) ? s - f / vega : 0.5 * (lo + hi);
        if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);
        if (std::abs(next - s) < 1e-15 * std::max(1.0, s)) { s = next; break; }
        s = next;
    }
    return s / std::sqrt(T);
}

}  // namespace hs
