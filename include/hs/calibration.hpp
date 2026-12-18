#pragma once
// Calibration of Heston / Bates / rough Heston to an implied-volatility surface.
//
// Objective (vega-scaled price residuals ~ implied-vol residuals):
//     r_i = sqrt(w_i) * (P_model_i - P_mkt_i) / vega_i
// minimised with Levenberg-Marquardt in an unconstrained space
//     p = lo + (hi - lo) * sigmoid(x),
// so box constraints hold without penalty terms (no Feller penalty: calibrated
// equity-index parameters typically violate it and the pricer does not need it).
// A short multi-start phase guards against the long, flat valleys that make
// stochastic-volatility calibration ill-posed.

#include <vector>

#include "hs/cos.hpp"
#include "hs/models.hpp"
#include "hs/optim.hpp"

namespace hs {

struct Quote {
    double T;        // year fraction
    double K;        // strike
    double F;        // forward for maturity T (from put-call parity)
    double D;        // discount factor for maturity T
    bool isCall;
    double price;    // market mid
    double iv;       // market implied vol of `price`
    double weight;   // user weight (e.g. 1 / (n quotes in expiry), liquidity)
};

struct CalibOptions {
    int maxIter = 100;          // LM iterations of the final refinement
    int nStarts = 6;            // multi-start candidates (incl. `init` if given)
    int startIter = 10;         // LM iterations per candidate in the scouting phase
    unsigned seed = 7;
    int roughSteps = 160;       // Adams steps for rough Heston
    CosConfig cos;
    std::vector<double> fixed;  // optional, size = n params; NaN = free, value = fixed
    std::vector<double> init;   // optional starting point (natural parameters)
    ForwardVariance xi0;        // required for RoughHestonFV
};

struct CalibResult {
    ModelType type;
    std::vector<double> params;
    std::vector<double> modelPrice, modelIv;  // per quote
    double rmseIv = 0, maeIv = 0, maxAbsIv = 0;  // in vol units (0.01 = 1 vol point)
    double cost = 0;
    int iterations = 0, evaluations = 0;
    bool converged = false;
    double seconds = 0;
    // Gauss-Newton standard errors and correlation matrix (free parameters,
    // natural units; fixed parameters get stdErr = 0). Reveal identifiability.
    std::vector<double> stdErr;
    std::vector<double> corr;  // n x n row-major
};

// Prices every quote with the given model (grouped by maturity internally).
std::vector<double> modelPrices(const Model& model, const std::vector<Quote>& q,
                                const CosConfig& cos = {});

CalibResult calibrate(ModelType type, const std::vector<Quote>& quotes, const CalibOptions& opt = {});

}  // namespace hs
