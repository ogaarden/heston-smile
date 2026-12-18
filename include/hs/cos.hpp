#pragma once
// Fourier-cosine (COS) pricing of European options (Fang & Oosterlee 2008), with
// payoff coefficients relative to the forward (strike-robust variant, Le Floc'h 2020).
//
// The density of X = log(F_T/F_0) is expanded in a cosine series on [a, b];
// the payoff coefficients are computed analytically. One set of
// characteristic-function evaluations prices every strike of a maturity,
// which is what makes calibration of the rough Heston model affordable.
//
// Puts are priced by COS (bounded payoff, robust to a wide truncation range)
// and calls are obtained from put-call parity, as recommended by
// Fang & Oosterlee.

#include <vector>

#include "hs/models.hpp"

namespace hs {

struct CosConfig {
    int nMax = 4096;      // hard cap on the number of cosine terms (adaptive stop below)
    double L = 10.0;      // truncation half-width: L * sqrt(c2 + sqrt(c4))
    double tol = 1e-13;   // stop once |phi(u_k)| < tol for `tailTerms` consecutive terms
    int tailTerms = 4;
    int block = 32;       // phi is evaluated in blocks (parallel inside the model)
};

// Discounted prices for strikes K at maturity T. isCall[j] != 0 for calls.
std::vector<double> cosPrices(const Model& model, double T, double F, double D,
                              const std::vector<double>& K, const std::vector<char>& isCall,
                              const CosConfig& cfg = {});

// Number of cosine terms the last call to cosPrices on this thread used (diagnostics).
int lastCosTerms();

}  // namespace hs
