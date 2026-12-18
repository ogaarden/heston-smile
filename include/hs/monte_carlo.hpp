#pragma once
// Monte Carlo for the rough Heston model: an independent check of the
// Fourier/fractional-Riccati pricer, and the engine for path-dependent
// (model-risk) experiments.
//
// Variance is simulated with the hybrid scheme of Bennedsen, Lunde & Pakkanen
// (2017) adapted to the Volterra Heston SDE: the singular kernel on the most
// recent step is integrated exactly (bivariate Gaussian), older steps use the
// cell-averaged kernel. H = 1/2 reduces to a plain Euler scheme for Heston.
// Cost is O(nSteps^2) per path. Results are deterministic for a given seed,
// independent of the number of threads.

#include <vector>

#include "hs/models.hpp"

namespace hs {

struct McResult {
    std::vector<double> price;   // discounted
    std::vector<double> stdErr;
};

// p = {kappa, theta, sigma, rho, v0, H}, or, if xi0 is given (affine Volterra
// form with input curve g0 = xi0), p = {nu, rho, H} (kappa = 0) or {nu, rho, H, kappa}.
McResult mcRoughHeston(const std::vector<double>& p, double T, double F, double D,
                       const std::vector<double>& K, const std::vector<char>& isCall,
                       int nSteps, int nPaths, unsigned long long seed = 1,
                       const ForwardVariance* xi0 = nullptr);

// Simulated terminal and running quantities for path-dependent payoffs:
// returns, for each path, log(F_t/F_0) on the time grid (row-major nPaths x (nSteps+1)).
std::vector<double> simulateRoughHestonPaths(const std::vector<double>& p, double T, int nSteps,
                                             int nPaths, unsigned long long seed = 1,
                                             const ForwardVariance* xi0 = nullptr);

}  // namespace hs
