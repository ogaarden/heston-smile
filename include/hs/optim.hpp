#pragma once
// Levenberg-Marquardt for nonlinear least squares  min_x 0.5 * ||r(x)||^2.
// Small dense problems (a handful of parameters, hundreds of residuals):
// forward-difference Jacobian, Marquardt diagonal scaling, Nielsen damping.

#include <functional>
#include <vector>

namespace hs {

using ResidualFn = std::function<void(const std::vector<double>& x, std::vector<double>& r)>;

struct LMOptions {
    int maxIter = 100;
    double gradTol = 1e-14;   // stop when ||J^T r||_inf < gradTol
    double stepTol = 1e-11;   // stop when relative step < stepTol
    // Stop after `stallIter` consecutive accepted steps with relative cost
    // decrease < costTol. A single tiny decrease is normal in the long, flat
    // valleys of stochastic-vol calibration and must not end the search.
    double costTol = 1e-10;
    int stallIter = 5;
    double fdStep = 1e-6;     // relative forward-difference step
};

struct LMResult {
    std::vector<double> x;
    double cost = 0.0;          // 0.5 ||r||^2
    int iterations = 0;
    int evaluations = 0;
    bool converged = false;
    const char* reason = "max iterations";
    std::vector<double> jtjDiag;  // diagonal of J^T J at the solution
    std::vector<double> jacobian; // row-major m x n Jacobian at the solution
    int m = 0, n = 0;
};

LMResult levenbergMarquardt(const ResidualFn& f, std::vector<double> x0, const LMOptions& opt = {});

}  // namespace hs
