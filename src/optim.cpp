#include "hs/optim.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace hs {

namespace {
double halfSq(const std::vector<double>& r) {
    double s = 0.0;
    for (double v : r) s += v * v;
    return 0.5 * s;
}

bool allFinite(const std::vector<double>& r) {
    for (double v : r)
        if (!std::isfinite(v)) return false;
    return true;
}

// Solve the symmetric positive definite system A x = b (n small) by Cholesky.
bool cholSolve(std::vector<double> A, std::vector<double> b, int n, std::vector<double>& x) {
    for (int j = 0; j < n; ++j) {
        double d = A[j * n + j];
        for (int k = 0; k < j; ++k) d -= A[j * n + k] * A[j * n + k];
        if (!(d > 0.0)) return false;
        d = std::sqrt(d);
        A[j * n + j] = d;
        for (int i = j + 1; i < n; ++i) {
            double s = A[i * n + j];
            for (int k = 0; k < j; ++k) s -= A[i * n + k] * A[j * n + k];
            A[i * n + j] = s / d;
        }
    }
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= A[i * n + k] * b[k];
        b[i] = s / A[i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int k = i + 1; k < n; ++k) s -= A[k * n + i] * b[k];
        b[i] = s / A[i * n + i];
    }
    x = b;
    return true;
}
}  // namespace

LMResult levenbergMarquardt(const ResidualFn& f, std::vector<double> x, const LMOptions& opt) {
    LMResult res;
    const int n = static_cast<int>(x.size());
    std::vector<double> r, rTrial, rPert;
    f(x, r);
    res.evaluations = 1;
    const int m = static_cast<int>(r.size());
    if (!allFinite(r)) {
        res.x = x;
        res.cost = std::numeric_limits<double>::infinity();
        return res;
    }
    double cost = halfSq(r);

    std::vector<double> J(static_cast<size_t>(m) * n), JtJ(n * n), g(n), step(n);
    auto jacobian = [&]() {
        for (int j = 0; j < n; ++j) {
            std::vector<double> xp = x;
            double h = opt.fdStep * std::max(1.0, std::abs(x[j]));
            xp[j] += h;
            f(xp, rPert);
            ++res.evaluations;
            for (int i = 0; i < m; ++i) {
                double d = (rPert[i] - r[i]) / h;
                J[static_cast<size_t>(i) * n + j] = std::isfinite(d) ? d : 0.0;
            }
        }
        std::fill(JtJ.begin(), JtJ.end(), 0.0);
        std::fill(g.begin(), g.end(), 0.0);
        for (int i = 0; i < m; ++i) {
            const double* Ji = &J[static_cast<size_t>(i) * n];
            for (int a = 0; a < n; ++a) {
                g[a] += Ji[a] * r[i];
                for (int b = 0; b <= a; ++b) JtJ[a * n + b] += Ji[a] * Ji[b];
            }
        }
        for (int a = 0; a < n; ++a)
            for (int b = 0; b < a; ++b) JtJ[b * n + a] = JtJ[a * n + b];
    };

    jacobian();
    double maxDiag = 0.0;
    for (int a = 0; a < n; ++a) maxDiag = std::max(maxDiag, JtJ[a * n + a]);
    double mu = 1e-3 * maxDiag, nu = 2.0;
    int stall = 0;

    for (int it = 0; it < opt.maxIter; ++it) {
        res.iterations = it + 1;
        double gInf = 0.0;
        for (double v : g) gInf = std::max(gInf, std::abs(v));
        if (gInf < opt.gradTol) { res.converged = true; res.reason = "gradient"; break; }

        // (J^T J + mu * diag(J^T J)) step = -g   (Marquardt scaling)
        std::vector<double> A = JtJ, rhs(n);
        for (int a = 0; a < n; ++a) {
            A[a * n + a] += mu * std::max(JtJ[a * n + a], 1e-12);
            rhs[a] = -g[a];
        }
        if (!cholSolve(A, rhs, n, step)) { mu *= nu; nu *= 2.0; continue; }
        if (std::getenv("HS_LM_DEBUG"))
            std::fprintf(stderr, "LM it=%d cost=%.6e mu=%.3e |g|=%.3e\n", it, cost, mu, gInf);

        double stepNorm = 0.0, xNorm = 0.0;
        for (int a = 0; a < n; ++a) { stepNorm += step[a] * step[a]; xNorm += x[a] * x[a]; }
        if (std::sqrt(stepNorm) < opt.stepTol * (std::sqrt(xNorm) + opt.stepTol)) {
            res.converged = true;
            res.reason = "step size";
            break;
        }

        std::vector<double> xTrial(n);
        for (int a = 0; a < n; ++a) xTrial[a] = x[a] + step[a];
        f(xTrial, rTrial);
        ++res.evaluations;
        double costTrial = allFinite(rTrial) ? halfSq(rTrial) : std::numeric_limits<double>::infinity();

        // Gain ratio: actual vs. predicted decrease of the quadratic model.
        double pred = 0.0;
        for (int a = 0; a < n; ++a)
            pred += 0.5 * step[a] * (mu * std::max(JtJ[a * n + a], 1e-12) * step[a] - g[a]);
        double rho = (cost - costTrial) / std::max(pred, 1e-300);

        if (rho > 0.0 && std::isfinite(costTrial)) {
            double relDec = (cost - costTrial) / std::max(cost, 1e-300);
            x = xTrial;
            r = rTrial;
            cost = costTrial;
            mu *= std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * rho - 1.0, 3));
            nu = 2.0;
            jacobian();
            stall = (relDec < opt.costTol) ? stall + 1 : 0;
            if (stall >= opt.stallIter) { res.converged = true; res.reason = "cost stalled"; break; }
        } else {
            mu *= nu;
            nu *= 2.0;
            if (mu > 1e20 * std::max(maxDiag, 1.0)) { res.reason = "damping overflow"; break; }
        }
    }

    res.x = x;
    res.cost = cost;
    res.m = m;
    res.n = n;
    res.jtjDiag.resize(n);
    for (int a = 0; a < n; ++a) res.jtjDiag[a] = JtJ[a * n + a];
    res.jacobian = J;
    return res;
}

}  // namespace hs
