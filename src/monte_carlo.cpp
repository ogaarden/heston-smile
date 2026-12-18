#include "hs/monte_carlo.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace hs {

namespace {

struct Scheme {
    int n;
    double dt, kappa, theta, sigma, rho, v0;
    std::vector<double> Kd;    // drift weights  int_{cell} K(t_i - s) ds, index m = i - j >= 1
    std::vector<double> Kavg;  // cell-averaged kernel Kd / dt
    double cov, sdTilde;       // exact nearest-cell bivariate Gaussian
    std::vector<double> base;  // v0, or xi0(t_i) in forward-variance form
};

Scheme makeScheme(const std::vector<double>& p, double T, int n, const ForwardVariance* xi0) {
    Scheme s;
    s.n = n;
    s.dt = T / n;
    double H;
    if (xi0) {
        if (p.size() != 3 && p.size() != 4)
            throw std::invalid_argument("forward-variance MC needs {nu, rho, H[, kappa]}");
        s.kappa = p.size() == 4 ? p[3] : 0.0; s.theta = 0.0; s.sigma = p[0]; s.rho = p[1]; H = p[2];
        s.v0 = (*xi0)(0.0);
        s.base.resize(n + 1);
        for (int i = 0; i <= n; ++i) s.base[i] = (*xi0)(i * s.dt);
    } else {
        if (p.size() != 6) throw std::invalid_argument("rough Heston MC needs 6 parameters");
        s.kappa = p[0]; s.theta = p[1]; s.sigma = p[2]; s.rho = p[3]; s.v0 = p[4]; H = p[5];
        s.base.assign(n + 1, s.v0);
    }
    const double alpha = H + 0.5;
    const double g1 = std::tgamma(alpha + 1.0), g = std::tgamma(alpha);
    s.Kd.resize(n + 1);
    s.Kavg.resize(n + 1);
    for (int m = 1; m <= n; ++m) {
        s.Kd[m] = (std::pow(m, alpha) - std::pow(m - 1.0, alpha)) * std::pow(s.dt, alpha) / g1;
        s.Kavg[m] = s.Kd[m] / s.dt;
    }
    // Over the last cell [t_j, t_j + dt]: W~ = int K(t_{j+1} - s) dW_s and dW.
    const double var = std::pow(s.dt, 2.0 * alpha - 1.0) / ((2.0 * alpha - 1.0) * g * g);
    s.cov = std::pow(s.dt, alpha) / g1;
    s.sdTilde = std::sqrt(std::max(var - s.cov * s.cov / s.dt, 0.0));
    return s;
}

// Simulates one path; writes log-forward on the grid into X (size n+1).
// `z` holds 3n standard normals.
void simulatePath(const Scheme& s, const double* z, std::vector<double>& V, std::vector<double>& drift,
                  std::vector<double>& noise, std::vector<double>& X) {
    const int n = s.n;
    const double sqdt = std::sqrt(s.dt), rhoBar = std::sqrt(1.0 - s.rho * s.rho);
    V[0] = s.v0;
    X[0] = 0.0;
    double lastTilde = 0.0;
    for (int i = 0; i < n; ++i) {
        const double vp = std::max(V[i], 0.0), sv = std::sqrt(vp);
        const double z1 = z[3 * i], z2 = z[3 * i + 1], z3 = z[3 * i + 2];
        const double dW = sqdt * z1;
        const double tilde = s.cov / sqdt * z1 + s.sdTilde * z2;
        drift[i] = s.kappa * (s.theta - vp);
        noise[i] = s.sigma * sv * dW;
        lastTilde = s.sigma * sv * tilde;
        X[i + 1] = X[i] - 0.5 * vp * s.dt + sv * (s.rho * dW + rhoBar * sqdt * z3);

        // V_{i+1} = v0 + sum_{j<=i} Kd_{i+1-j} drift_j + sum_{j<i} Kavg_{i+1-j} noise_j + exact last cell
        double v = s.base[i + 1] + lastTilde;
        for (int j = 0; j <= i; ++j) v += s.Kd[i + 1 - j] * drift[j];
        for (int j = 0; j < i; ++j) v += s.Kavg[i + 1 - j] * noise[j];
        V[i + 1] = v;
    }
}

}  // namespace

McResult mcRoughHeston(const std::vector<double>& p, double T, double F, double D,
                       const std::vector<double>& K, const std::vector<char>& isCall,
                       int nSteps, int nPaths, unsigned long long seed, const ForwardVariance* xi0) {
    const Scheme s = makeScheme(p, T, nSteps, xi0);
    const int nK = static_cast<int>(K.size());
    const int chunk = 512;                       // antithetic pairs per chunk
    const int nPairs = std::max(1, nPaths / 2);
    const int nChunks = (nPairs + chunk - 1) / chunk;

    std::vector<double> sum(nK, 0.0), sum2(nK, 0.0);
#pragma omp parallel
    {
        std::vector<double> lsum(nK, 0.0), lsum2(nK, 0.0);
        std::vector<double> z(3 * nSteps), zn(3 * nSteps), V(nSteps + 1), dr(nSteps), no(nSteps), X(nSteps + 1);
#pragma omp for schedule(dynamic)
        for (int c = 0; c < nChunks; ++c) {
            std::mt19937_64 rng(seed * 1000003ULL + static_cast<unsigned long long>(c));
            std::normal_distribution<double> N01;
            int pairs = std::min(chunk, nPairs - c * chunk);
            for (int pth = 0; pth < pairs; ++pth) {
                for (auto& v : z) v = N01(rng);
                for (size_t k = 0; k < z.size(); ++k) zn[k] = -z[k];
                simulatePath(s, z.data(), V, dr, no, X);
                double FT1 = F * std::exp(X[nSteps]);
                simulatePath(s, zn.data(), V, dr, no, X);
                double FT2 = F * std::exp(X[nSteps]);
                for (int j = 0; j < nK; ++j) {
                    // Put payoff (bounded); calls via parity -> martingale-consistent.
                    double pay = 0.5 * (std::max(K[j] - FT1, 0.0) + std::max(K[j] - FT2, 0.0));
                    lsum[j] += pay;
                    lsum2[j] += pay * pay;
                }
            }
        }
#pragma omp critical
        for (int j = 0; j < nK; ++j) { sum[j] += lsum[j]; sum2[j] += lsum2[j]; }
    }

    McResult r;
    r.price.resize(nK);
    r.stdErr.resize(nK);
    for (int j = 0; j < nK; ++j) {
        double mean = sum[j] / nPairs;
        double var = std::max(sum2[j] / nPairs - mean * mean, 0.0);
        double put = D * mean;
        r.price[j] = isCall[j] ? put + D * (F - K[j]) : put;
        r.stdErr[j] = D * std::sqrt(var / nPairs);
    }
    return r;
}

std::vector<double> simulateRoughHestonPaths(const std::vector<double>& p, double T, int nSteps,
                                             int nPaths, unsigned long long seed,
                                             const ForwardVariance* xi0) {
    const Scheme s = makeScheme(p, T, nSteps, xi0);
    std::vector<double> out(static_cast<size_t>(nPaths) * (nSteps + 1));
    const int chunk = 256;
    const int nChunks = (nPaths + chunk - 1) / chunk;
#pragma omp parallel
    {
        std::vector<double> z(3 * nSteps), V(nSteps + 1), dr(nSteps), no(nSteps), X(nSteps + 1);
#pragma omp for schedule(dynamic)
        for (int c = 0; c < nChunks; ++c) {
            std::mt19937_64 rng(seed * 1000003ULL + static_cast<unsigned long long>(c));
            std::normal_distribution<double> N01;
            int cnt = std::min(chunk, nPaths - c * chunk);
            for (int k = 0; k < cnt; ++k) {
                for (auto& v : z) v = N01(rng);
                simulatePath(s, z.data(), V, dr, no, X);
                std::copy(X.begin(), X.end(), out.begin() + static_cast<size_t>(c * chunk + k) * (nSteps + 1));
            }
        }
    }
    return out;
}

}  // namespace hs
