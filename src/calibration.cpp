#include "hs/calibration.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>

#include "hs/black_scholes.hpp"

namespace hs {

namespace {

struct Group {
    double T, F, D;
    std::vector<size_t> idx;
    std::vector<double> K;
    std::vector<char> isCall;
};

std::vector<Group> groupByMaturity(const std::vector<Quote>& q) {
    std::map<double, Group> m;
    for (size_t i = 0; i < q.size(); ++i) {
        auto& g = m[q[i].T];
        if (g.idx.empty()) { g.T = q[i].T; g.F = q[i].F; g.D = q[i].D; }
        g.idx.push_back(i);
        g.K.push_back(q[i].K);
        g.isCall.push_back(q[i].isCall ? 1 : 0);
    }
    std::vector<Group> out;
    for (auto& kv : m) out.push_back(std::move(kv.second));
    return out;
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double logit(double y) { y = std::clamp(y, 1e-9, 1.0 - 1e-9); return std::log(y / (1.0 - y)); }

// Plausible ranges for random starting points (much tighter than the hard bounds).
struct StartRange { double lo, hi; bool logScale; };
StartRange startRange(const std::string& name) {
    if (name == "kappa") return {0.3, 5.0, true};
    if (name == "theta") return {0.01, 0.15, true};
    if (name == "sigma") return {0.2, 2.0, true};
    if (name == "rho") return {-0.95, -0.3, false};
    if (name == "v0") return {0.005, 0.15, true};
    if (name == "lambda") return {0.05, 1.0, true};
    if (name == "muJ") return {-0.3, 0.0, false};
    if (name == "sigmaJ") return {0.02, 0.3, true};
    if (name == "H") return {0.03, 0.45, false};
    if (name == "nu") return {0.1, 1.5, true};
    if (name == "b0") return {0.01, 0.08, true};
    if (name == "b1") return {-0.03, 0.03, false};
    if (name == "b2") return {-0.05, 0.1, false};
    if (name == "tau") return {0.05, 2.0, true};
    return {0.0, 1.0, false};
}

std::vector<double> defaultStart(ModelType t) {
    switch (t) {
        case ModelType::Heston: return {1.5, 0.04, 0.6, -0.7, 0.03};
        case ModelType::Bates: return {1.5, 0.04, 0.5, -0.7, 0.03, 0.2, -0.1, 0.1};
        case ModelType::RoughHeston: return {0.5, 0.04, 0.5, -0.7, 0.03, 0.15};
        case ModelType::RoughHestonFV: return {0.4, -0.7, 0.15};
        case ModelType::RoughHestonNS: return {0.4, -0.7, 0.15, 0.5, 0.04, -0.01, 0.0, 0.5};
    }
    return {};
}

}  // namespace

std::vector<double> modelPrices(const Model& model, const std::vector<Quote>& q, const CosConfig& cos) {
    std::vector<double> out(q.size());
    for (const auto& g : groupByMaturity(q)) {
        auto p = cosPrices(model, g.T, g.F, g.D, g.K, g.isCall, cos);
        for (size_t j = 0; j < g.idx.size(); ++j) out[g.idx[j]] = p[j];
    }
    return out;
}

CalibResult calibrate(ModelType type, const std::vector<Quote>& quotes, const CalibOptions& opt) {
    auto t0 = std::chrono::steady_clock::now();
    if (quotes.empty()) throw std::invalid_argument("calibrate: no quotes");
    const auto& info = paramInfo(type);
    const size_t np = info.size();

    std::vector<double> fixed = opt.fixed;
    if (fixed.empty()) fixed.assign(np, std::numeric_limits<double>::quiet_NaN());
    if (fixed.size() != np) throw std::invalid_argument("calibrate: fixed has wrong size");
    std::vector<size_t> freeIdx;
    for (size_t k = 0; k < np; ++k)
        if (std::isnan(fixed[k])) freeIdx.push_back(k);
    const size_t nf = freeIdx.size();

    const auto groups = groupByMaturity(quotes);

    // Market vegas (floored: deep OTM quotes must not explode the residuals).
    std::vector<double> scale(quotes.size());
    for (size_t i = 0; i < quotes.size(); ++i) {
        const auto& q = quotes[i];
        // Quotes without a valid implied vol carry no information: weight 0.
        if (!std::isfinite(q.iv) || !std::isfinite(q.price) || !(q.weight > 0.0)) { scale[i] = 0.0; continue; }
        double v = blackVega(q.F, q.K, q.T, q.D, q.iv);
        double floor = 1e-3 * q.D * q.F * std::sqrt(q.T);
        scale[i] = std::sqrt(q.weight) / std::max(v, floor);
    }

    auto toNatural = [&](const std::vector<double>& x) {
        std::vector<double> p = fixed;
        for (size_t j = 0; j < nf; ++j) {
            const auto& pi = info[freeIdx[j]];
            p[freeIdx[j]] = pi.lower + (pi.upper - pi.lower) * sigmoid(x[j]);
        }
        return p;
    };
    auto toFree = [&](const std::vector<double>& p) {
        std::vector<double> x(nf);
        for (size_t j = 0; j < nf; ++j) {
            const auto& pi = info[freeIdx[j]];
            x[j] = logit((p[freeIdx[j]] - pi.lower) / (pi.upper - pi.lower));
        }
        return x;
    };

    ResidualFn residuals = [&](const std::vector<double>& x, std::vector<double>& r) {
        r.assign(quotes.size(), 0.0);
        std::vector<double> p = toNatural(x);
        std::unique_ptr<Model> model;
        try {
            model = makeModel(type, p, opt.roughSteps, &opt.xi0);
        } catch (...) {
            r.assign(quotes.size(), std::numeric_limits<double>::infinity());
            return;
        }
        for (const auto& g : groups) {
            std::vector<double> pr;
            try {
                pr = cosPrices(*model, g.T, g.F, g.D, g.K, g.isCall, opt.cos);
            } catch (...) {
                pr.assign(g.K.size(), std::numeric_limits<double>::infinity());
            }
            for (size_t j = 0; j < g.idx.size(); ++j) {
                size_t i = g.idx[j];
                r[i] = (scale[i] == 0.0) ? 0.0 : scale[i] * (pr[j] - quotes[i].price);
            }
        }
    };

    // ---- Multi-start scouting ------------------------------------------------
    std::vector<std::vector<double>> starts;
    std::vector<double> base = opt.init.empty() ? defaultStart(type) : opt.init;
    for (size_t k = 0; k < np; ++k)
        if (!std::isnan(fixed[k])) base[k] = fixed[k];
    starts.push_back(base);
    std::mt19937_64 rng(opt.seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    for (int s = 1; s < opt.nStarts; ++s) {
        std::vector<double> p = base;
        for (size_t k : freeIdx) {
            auto sr = startRange(info[k].name);
            double u = U(rng);
            p[k] = sr.logScale ? std::exp(std::log(sr.lo) + u * (std::log(sr.hi) - std::log(sr.lo)))
                               : sr.lo + u * (sr.hi - sr.lo);
        }
        starts.push_back(p);
    }

    LMOptions scout;
    scout.maxIter = opt.startIter;
    LMResult best;
    best.cost = std::numeric_limits<double>::infinity();
    int totalEvals = 0;
    if (nf == 0) {
        best.x = {};
        std::vector<double> r;
        residuals(best.x, r);
        best.cost = 0;
        for (double v : r) best.cost += 0.5 * v * v;
    } else {
        for (const auto& s : starts) {
            LMResult lr = levenbergMarquardt(residuals, toFree(s), scout);
            totalEvals += lr.evaluations;
            if (best.x.empty() || lr.cost < best.cost) best = lr;
        }
        LMOptions fin;
        fin.maxIter = opt.maxIter;
        LMResult lr = levenbergMarquardt(residuals, best.x, fin);
        totalEvals += lr.evaluations;
        best = lr;
    }

    // ---- Report -------------------------------------------------------------
    CalibResult res;
    res.type = type;
    res.params = toNatural(best.x);
    res.cost = best.cost;
    res.iterations = best.iterations;
    res.evaluations = totalEvals;
    res.converged = best.converged;

    auto model = makeModel(type, res.params, opt.roughSteps, &opt.xi0);
    res.modelPrice = modelPrices(*model, quotes, opt.cos);
    res.modelIv.resize(quotes.size());
    double se = 0, ae = 0, mx = 0;
    int cnt = 0;
    for (size_t i = 0; i < quotes.size(); ++i) {
        const auto& q = quotes[i];
        res.modelIv[i] = impliedVol(res.modelPrice[i], q.F, q.K, q.T, q.D, q.isCall);
        if (std::isfinite(res.modelIv[i]) && std::isfinite(q.iv)) {
            double e = res.modelIv[i] - q.iv;
            se += e * e; ae += std::abs(e); mx = std::max(mx, std::abs(e)); ++cnt;
        }
    }
    res.rmseIv = cnt ? std::sqrt(se / cnt) : NAN;
    res.maeIv = cnt ? ae / cnt : NAN;
    res.maxAbsIv = mx;

    // Gauss-Newton covariance in natural units: J_p = J_x * diag(dx/dp).
    res.stdErr.assign(np, 0.0);
    res.corr.assign(np * np, 0.0);
    for (size_t k = 0; k < np; ++k) res.corr[k * np + k] = 1.0;
    if (nf > 0 && best.m > static_cast<int>(nf)) {
        const int m = best.m, n = static_cast<int>(nf);
        std::vector<double> JtJ(n * n, 0.0);
        std::vector<double> dpdx(n);
        for (int j = 0; j < n; ++j) {
            const auto& pi = info[freeIdx[j]];
            double s = sigmoid(best.x[j]);
            dpdx[j] = std::max((pi.upper - pi.lower) * s * (1.0 - s), 1e-12);
        }
        for (int i = 0; i < m; ++i)
            for (int a = 0; a < n; ++a)
                for (int b = 0; b < n; ++b)
                    JtJ[a * n + b] += best.jacobian[i * n + a] / dpdx[a] *
                                      best.jacobian[i * n + b] / dpdx[b];
        // Invert by Gauss-Jordan (n <= 8).
        std::vector<double> A = JtJ, inv(n * n, 0.0);
        for (int a = 0; a < n; ++a) inv[a * n + a] = 1.0;
        bool ok = true;
        for (int c = 0; c < n && ok; ++c) {
            int p = c;
            for (int r = c + 1; r < n; ++r)
                if (std::abs(A[r * n + c]) > std::abs(A[p * n + c])) p = r;
            if (std::abs(A[p * n + c]) < 1e-300) { ok = false; break; }
            for (int k = 0; k < n; ++k) { std::swap(A[c * n + k], A[p * n + k]); std::swap(inv[c * n + k], inv[p * n + k]); }
            double d = A[c * n + c];
            for (int k = 0; k < n; ++k) { A[c * n + k] /= d; inv[c * n + k] /= d; }
            for (int r = 0; r < n; ++r) {
                if (r == c) continue;
                double f = A[r * n + c];
                for (int k = 0; k < n; ++k) { A[r * n + k] -= f * A[c * n + k]; inv[r * n + k] -= f * inv[c * n + k]; }
            }
        }
        if (ok) {
            // Residuals are in (weighted) vol units; s^2 = RSS / (m - n).
            double s2 = 2.0 * best.cost / (m - n);
            for (int a = 0; a < n; ++a) res.stdErr[freeIdx[a]] = std::sqrt(std::max(inv[a * n + a] * s2, 0.0));
            for (int a = 0; a < n; ++a)
                for (int b = 0; b < n; ++b) {
                    double den = std::sqrt(std::max(inv[a * n + a] * inv[b * n + b], 1e-300));
                    res.corr[freeIdx[a] * np + freeIdx[b]] = inv[a * n + b] / den;
                }
        }
    }
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

}  // namespace hs
