// Flat C interface so the library can be driven from Python via ctypes
// (no compiled Python extension needed; works with any Python build).
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <string>
#include <vector>

#include "hs/black_scholes.hpp"
#include "hs/calibration.hpp"
#include "hs/cos.hpp"
#include "hs/models.hpp"
#include "hs/monte_carlo.hpp"

#if defined(_WIN32)
#define HS_API extern "C" __declspec(dllexport)
#else
#define HS_API extern "C" __attribute__((visibility("default")))
#endif

namespace {
thread_local std::string gError;
hs::ForwardVariance curve(int n, const double* t, const double* xi) {
    hs::ForwardVariance c;
    if (n > 0 && t && xi) { c.t.assign(t, t + n); c.xi.assign(xi, xi + n); }
    return c;
}
int fail(const std::exception& e) { gError = e.what(); return 1; }
}  // namespace

HS_API const char* hs_last_error() { return gError.c_str(); }

HS_API int hs_param_count(int model) {
    try { return static_cast<int>(hs::paramInfo(static_cast<hs::ModelType>(model)).size()); }
    catch (...) { return -1; }
}

HS_API int hs_cf(int model, const double* params, int np, double T, const double* u, int n,
                 double* outRe, double* outIm, int roughSteps, int nfv, const double* fvT, const double* fvXi) {
    try {
        auto c = curve(nfv, fvT, fvXi);
        auto m = hs::makeModel(static_cast<hs::ModelType>(model), std::vector<double>(params, params + np), roughSteps, &c);
        std::vector<hs::cplx> phi;
        m->charFunc(std::vector<double>(u, u + n), T, phi);
        for (int k = 0; k < n; ++k) { outRe[k] = phi[k].real(); outIm[k] = phi[k].imag(); }
        return 0;
    } catch (const std::exception& e) { return fail(e); }
}

HS_API int hs_price(int model, const double* params, int np, double T, double F, double D,
                    const double* K, const int* isCall, int n, double* out, int roughSteps,
                    int nfv, const double* fvT, const double* fvXi) {
    try {
        auto cv = curve(nfv, fvT, fvXi);
        auto m = hs::makeModel(static_cast<hs::ModelType>(model), std::vector<double>(params, params + np), roughSteps, &cv);
        std::vector<char> c(isCall, isCall + n);
        auto p = hs::cosPrices(*m, T, F, D, std::vector<double>(K, K + n), c);
        std::memcpy(out, p.data(), sizeof(double) * n);
        return 0;
    } catch (const std::exception& e) { return fail(e); }
}

HS_API int hs_implied_vol(const double* price, const double* F, const double* K, const double* T,
                          const double* D, const int* isCall, int n, double* out) {
    for (int i = 0; i < n; ++i) out[i] = hs::impliedVol(price[i], F[i], K[i], T[i], D[i], isCall[i] != 0);
    return 0;
}

HS_API int hs_black_price(const double* sigma, const double* F, const double* K, const double* T,
                          const double* D, const int* isCall, int n, double* out) {
    for (int i = 0; i < n; ++i) out[i] = hs::blackPrice(F[i], K[i], T[i], D[i], sigma[i], isCall[i] != 0);
    return 0;
}

// outStats = [rmseIv, maeIv, maxAbsIv, cost, iterations, evaluations, seconds, converged]
HS_API int hs_calibrate(int model, int nq, const double* T, const double* K, const double* F,
                        const double* D, const int* isCall, const double* price, const double* iv,
                        const double* weight, const double* fixed, const double* init, int nStarts,
                        int maxIter, int roughSteps, unsigned seed, int nfv, const double* fvT,
                        const double* fvXi, double* outParams, double* outStats, double* outModelIv,
                        double* outStdErr, double* outCorr) {
    try {
        auto type = static_cast<hs::ModelType>(model);
        const int np = static_cast<int>(hs::paramInfo(type).size());
        std::vector<hs::Quote> q(nq);
        for (int i = 0; i < nq; ++i) q[i] = {T[i], K[i], F[i], D[i], isCall[i] != 0, price[i], iv[i], weight[i]};
        hs::CalibOptions opt;
        opt.nStarts = nStarts;
        opt.maxIter = maxIter;
        opt.roughSteps = roughSteps;
        opt.seed = seed;
        opt.xi0 = curve(nfv, fvT, fvXi);
        if (fixed) opt.fixed.assign(fixed, fixed + np);
        if (init) opt.init.assign(init, init + np);
        auto r = hs::calibrate(type, q, opt);
        for (int k = 0; k < np; ++k) outParams[k] = r.params[k];
        double stats[8] = {r.rmseIv, r.maeIv, r.maxAbsIv, r.cost, double(r.iterations),
                           double(r.evaluations), r.seconds, r.converged ? 1.0 : 0.0};
        std::memcpy(outStats, stats, sizeof(stats));
        if (outModelIv) std::memcpy(outModelIv, r.modelIv.data(), sizeof(double) * nq);
        if (outStdErr) std::memcpy(outStdErr, r.stdErr.data(), sizeof(double) * np);
        if (outCorr) std::memcpy(outCorr, r.corr.data(), sizeof(double) * np * np);
        return 0;
    } catch (const std::exception& e) { return fail(e); }
}

HS_API int hs_mc_rough(const double* params, int np, double T, double F, double D, const double* K,
                       const int* isCall, int n, int nSteps, int nPaths, unsigned long long seed,
                       int nfv, const double* fvT, const double* fvXi, double* outPrice, double* outStdErr) {
    try {
        std::vector<char> c(isCall, isCall + n);
        auto cv = curve(nfv, fvT, fvXi);
        auto r = hs::mcRoughHeston(std::vector<double>(params, params + np), T, F, D,
                                   std::vector<double>(K, K + n), c, nSteps, nPaths, seed,
                                   cv.empty() ? nullptr : &cv);
        std::memcpy(outPrice, r.price.data(), sizeof(double) * n);
        std::memcpy(outStdErr, r.stdErr.data(), sizeof(double) * n);
        return 0;
    } catch (const std::exception& e) { return fail(e); }
}

HS_API int hs_mc_paths(const double* params, int np, double T, int nSteps, int nPaths, unsigned long long seed,
                       int nfv, const double* fvT, const double* fvXi, double* out) {
    try {
        auto cv = curve(nfv, fvT, fvXi);
        auto x = hs::simulateRoughHestonPaths(std::vector<double>(params, params + np), T, nSteps, nPaths, seed,
                                              cv.empty() ? nullptr : &cv);
        std::memcpy(out, x.data(), sizeof(double) * x.size());
        return 0;
    } catch (const std::exception& e) { return fail(e); }
}
