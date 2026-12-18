#include "hs/cos.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hs {

namespace {
constexpr double kPi = 3.14159265358979323846;
thread_local int gLastTerms = 0;
}  // namespace

int lastCosTerms() { return gLastTerms; }

std::vector<double> cosPrices(const Model& model, double T, double F, double D,
                              const std::vector<double>& K, const std::vector<char>& isCall,
                              const CosConfig& cfg) {
    if (K.size() != isCall.size()) throw std::invalid_argument("cosPrices: size mismatch");
    std::vector<double> out(K.size(), 0.0);
    if (K.empty()) return out;
    if (T <= 0.0) {
        for (size_t j = 0; j < K.size(); ++j)
            out[j] = D * std::max(isCall[j] ? F - K[j] : K[j] - F, 0.0);
        return out;
    }

    // 1. Truncation range from the cumulants of X.
    double c1, c2, c4;
    model.cumulants(T, c1, c2, c4);
    if (!(c2 > 0.0) || !std::isfinite(c2)) throw std::runtime_error("cosPrices: invalid c2");
    const double halfWidth = cfg.L * std::sqrt(c2 + std::sqrt(c4));
    const double a = c1 - halfWidth, b = c1 + halfWidth, width = b - a;

    // 2. Series coefficients A_k = Re{phi(u_k) exp(-i u_k a)}, adaptive length.
    std::vector<double> A;
    A.reserve(cfg.nMax);
    std::vector<double> u;
    std::vector<cplx> phi;
    int small = 0;
    for (int k0 = 0; k0 < cfg.nMax && small < cfg.tailTerms; k0 += cfg.block) {
        int k1 = std::min(cfg.nMax, k0 + cfg.block);
        u.resize(k1 - k0);
        for (int k = k0; k < k1; ++k) u[k - k0] = k * kPi / width;
        model.charFunc(u, T, phi);
        for (int k = k0; k < k1 && small < cfg.tailTerms; ++k) {
            const cplx& p = phi[k - k0];
            double uk = u[k - k0];
            A.push_back((p * cplx(std::cos(uk * a), -std::sin(uk * a))).real());
            small = (std::abs(p) < cfg.tol) ? small + 1 : 0;
        }
    }
    const int N = static_cast<int>(A.size());
    gLastTerms = N;

    // 3. Put payoff coefficients per strike, then parity for calls.
    //    Put payoff in X: K (1 - e^{x + X})^+ with x = log(F/K), active for X < -x.
    for (size_t j = 0; j < K.size(); ++j) {
        const double x = std::log(F / K[j]);
        const double d = std::min(-x, b);
        double put = 0.0;
        if (d > a) {
            const double ex = std::exp(x), ed = std::exp(d), ea = std::exp(a);
            double sum = 0.0;
            for (int k = 0; k < N; ++k) {
                double w = k * kPi / width;
                double cd = std::cos(w * (d - a)), sd = std::sin(w * (d - a));
                double chi = (ed * (cd + w * sd) - ea) / (1.0 + w * w);
                double psi = (k == 0) ? (d - a) : sd / w;
                double V = psi - ex * chi;
                sum += (k == 0 ? 0.5 : 1.0) * A[k] * V;
            }
            put = D * K[j] * (2.0 / width) * sum;
        }
        put = std::max(put, 0.0);
        out[j] = isCall[j] ? put + D * (F - K[j]) : put;
        if (isCall[j]) out[j] = std::max(out[j], 0.0);
    }
    return out;
}

}  // namespace hs
