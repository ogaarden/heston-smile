#include "hs/models.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hs {

// ---------------------------------------------------------------------------
// Parameter metadata
// ---------------------------------------------------------------------------
const std::vector<ParamInfo>& paramInfo(ModelType type) {
    static const std::vector<ParamInfo> heston = {
        {"kappa", 1e-3, 20.0}, {"theta", 1e-4, 1.0}, {"sigma", 1e-2, 5.0},
        {"rho", -0.999, 0.999}, {"v0", 1e-4, 1.0}};
    static const std::vector<ParamInfo> bates = {
        {"kappa", 1e-3, 20.0}, {"theta", 1e-4, 1.0}, {"sigma", 1e-2, 5.0},
        {"rho", -0.999, 0.999}, {"v0", 1e-4, 1.0},
        {"lambda", 1e-4, 5.0}, {"muJ", -0.6, 0.3}, {"sigmaJ", 1e-3, 0.6}};
    static const std::vector<ParamInfo> rough = {
        {"kappa", 1e-3, 20.0}, {"theta", 1e-4, 1.0}, {"sigma", 1e-2, 5.0},
        {"rho", -0.999, 0.999}, {"v0", 1e-4, 1.0}, {"H", 0.01, 0.5}};
    static const std::vector<ParamInfo> roughFV = {
        {"nu", 1e-2, 5.0}, {"rho", -0.999, 0.999}, {"H", 0.01, 0.5}};
    static const std::vector<ParamInfo> roughNS = {
        {"nu", 1e-2, 5.0}, {"rho", -0.999, 0.999}, {"H", 0.01, 0.5}, {"kappa", 0.0, 20.0},
        {"b0", 1e-4, 1.0}, {"b1", -1.0, 1.0}, {"b2", -1.0, 1.0}, {"tau", 5e-3, 10.0}};
    switch (type) {
        case ModelType::Heston: return heston;
        case ModelType::Bates: return bates;
        case ModelType::RoughHeston: return rough;
        case ModelType::RoughHestonFV: return roughFV;
        case ModelType::RoughHestonNS: return roughNS;
    }
    throw std::invalid_argument("unknown model type");
}

ForwardVariance nelsonSiegelCurve(double b0, double b1, double b2, double tau, double tMax, int knots) {
    auto W = [&](double T) {  // int_0^T xi
        double x = T / tau, e = std::exp(-x);
        return b0 * T + b1 * tau * (1.0 - e) + b2 * tau * (1.0 - e * (1.0 + x));
    };
    ForwardVariance c;
    c.t.resize(knots);
    c.xi.resize(knots);
    const double t0 = 1e-3;
    double prevT = 0.0, prevW = 0.0;
    for (int j = 0; j < knots; ++j) {
        double T = t0 * std::pow(tMax / t0, double(j) / (knots - 1));
        double w = W(T);
        c.t[j] = T;
        c.xi[j] = std::max((w - prevW) / (T - prevT), 1e-6);
        prevT = T;
        prevW = w;
    }
    return c;
}

double ForwardVariance::operator()(double s) const {
    if (xi.empty()) throw std::runtime_error("ForwardVariance: empty curve");
    auto it = std::lower_bound(t.begin(), t.end(), s);
    size_t j = static_cast<size_t>(it - t.begin());
    return xi[std::min(j, xi.size() - 1)];
}

std::string modelName(ModelType type) {
    switch (type) {
        case ModelType::Heston: return "Heston";
        case ModelType::Bates: return "Bates";
        case ModelType::RoughHeston: return "RoughHeston";
        case ModelType::RoughHestonFV: return "RoughHestonFV";
        case ModelType::RoughHestonNS: return "RoughHestonNS";
    }
    return "?";
}

// ---------------------------------------------------------------------------
// Generic numerical cumulants.
//   Re log phi(u) = -c2 u^2/2 + c4 u^4/24 - c6 u^6/720 + ...
//   Im log phi(u) =  c1 u     - c3 u^3/6  + c5 u^5/120 - ...
// Evaluating at u = d, 2d, 3d gives two 3x3 linear systems; eliminating the
// sixth/fifth-order terms keeps the fit accurate for strongly skewed models.
// ---------------------------------------------------------------------------
namespace {
void solve3(double A[3][3], double rhs[3], double x[3]) {
    // Gaussian elimination with partial pivoting (3x3, well conditioned here).
    int idx[3] = {0, 1, 2};
    for (int c = 0; c < 3; ++c) {
        int p = c;
        for (int r = c + 1; r < 3; ++r)
            if (std::abs(A[idx[r]][c]) > std::abs(A[idx[p]][c])) p = r;
        std::swap(idx[c], idx[p]);
        for (int r = c + 1; r < 3; ++r) {
            double f = A[idx[r]][c] / A[idx[c]][c];
            for (int k = c; k < 3; ++k) A[idx[r]][k] -= f * A[idx[c]][k];
            rhs[idx[r]] -= f * rhs[idx[c]];
        }
    }
    for (int c = 2; c >= 0; --c) {
        double v = rhs[idx[c]];
        for (int k = c + 1; k < 3; ++k) v -= A[idx[c]][k] * x[k];
        x[c] = v / A[idx[c]][c];
    }
}
}  // namespace

void numericCumulants(const Model& m, double T, double& c1, double& c2, double& c4) {
    auto fit = [&](double d) {
        std::vector<double> u = {d, 2.0 * d, 3.0 * d};
        std::vector<cplx> phi;
        m.charFunc(u, T, phi);
        double Ar[3][3], Ai[3][3], br[3], bi[3], xr[3], xi[3];
        for (int j = 0; j < 3; ++j) {
            double x = u[j], x2 = x * x;
            cplx l = std::log(phi[j]);
            Ar[j][0] = -x2 / 2.0; Ar[j][1] = x2 * x2 / 24.0; Ar[j][2] = -x2 * x2 * x2 / 720.0;
            Ai[j][0] = x; Ai[j][1] = -x2 * x / 6.0; Ai[j][2] = x2 * x2 * x / 120.0;
            br[j] = l.real(); bi[j] = l.imag();
        }
        solve3(Ar, br, xr);
        solve3(Ai, bi, xi);
        c1 = xi[0]; c2 = xr[0]; c4 = xr[1];
    };
    fit(1e-2);
    if (c2 > 0.0 && std::isfinite(c2)) fit(0.15 / std::sqrt(c2));
    if (!(c4 > 0.0) || !std::isfinite(c4)) c4 = 0.0;
}

void Model::cumulants(double T, double& c1, double& c2, double& c4) const {
    numericCumulants(*this, T, c1, c2, c4);
}

// ---------------------------------------------------------------------------
// Heston
// ---------------------------------------------------------------------------
Heston::Heston(double kappa, double theta, double sigma, double rho, double v0)
    : kappa_(kappa), theta_(theta), sigma_(sigma), rho_(rho), v0_(v0) {}

cplx Heston::phi(cplx u, double T) const {
    // "Little Heston trap" formulation (Albrecher et al. 2007): continuous in u.
    const cplx i(0.0, 1.0);
    const double s2 = sigma_ * sigma_;
    cplx beta = kappa_ - i * rho_ * sigma_ * u;
    cplx d = std::sqrt(beta * beta + s2 * (i * u + u * u));
    cplx g = (beta - d) / (beta + d);
    cplx e = std::exp(-d * T);
    cplx C = (kappa_ * theta_ / s2) * ((beta - d) * T - 2.0 * std::log((1.0 - g * e) / (1.0 - g)));
    cplx D = ((beta - d) / s2) * ((1.0 - e) / (1.0 - g * e));
    return std::exp(C + D * v0_);
}

void Heston::charFunc(const std::vector<double>& u, double T, std::vector<cplx>& out) const {
    out.resize(u.size());
    for (size_t k = 0; k < u.size(); ++k) out[k] = (u[k] == 0.0) ? cplx(1.0, 0.0) : phi(u[k], T);
}

// Cumulants. The closed-form c2 of Fang & Oosterlee (2008, Table 11) is wrong
// (as noted by Le Floc'h 2020; e.g. 0.030905 instead of 0.031571 for the paper's
// own test case, and off by up to a factor 4 elsewhere). We use Le Floc'h's
// corrected formula, verified against 40-digit differentiation of the CF.
void Heston::cumulants(double T, double& c1, double& c2, double& c4) const {
    double n1, n2;
    numericCumulants(*this, T, n1, n2, c4);
    const double k = kappa_, th = theta_, s = sigma_, r = rho_, v = v0_, t = T;
    const double e = std::exp(-k * t), e2 = std::exp(-2.0 * k * t), s2 = s * s;
    c1 = (1.0 - e) * (th - v) / (2.0 * k) - 0.5 * th * t;
    c2 = v / (4.0 * k * k * k) *
             (4.0 * k * k * (1.0 + (r * s * t - 1.0) * e) + k * (4.0 * r * s * (e - 1.0) - 2.0 * s2 * t * e) +
              s2 * (1.0 - e2)) +
         th / (8.0 * k * k * k) *
             (8.0 * k * k * k * t - 8.0 * k * k * (1.0 + r * s * t + (r * s * t - 1.0) * e) +
              2.0 * k * ((1.0 + 2.0 * e) * s2 * t + 8.0 * (1.0 - e) * r * s) + s2 * (e2 + 4.0 * e - 5.0));
    // The closed form divides by kappa^3: catastrophic cancellation for small kappa*T
    // (the result can stay positive and finite while being meaningless). Fall back
    // to the numerical values there, or if the two disagree grossly.
    if (k * t < 1e-3 || !(c2 > 0.0) || !std::isfinite(c2) || !std::isfinite(c1) ||
        std::abs(c2 / n2 - 1.0) > 0.1) {
        c1 = n1;
        c2 = n2;
    }
}

// ---------------------------------------------------------------------------
// Bates = Heston x Merton jumps (compensated so that E[e^X] = 1)
// ---------------------------------------------------------------------------
Bates::Bates(double kappa, double theta, double sigma, double rho, double v0,
             double lambda, double muJ, double sigmaJ)
    : heston_(kappa, theta, sigma, rho, v0), lambda_(lambda), muJ_(muJ), sigmaJ_(sigmaJ) {}

std::vector<double> Bates::params() const {
    auto p = heston_.params();
    p.insert(p.end(), {lambda_, muJ_, sigmaJ_});
    return p;
}

void Bates::charFunc(const std::vector<double>& u, double T, std::vector<cplx>& out) const {
    heston_.charFunc(u, T, out);
    const cplx i(0.0, 1.0);
    const double comp = std::exp(muJ_ + 0.5 * sigmaJ_ * sigmaJ_) - 1.0;
    for (size_t k = 0; k < u.size(); ++k) {
        double x = u[k];
        cplx jump = std::exp(i * x * muJ_ - 0.5 * sigmaJ_ * sigmaJ_ * x * x) - 1.0 - i * x * comp;
        out[k] *= std::exp(lambda_ * T * jump);
    }
}

// ---------------------------------------------------------------------------
// Rough Heston
//
// phi(u) = exp( kappa theta I^1 h(T) + v0 I^{1-alpha} h(T) ),  alpha = H + 1/2,
// where h solves the fractional Riccati equation
//     D^alpha h = F(u, h) = -(u^2 + i u)/2 + (i rho sigma u - kappa) h + sigma^2 h^2 / 2,
//     h(0) = 0.
// Because I^alpha D^alpha h = h, we have I^{1-alpha} h = I^1 F(u, h), so both
// terms are ordinary integrals of quantities already computed on the grid.
// h is integrated with the fractional Adams predictor-corrector scheme of
// Diethelm, Ford & Freed (2002).
// ---------------------------------------------------------------------------
RoughHeston::RoughHeston(double kappa, double theta, double sigma, double rho, double v0,
                         double H, int steps)
    : kappa_(kappa), theta_(theta), sigma_(sigma), rho_(rho), v0_(v0), H_(H), steps_(steps) {
    if (steps_ < 4) throw std::invalid_argument("RoughHeston: steps must be >= 4");
}

namespace {
struct AdamsWeights {
    int n;
    double cPred, cCorr;
    std::vector<double> b;   // predictor weights b[m] = (m+1)^a - m^a
    std::vector<double> a;   // corrector weights a[m] = (m+2)^{a+1} + m^{a+1} - 2 (m+1)^{a+1}
    std::vector<double> a0;  // corrector weight of j = 0 at step k+1
};

AdamsWeights adamsWeights(double alpha, int n, double dt) {
    AdamsWeights w;
    w.n = n;
    w.cPred = std::pow(dt, alpha) / std::tgamma(alpha + 1.0);
    w.cCorr = std::pow(dt, alpha) / std::tgamma(alpha + 2.0);
    w.b.resize(n + 1);
    w.a.resize(n + 1);
    w.a0.resize(n + 1);
    for (int m = 0; m <= n; ++m) {
        double md = m;
        w.b[m] = std::pow(md + 1.0, alpha) - std::pow(md, alpha);
        w.a[m] = std::pow(md + 2.0, alpha + 1.0) + std::pow(md, alpha + 1.0) -
                 2.0 * std::pow(md + 1.0, alpha + 1.0);
        w.a0[m] = std::pow(md, alpha + 1.0) - (md - alpha) * std::pow(md + 1.0, alpha);
    }
    return w;
}
}  // namespace

namespace {
// Fractional Adams predictor-corrector for D^alpha h = F(h), h(0) = 0, with
// F(h) = c0 + c1 h + s2h h^2. Fills Fh[k] = F(h(k dt)), k = 0..n, and the
// trapezoidal integral of h.
void solveFractionalRiccati(cplx c0, cplx c1, double s2h, const AdamsWeights& w,
                            std::vector<cplx>& Fh, cplx& intH, double dt) {
    const int n = w.n;
    auto F = [&](cplx h) { return c0 + h * (c1 + s2h * h); };
    Fh.resize(n + 1);
    Fh[0] = F(0.0);
    cplx h = 0.0;
    intH = 0.0;
    for (int k = 0; k < n; ++k) {
        cplx pred = 0.0, corr = w.a0[k] * Fh[0];
        for (int j = 0; j <= k; ++j) pred += w.b[k - j] * Fh[j];
        for (int j = 1; j <= k; ++j) corr += w.a[k - j] * Fh[j];
        pred *= w.cPred;
        cplx hNew = w.cCorr * (corr + F(pred));
        Fh[k + 1] = F(hNew);
        intH += 0.5 * (h + hNew);
        h = hNew;
    }
    intH *= dt;
}

cplx safeExp(cplx e) {
    return std::isfinite(e.real()) && std::isfinite(e.imag()) ? std::exp(e) : cplx(0.0, 0.0);
}
}  // namespace

void RoughHeston::charFunc(const std::vector<double>& u, double T, std::vector<cplx>& out) const {
    out.assign(u.size(), cplx(1.0, 0.0));
    if (T <= 0.0) return;
    const int n = steps_;
    const double alpha = H_ + 0.5, dt = T / n;
    const AdamsWeights w = adamsWeights(alpha, n, dt);
    const double s2h = 0.5 * sigma_ * sigma_;

#pragma omp parallel for schedule(dynamic, 4)
    for (long idx = 0; idx < static_cast<long>(u.size()); ++idx) {
        const double x = u[idx];
        if (x == 0.0) { out[idx] = 1.0; continue; }
        const cplx i(0.0, 1.0);
        std::vector<cplx> Fh;
        cplx intH;
        solveFractionalRiccati(-0.5 * (x * x + i * x), i * rho_ * sigma_ * x - kappa_, s2h, w, Fh, intH, dt);
        cplx intF = 0.5 * (Fh[0] + Fh[n]);
        for (int k = 1; k < n; ++k) intF += Fh[k];
        intF *= dt;
        out[idx] = safeExp(kappa_ * theta_ * intH + v0_ * intF);
    }
}

// ---------------------------------------------------------------------------
// Rough Heston, forward-variance form:  log phi(u) = int_0^T F(h(T-s)) xi0(s) ds
// (affine Volterra representation of Abi Jaber, Larsson & Pulido 2019 with
// kappa = 0, for which g0 = E[V] = xi0).
// ---------------------------------------------------------------------------
RoughHestonFV::RoughHestonFV(double nu, double rho, double H, ForwardVariance xi0, int steps, double kappa)
    : nu_(nu), rho_(rho), H_(H), xi0_(std::move(xi0)), steps_(steps), kappa_(kappa) {
    if (xi0_.empty()) throw std::invalid_argument("RoughHestonFV: empty forward-variance curve");
    if (steps_ < 4) throw std::invalid_argument("RoughHestonFV: steps must be >= 4");
}

void RoughHestonFV::charFunc(const std::vector<double>& u, double T, std::vector<cplx>& out) const {
    out.assign(u.size(), cplx(1.0, 0.0));
    if (T <= 0.0) return;
    const int n = steps_;
    const double alpha = H_ + 0.5, dt = T / n;
    const AdamsWeights w = adamsWeights(alpha, n, dt);
    const double s2h = 0.5 * nu_ * nu_;
    // xi0(T - tau_k) on the grid; clamping into the interior avoids sampling exactly at a jump.
    std::vector<double> xik(n + 1);
    for (int k = 0; k <= n; ++k) xik[k] = xi0_(std::clamp(T - k * dt, 0.5 * dt, T - 0.5 * dt));

#pragma omp parallel for schedule(dynamic, 4)
    for (long idx = 0; idx < static_cast<long>(u.size()); ++idx) {
        const double x = u[idx];
        if (x == 0.0) { out[idx] = 1.0; continue; }
        const cplx i(0.0, 1.0);
        std::vector<cplx> Fh;
        cplx intH;
        solveFractionalRiccati(-0.5 * (x * x + i * x), i * rho_ * nu_ * x - kappa_, s2h, w, Fh, intH, dt);
        cplx acc = 0.5 * (Fh[0] * xik[0] + Fh[n] * xik[n]);
        for (int k = 1; k < n; ++k) acc += Fh[k] * xik[k];
        out[idx] = safeExp(acc * dt);
    }
}

// ---------------------------------------------------------------------------
std::unique_ptr<Model> makeModel(ModelType type, const std::vector<double>& p, int roughSteps,
                                 const ForwardVariance* xi0) {
    switch (type) {
        case ModelType::Heston:
            if (p.size() != 5) throw std::invalid_argument("Heston needs 5 parameters");
            return std::make_unique<Heston>(p[0], p[1], p[2], p[3], p[4]);
        case ModelType::Bates:
            if (p.size() != 8) throw std::invalid_argument("Bates needs 8 parameters");
            return std::make_unique<Bates>(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
        case ModelType::RoughHeston:
            if (p.size() != 6) throw std::invalid_argument("RoughHeston needs 6 parameters");
            return std::make_unique<RoughHeston>(p[0], p[1], p[2], p[3], p[4], p[5], roughSteps);
        case ModelType::RoughHestonFV:
            if (p.size() != 3) throw std::invalid_argument("RoughHestonFV needs 3 parameters");
            if (!xi0 || xi0->empty()) throw std::invalid_argument("RoughHestonFV needs a forward-variance curve");
            return std::make_unique<RoughHestonFV>(p[0], p[1], p[2], *xi0, roughSteps);
        case ModelType::RoughHestonNS:
            if (p.size() != 8) throw std::invalid_argument("RoughHestonNS needs 8 parameters");
            return std::make_unique<RoughHestonFV>(p[0], p[1], p[2],
                                                   nelsonSiegelCurve(p[4], p[5], p[6], p[7]), roughSteps, p[3]);
    }
    throw std::invalid_argument("unknown model type");
}

}  // namespace hs
