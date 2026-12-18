// Unit and validation tests. Every pricer is checked against an *independent*
// reference (published benchmark, a different numerical method, or a limiting
// case with a closed form), never against itself.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "hs/black_scholes.hpp"
#include "hs/calibration.hpp"
#include "hs/cos.hpp"
#include "hs/models.hpp"
#include "hs/monte_carlo.hpp"
#include "hs/optim.hpp"

using namespace hs;

namespace {
int gFailures = 0, gChecks = 0;

void check(bool ok, const std::string& what) {
    ++gChecks;
    if (!ok) {
        ++gFailures;
        std::printf("    FAIL: %s\n", what.c_str());
    }
}

void near(double got, double want, double tol, const std::string& what) {
    bool ok = std::abs(got - want) <= tol;
    char buf[512];
    std::snprintf(buf, sizeof buf, "%s: got %.10g, want %.10g (tol %.1e)", what.c_str(), got, want, tol);
    check(ok, buf);
}

struct Test {
    const char* name;
    std::function<void()> fn;
};

// Independent Heston reference: Gil-Pelaez inversion with the complex-argument CF.
double hestonGilPelaez(const Heston& h, double F, double K, double T) {
    const cplx i(0.0, 1.0);
    const double k = std::log(K / F);
    double P1 = 0.0, P2 = 0.0;
    const double du = 0.002, umax = 400.0;
    for (double u = du / 2; u < umax; u += du) {  // midpoint rule, integrand smooth at 0
        cplx e = std::exp(-i * u * k);
        P1 += (e * h.phi(cplx(u, -1.0), T) / (i * u)).real();
        P2 += (e * h.phi(cplx(u, 0.0), T) / (i * u)).real();
    }
    P1 = 0.5 + P1 * du / 3.14159265358979323846;
    P2 = 0.5 + P2 * du / 3.14159265358979323846;
    return F * P1 - K * P2;  // D = 1
}

// Merton (1976) series: jump-diffusion with constant diffusion variance.
double mertonCall(double F, double K, double T, double sigma, double lambda, double muJ, double sigJ) {
    const double m = std::exp(muJ + 0.5 * sigJ * sigJ) - 1.0;
    double price = 0.0, w = std::exp(-lambda * T);
    for (int n = 0; n < 80; ++n) {
        if (n > 0) w *= lambda * T / n;
        double sn = std::sqrt(sigma * sigma + n * sigJ * sigJ / T);
        double Fn = F * std::exp(n * (muJ + 0.5 * sigJ * sigJ) - lambda * m * T);
        price += w * blackPrice(Fn, K, T, 1.0, sn, true);
    }
    return price;
}

std::vector<Quote> syntheticSurface(const Model& m, const std::vector<double>& Ts,
                                    const std::vector<double>& moneyness) {
    std::vector<Quote> q;
    const double F0 = 100.0;
    for (double T : Ts) {
        double F = F0 * std::exp(0.02 * T), D = std::exp(-0.04 * T);
        std::vector<double> K;
        std::vector<char> c;
        for (double x : moneyness) {  // x in standard deviations at a 20% vol
            double Kx = F * std::exp(x * 0.2 * std::sqrt(T));
            K.push_back(Kx);
            c.push_back(Kx >= F);
        }
        auto p = cosPrices(m, T, F, D, K, c);
        for (size_t j = 0; j < K.size(); ++j) {
            if (p[j] < 1e-3) continue;  // below a realistic tick: not quoted
            double iv = impliedVol(p[j], F, K[j], T, D, c[j]);
            q.push_back({T, K[j], F, D, c[j] != 0, p[j], iv, 1.0 / moneyness.size()});
        }
    }
    return q;
}

}  // namespace

int main() {
    std::vector<Test> tests = {
        {"Black-76 implied vol round trip (calls/puts, deep OTM, short/long T)", [] {
             double worst = 0.0;
             for (double T : {0.005, 0.25, 2.0, 10.0})
                 for (double sig : {0.03, 0.2, 0.8, 2.0})
                     for (double x : {-3.0, -1.0, -0.2, 0.0, 0.2, 1.0, 3.0}) {
                         double K = 100.0 * std::exp(x * sig * std::sqrt(T));
                         for (bool call : {true, false}) {
                             double p = blackPrice(100.0, K, T, 0.97, sig, call);
                             if (p < 1e-12) continue;
                             double iv = impliedVol(p, 100.0, K, T, 0.97, call);
                             worst = std::max(worst, std::abs(iv - sig) / sig);
                         }
                     }
             near(worst, 0.0, 1e-7, "worst relative IV error");
             check(std::isnan(impliedVol(0.5, 100, 90, 1, 1, true)), "price below intrinsic -> NaN");
         }},
        {"Heston COS vs Fang-Oosterlee (2008) benchmark", [] {
             Heston h(1.5768, 0.0398, 0.5751, -0.5711, 0.0175);
             auto p = cosPrices(h, 1.0, 100.0, 1.0, {100.0}, {1});
             near(p[0], 5.785155450, 1e-6, "ATM call, T=1");
         }},
        {"Heston COS vs Gil-Pelaez quadrature (incl. Feller-violating, long T)", [] {
             struct Case { double k, th, s, r, v; };
             for (Case c : {Case{1.5768, 0.0398, 0.5751, -0.5711, 0.0175}, Case{0.5, 0.06, 0.8, -0.9, 0.04},
                            Case{3.0, 0.09, 1.5, -0.6, 0.12}}) {
                 Heston h(c.k, c.th, c.s, c.r, c.v);
                 for (double T : {0.1, 1.0, 3.0}) {
                     std::vector<double> K = {60, 90, 100, 110, 150};
                     auto p = cosPrices(h, T, 100.0, 1.0, K, std::vector<char>(K.size(), 1));
                     for (size_t j = 0; j < K.size(); ++j)
                         near(p[j], hestonGilPelaez(h, 100.0, K[j], T), 2e-5,
                              "T=" + std::to_string(T) + " K=" + std::to_string(K[j]));
                 }
             }
         }},
        {"Numerical cumulants vs exact (40-digit autodiff values)", [] {
             Heston h(1.5768, 0.0398, 0.5751, -0.5711, 0.0175);
             double c1, c2, c4;
             numericCumulants(h, 1.0, c1, c2, c4);
             near(c1, -0.0142898930, 1e-4, "c1");
             near(c2, 0.0315711520, 0.03156 * 2e-3, "c2");
             near(c4, 0.0074867822, 0.0075 * 0.05, "c4");
         }},
        {"Heston closed-form cumulants (Le Floc'h 2020) vs exact; Fang-Oosterlee c2 is wrong", [] {
             Heston h(1.5768, 0.0398, 0.5751, -0.5711, 0.0175);
             double c1, c2, c4;
             h.cumulants(1.0, c1, c2, c4);
             near(c1, -0.01428989301607526, 1e-15, "c1");
             near(c2, 0.03157115201282292, 1e-15, "c2 (Le Floc'h)");
             // Fang & Oosterlee (2008), Table 11, as published (MPRA 9319): documented as wrong.
             const double k = 1.5768, th = 0.0398, s = 0.5751, r = -0.5711, v = 0.0175, T = 1.0;
             const double e1 = std::exp(-k * T), e2 = std::exp(-2 * k * T);
             double fo = (s * T * k * e1 * (v - th) * (8 * k * r - 4 * s) + k * r * s * (1 - e1) * (16 * th - 8 * v) +
                          2 * th * k * T * (-4 * k * r * s + s * s + 4 * k * k) +
                          s * s * ((th - 2 * v) * e2 + th * (6 * e1 - 7) + 2 * v) + 8 * k * k * (v - th) * (1 - e1)) /
                         (8 * k * k * k);
             check(std::abs(fo / 0.03157115201282292 - 1.0) > 0.02, "Fang-Oosterlee c2 off by > 2%");
         }},
        {"Bates vs Merton series (vol-of-vol -> 0)", [] {
             Bates b(1.0, 0.04, 1e-4, 0.0, 0.04, 0.6, -0.12, 0.15);
             for (double T : {0.1, 1.0}) {
                 for (double K : {70.0, 90.0, 100.0, 115.0}) {
                     auto p = cosPrices(b, T, 100.0, 1.0, {K}, {1});
                     near(p[0], mertonCall(100.0, K, T, 0.2, 0.6, -0.12, 0.15), 1e-5,
                          "T=" + std::to_string(T) + " K=" + std::to_string(K));
                 }
             }
         }},
        {"Rough Heston with H = 1/2 reproduces Heston", [] {
             Heston h(1.2, 0.05, 0.7, -0.75, 0.03);
             RoughHeston r(1.2, 0.05, 0.7, -0.75, 0.03, 0.5, 800);
             std::vector<double> u = {0.5, 2.0, 7.0, 20.0};
             std::vector<cplx> ph, pr;
             h.charFunc(u, 1.0, ph);
             r.charFunc(u, 1.0, pr);
             for (size_t k = 0; k < u.size(); ++k) near(std::abs(pr[k] - ph[k]), 0.0, 2e-5, "CF u=" + std::to_string(u[k]));
             std::vector<double> K = {70, 90, 100, 110, 130};
             std::vector<char> c(K.size(), 1);
             auto a = cosPrices(h, 1.0, 100, 1, K, c), b = cosPrices(r, 1.0, 100, 1, K, c);
             for (size_t j = 0; j < K.size(); ++j) near(b[j], a[j], 1e-4, "price K=" + std::to_string(K[j]));
         }},
        {"Rough Heston fractional Adams scheme converges (H = 0.1)", [] {
             std::vector<double> K = {80, 95, 100, 105, 115};
             std::vector<char> c = {0, 0, 1, 1, 1};
             for (double T : {0.05, 1.0}) {
                 RoughHeston coarse(1.0, 0.05, 0.6, -0.7, 0.04, 0.1, 200), fine(1.0, 0.05, 0.6, -0.7, 0.04, 0.1, 800);
                 auto a = cosPrices(coarse, T, 100, 1, K, c), b = cosPrices(fine, T, 100, 1, K, c);
                 for (size_t j = 0; j < K.size(); ++j)
                     near(impliedVol(a[j], 100, K[j], T, 1, c[j]), impliedVol(b[j], 100, K[j], T, 1, c[j]), 5e-4,
                          "IV n=200 vs n=800, T=" + std::to_string(T) + " K=" + std::to_string(K[j]));
             }
         }},
        {"Rough Heston Fourier vs Monte Carlo (hybrid scheme)", [] {
             std::vector<double> p = {1.0, 0.04, 0.5, -0.7, 0.04, 0.3};
             const double T = 0.5;
             std::vector<double> K = {85, 95, 100, 105, 115};
             std::vector<char> c = {0, 0, 1, 1, 1};
             RoughHeston r(p[0], p[1], p[2], p[3], p[4], p[5], 400);
             auto f = cosPrices(r, T, 100, 1, K, c);
             auto mc = mcRoughHeston(p, T, 100, 1, K, c, 200, 200000, 11);
             for (size_t j = 0; j < K.size(); ++j)
                 near(mc.price[j], f[j], 4.0 * mc.stdErr[j] + 0.01, "K=" + std::to_string(K[j]));
         }},
        {"Forward-variance rough Heston: H = 1/2, flat xi0 = Heston with kappa -> 0", [] {
             ForwardVariance flat{{1.0}, {0.04}};
             RoughHestonFV fv(0.6, -0.7, 0.5, flat, 800);
             Heston h(1e-9, 0.04, 0.6, -0.7, 0.04);
             std::vector<double> K = {80, 95, 100, 105, 120};
             std::vector<char> c = {0, 0, 1, 1, 1};
             auto a = cosPrices(fv, 1.0, 100, 1, K, c), b = cosPrices(h, 1.0, 100, 1, K, c);
             for (size_t j = 0; j < K.size(); ++j) near(a[j], b[j], 1e-4, "K=" + std::to_string(K[j]));
         }},
        {"Forward-variance rough Heston: Fourier vs Monte Carlo, term structure", [] {
             // Euler-type schemes with positive-part truncation are biased upwards when
             // V often hits 0 (large nu, small H); the bias vanishes as nSteps grows
             // (see analysis/validation.py). Test in a regime where it is below MC noise.
             ForwardVariance xi{{0.1, 0.3, 1.0}, {0.02, 0.03, 0.05}};  // upward-sloping curve
             std::vector<double> p = {0.15, -0.7, 0.25};
             RoughHestonFV fv(p[0], p[1], p[2], xi, 400);
             for (double T : {0.08, 0.6}) {
                 std::vector<double> K = {90, 97, 100, 103, 110};
                 std::vector<char> c = {0, 0, 1, 1, 1};
                 auto f = cosPrices(fv, T, 100, 1, K, c);
                 auto mc = mcRoughHeston(p, T, 100, 1, K, c, 300, 100000, 5, &xi);
                 for (size_t j = 0; j < K.size(); ++j)
                     near(mc.price[j], f[j], 4.0 * mc.stdErr[j] + 0.01,
                          "T=" + std::to_string(T) + " K=" + std::to_string(K[j]));
             }
             // ATM total variance must match int_0^T xi0 to first order (vol-of-vol small).
             RoughHestonFV quiet(0.01, 0.0, 0.2, xi, 400);
             auto atm = cosPrices(quiet, 0.6, 100, 1, {100.0}, {1});
             double iv = impliedVol(atm[0], 100, 100, 0.6, 1, true);
             double w = 0.1 * 0.02 + 0.2 * 0.03 + 0.3 * 0.05;
             near(iv * iv * 0.6, w, 2e-5, "ATM total variance = int xi0");
         }},
        {"Affine Volterra form with kappa: H = 1/2, g0 = v0 + kappa theta t reproduces Heston", [] {
             const double k = 1.5, th = 0.05, nu = 0.6, rho = -0.7, v0 = 0.03, T = 1.0;
             ForwardVariance g0;  // fine piecewise-constant version of the linear input curve
             for (int j = 1; j <= 2000; ++j) {
                 double t = T * j / 2000.0;
                 g0.t.push_back(t);
                 g0.xi.push_back(v0 + k * th * (t - 0.5 * T / 2000.0));
             }
             RoughHestonFV fv(nu, rho, 0.5, g0, 800, k);
             Heston h(k, th, nu, rho, v0);
             std::vector<double> K = {75, 90, 100, 110, 130};
             std::vector<char> c = {0, 0, 1, 1, 1};
             auto a = cosPrices(fv, T, 100, 1, K, c), b = cosPrices(h, T, 100, 1, K, c);
             for (size_t j = 0; j < K.size(); ++j) near(a[j], b[j], 2e-3, "K=" + std::to_string(K[j]));
         }},
        {"Nelson-Siegel forward-variance curve preserves total variance", [] {
             const double b0 = 0.04, b1 = -0.015, b2 = 0.02, tau = 0.4;
             auto c = nelsonSiegelCurve(b0, b1, b2, tau);
             double w = 0.0, prev = 0.0;
             for (size_t j = 0; j < c.t.size(); ++j) {
                 w += c.xi[j] * (c.t[j] - prev);
                 prev = c.t[j];
                 double x = c.t[j] / tau, e = std::exp(-x);
                 double exact = b0 * c.t[j] + b1 * tau * (1 - e) + b2 * tau * (1 - e * (1 + x));
                 if (j % 20 == 0) near(w, exact, 1e-12, "W(t=" + std::to_string(c.t[j]) + ")");
             }
         }},
        {"Levenberg-Marquardt solves Rosenbrock", [] {
             ResidualFn f = [](const std::vector<double>& x, std::vector<double>& r) {
                 r = {10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]};
             };
             auto res = levenbergMarquardt(f, {-1.2, 1.0});
             near(res.x[0], 1.0, 1e-6, "x");
             near(res.x[1], 1.0, 1e-6, "y");
         }},
        {"Calibration round trip: Heston", [] {
             Heston truth(2.0, 0.05, 0.7, -0.7, 0.03);
             auto q = syntheticSurface(truth, {0.05, 0.25, 0.5, 1.0, 2.0}, {-3.0, -2.0, -1.2, -0.6, -0.2, 0.0, 0.3, 0.8, 1.4, 2.0});
             auto r = calibrate(ModelType::Heston, q);
             near(r.rmseIv, 0.0, 1e-5, "IV RMSE");
             std::vector<double> want = truth.params();
             for (size_t k = 0; k < want.size(); ++k) near(r.params[k], want[k], 1e-3 * std::max(1.0, std::abs(want[k])), paramInfo(ModelType::Heston)[k].name);
         }},
        {"Calibration round trip: rough Heston recovers H", [] {
             RoughHeston truth(0.3, 0.06, 0.4, -0.65, 0.025, 0.12, 120);
             auto q = syntheticSurface(truth, {0.02, 0.08, 0.25, 0.5, 1.0}, {-3.0, -2.0, -1.0, -0.4, 0.0, 0.4, 1.0, 2.0});
             CalibOptions opt;
             opt.roughSteps = 120;
             opt.nStarts = 3;
             auto r = calibrate(ModelType::RoughHeston, q, opt);
             near(r.rmseIv, 0.0, 2e-5, "IV RMSE");
             near(r.params[5], 0.12, 0.005, "H");
             near(r.params[3], -0.65, 0.01, "rho");
         }},
    };

    auto t0 = std::chrono::steady_clock::now();
    int failedTests = 0;
    for (auto& t : tests) {
        int before = gFailures;
        auto s = std::chrono::steady_clock::now();
        t.fn();
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - s).count();
        bool ok = gFailures == before;
        if (!ok) ++failedTests;
        std::printf("[%s] %-72s %6.2fs\n", ok ? " OK " : "FAIL", t.name, sec);
    }
    double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\n%zu tests, %d checks, %d failed checks, %.1fs\n", tests.size(), gChecks, gFailures, total);
    return failedTests ? 1 : 0;
}
