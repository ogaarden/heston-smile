#pragma once
// Affine stochastic-volatility models described by the characteristic function
// of X_T = log(F_T / F_0), where F_t is the T-forward price. X_T is a
// martingale exponent: E[e^{X_T}] = 1, so rates and dividends never enter.
//
//   Heston       dV = kappa(theta - V)dt + sigma sqrt(V) dW,  d<W,B> = rho dt
//   Bates        Heston + compound-Poisson log-normal jumps in F
//   RoughHeston  Volterra Heston with kernel (t-s)^{H-1/2}/Gamma(H+1/2)
//                (El Euch & Rosenbaum 2019). H = 1/2 recovers Heston exactly.
//   RoughHestonFV  rough Heston in forward-variance form (El Euch, Gatheral &
//                Rosenbaum 2019): V_t = xi0(t) + int K(t-s) nu sqrt(V_s) dW_s,
//                with the initial forward-variance curve xi0 taken from the
//                market (variance-swap strip). Only (nu, rho, H) shape the smile;
//                H = 1/2 gives the classical model with the *same* term structure.

#include <complex>
#include <memory>
#include <string>
#include <vector>

namespace hs {

using cplx = std::complex<double>;

enum class ModelType { Heston = 0, Bates = 1, RoughHeston = 2, RoughHestonFV = 3, RoughHestonNS = 4 };

// Piecewise-constant forward-variance curve: xi(s) = xi[j] for s in (t[j-1], t[j]],
// flat extrapolation on both sides.
struct ForwardVariance {
    std::vector<double> t, xi;
    double operator()(double s) const;
    bool empty() const { return xi.empty(); }
};

struct ParamInfo {
    std::string name;
    double lower, upper;  // box constraints used by the calibrator
};

class Model {
public:
    virtual ~Model() = default;

    // phi(u) = E[exp(i u X_T)] for every u in `u`.
    virtual void charFunc(const std::vector<double>& u, double T, std::vector<cplx>& out) const = 0;

    // Cumulants c1, c2, c4 of X_T, used for the COS truncation range
    // [c1 - L sqrt(c2 + sqrt(c4)), c1 + L sqrt(c2 + sqrt(c4))] (Fang-Oosterlee).
    // Default: polynomial fit of log(phi) at small u (see numericCumulants).
    virtual void cumulants(double T, double& c1, double& c2, double& c4) const;

    virtual ModelType type() const = 0;
    virtual std::vector<double> params() const = 0;
};

// Parameter layout (shared by the calibrator, the C API and Python):
//   Heston      : kappa, theta, sigma, rho, v0
//   Bates       : kappa, theta, sigma, rho, v0, lambda, muJ, sigmaJ
//   RoughHeston : kappa, theta, sigma, rho, v0, H
//   RoughHestonFV : nu, rho, H   (+ ForwardVariance curve)
//   RoughHestonNS : nu, rho, H, kappa, b0, b1, b2, tau -- affine Volterra form
//                   V_t = g0(t) - int K(t-s) kappa V_s ds + int K(t-s) nu sqrt(V_s) dW_s
//                   with a Nelson-Siegel input curve g0(t) = b0 + b1 e^{-t/tau} + b2 (t/tau) e^{-t/tau}.
//                   kappa = 0 makes g0 the forward-variance curve; H = 1/2 is classical
//                   Heston with a time-dependent mean level (g0' = kappa theta(t)).
const std::vector<ParamInfo>& paramInfo(ModelType type);
std::string modelName(ModelType type);

class Heston : public Model {
public:
    Heston(double kappa, double theta, double sigma, double rho, double v0);
    void charFunc(const std::vector<double>& u, double T, std::vector<cplx>& out) const override;
    // Exact closed-form c1, c2 (Le Floc'h 2020, eqs. B4-B5); c4 numerically.
    void cumulants(double T, double& c1, double& c2, double& c4) const override;
    ModelType type() const override { return ModelType::Heston; }
    std::vector<double> params() const override { return {kappa_, theta_, sigma_, rho_, v0_}; }

    // Single evaluation for complex argument (used by tests / Bates).
    cplx phi(cplx u, double T) const;

private:
    double kappa_, theta_, sigma_, rho_, v0_;
};

class Bates : public Model {
public:
    Bates(double kappa, double theta, double sigma, double rho, double v0,
          double lambda, double muJ, double sigmaJ);
    void charFunc(const std::vector<double>& u, double T, std::vector<cplx>& out) const override;
    ModelType type() const override { return ModelType::Bates; }
    std::vector<double> params() const override;

private:
    Heston heston_;
    double lambda_, muJ_, sigmaJ_;
};

class RoughHeston : public Model {
public:
    // `steps` is the number of time steps of the fractional Adams scheme.
    RoughHeston(double kappa, double theta, double sigma, double rho, double v0, double H,
                int steps = 200);
    void charFunc(const std::vector<double>& u, double T, std::vector<cplx>& out) const override;
    ModelType type() const override { return ModelType::RoughHeston; }
    std::vector<double> params() const override { return {kappa_, theta_, sigma_, rho_, v0_, H_}; }
    int steps() const { return steps_; }

private:
    double kappa_, theta_, sigma_, rho_, v0_, H_;
    int steps_;
};

class RoughHestonFV : public Model {
public:
    // kappa > 0: mean reversion; xi0 is then the input curve g0 (E[V] = g0 only for kappa = 0).
    RoughHestonFV(double nu, double rho, double H, ForwardVariance xi0, int steps = 200, double kappa = 0.0);
    void charFunc(const std::vector<double>& u, double T, std::vector<cplx>& out) const override;
    ModelType type() const override { return ModelType::RoughHestonFV; }
    std::vector<double> params() const override { return {nu_, rho_, H_}; }
    const ForwardVariance& curve() const { return xi0_; }

private:
    double nu_, rho_, H_;
    ForwardVariance xi0_;
    int steps_;
    double kappa_;
};

// Piecewise-constant discretisation of a Nelson-Siegel forward-variance curve on a
// geometric grid up to tMax (bucket averages, so total variance is exact at knots).
ForwardVariance nelsonSiegelCurve(double b0, double b1, double b2, double tau, double tMax = 3.0,
                                  int knots = 80);

// Cumulants c1, c2, c4 of X_T from the characteristic function alone:
// least-squares-free polynomial fit of log(phi(u)) at u = d, 2d, 3d.
void numericCumulants(const Model& m, double T, double& c1, double& c2, double& c4);

// Factory from a flat parameter vector in the layout above.
std::unique_ptr<Model> makeModel(ModelType type, const std::vector<double>& p, int roughSteps = 200,
                                 const ForwardVariance* xi0 = nullptr);

}  // namespace hs
