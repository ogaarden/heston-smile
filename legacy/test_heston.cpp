// Referansetester for hestonCOS.
// Kompiler: g++ -std=c++17 -Iinclude tests/test_heston.cpp src/*.cpp -o test_heston.exe
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <vector>
#include "models.hpp"
#include "params.hpp"

static int failures = 0;

static void check(const char* name, double got, double expected, double tol) {
    bool ok = std::abs(got - expected) <= tol;
    std::printf("[%s] %-40s got=%.9f expected=%.9f\n", ok ? "OK  " : "FAIL", name, got, expected);
    if (!ok) ++failures;
}

int main() {
    // Fang & Oosterlee (2008), tabell 4: S=100, K=100, T=1, r=q=0
    // kappa=1.5768, theta=0.0398, sigma_v=0.5751, rho=-0.5711, v0=0.0175
    check("Fang-Oosterlee benchmark ATM T=1",
          hestonCOS(100, 100, 1.0, 0.0, 0.0, 0.0175, 1.5768, 0.0398, 0.5751, -0.5711),
          5.785155450, 1e-5);

    // Lang løpetid, Feller brutt, sterk skew (referanse fra Gil-Pelaez-integrasjon)
    check("T=2.5 K=60 (ITM)",
          hestonCOS(100, 60, 2.5, 0.04, 0.0, 0.04, 0.5, 0.06, 0.8, -0.9), 47.27673, 0.05);
    check("T=2.5 K=100 (ATM)",
          hestonCOS(100, 100, 2.5, 0.04, 0.0, 0.04, 0.5, 0.06, 0.8, -0.9), 15.45351, 0.05);

    // Grensetilfelle: liten vol-of-vol -> nær Black-Scholes med sigma = sqrt(v0)
    double bs = blackScholesCall(100, 110, 1.0, 0.03, 0.01, 0.2);
    check("sigma_v -> 0 gir Black-Scholes",
          hestonCOS(100, 110, 1.0, 0.03, 0.01, 0.04, 2.0, 0.04, 1e-3, 0.0), bs, 1e-3);

    // Rundtur: syntetiske priser fra kjente parametre -> kalibrer -> repris slik
    // volatility_smile.cpp gjør. Fanger opp ulik diskontering i kalibrering og output.
    {
        double T = 2.0, r = 0.05, q = 0.02;
        double kappa = 2.0, theta = 0.04, sigma_v = 0.3, rho = -0.7, v0 = 0.05; // Feller ok
        std::vector<double> strikes, prices;
        for (double K = 0.7; K <= 1.31; K += 0.05) {
            strikes.push_back(K);
            prices.push_back(hestonCOS(1.0, K, T, r, q, v0, kappa, theta, sigma_v, rho));
        }
        std::vector<double> p = calibrateHeston(1.0, T, r, q, strikes, prices);
        double worst = 0.0;
        for (size_t i = 0; i < strikes.size(); ++i) {
            double repriced = hestonCOS(1.0, strikes[i], T, r, q, p[4], p[0], p[1], p[2], p[3]);
            worst = std::max(worst, std::abs(repriced - prices[i]) / prices[i]);
        }
        check("Kalibrering rundtur, maks relativ prisfeil", worst, 0.0, 0.01);
    }

    std::printf("\n%s (%d feil)\n", failures ? "FEILET" : "ALLE TESTER OK", failures);
    return failures ? 1 : 0;
}
