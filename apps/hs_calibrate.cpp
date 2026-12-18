// hs_calibrate: calibrate a stochastic-volatility model to a cleaned surface.
//
//   hs_calibrate <surface.csv> [heston|bates|rough|rough_ns] [--starts N] [--steps N] [--fix name=value]...
//
// The CSV must contain the columns T,K,F,D,is_call,price,iv,weight (any order,
// extra columns ignored), as written by `python -m hestonsmile.data`.
// Prints calibrated parameters with Gauss-Newton standard errors and fit
// statistics in implied-volatility points.

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "hs/calibration.hpp"

namespace {

std::vector<std::string> split(const std::string& s, char d) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, d)) {
        while (!item.empty() && (item.back() == '\r' || item.back() == ' ')) item.pop_back();
        out.push_back(item);
    }
    return out;
}

std::vector<hs::Quote> readSurface(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::string line;
    std::getline(f, line);
    auto header = split(line, ',');
    std::map<std::string, size_t> col;
    for (size_t i = 0; i < header.size(); ++i) col[header[i]] = i;
    for (const char* c : {"T", "K", "F", "D", "is_call", "price", "iv", "weight"})
        if (!col.count(c)) throw std::runtime_error(std::string("missing column ") + c);
    std::vector<hs::Quote> q;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        auto v = split(line, ',');
        auto num = [&](const char* c) { return std::stod(v.at(col[c])); };
        hs::Quote x{num("T"), num("K"), num("F"), num("D"), num("is_call") != 0.0,
                    num("price"), num("iv"), num("weight")};
        q.push_back(x);
    }
    return q;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: hs_calibrate <surface.csv> [heston|bates|rough|rough_ns] [--starts N] "
                     "[--steps N] [--fix name=value]...\n";
        return 2;
    }
    try {
        std::string path = argv[1];
        hs::ModelType type = hs::ModelType::Heston;
        hs::CalibOptions opt;
        std::vector<std::pair<std::string, double>> fixes;
        for (int a = 2; a < argc; ++a) {
            std::string s = argv[a];
            if (s == "heston") type = hs::ModelType::Heston;
            else if (s == "bates") type = hs::ModelType::Bates;
            else if (s == "rough") type = hs::ModelType::RoughHeston;
            else if (s == "rough_ns") type = hs::ModelType::RoughHestonNS;
            else if (s == "--starts" && a + 1 < argc) opt.nStarts = std::stoi(argv[++a]);
            else if (s == "--steps" && a + 1 < argc) opt.roughSteps = std::stoi(argv[++a]);
            else if (s == "--fix" && a + 1 < argc) {
                std::string kv = argv[++a];
                auto eq = kv.find('=');
                fixes.emplace_back(kv.substr(0, eq), std::stod(kv.substr(eq + 1)));
            } else throw std::runtime_error("unknown argument " + s);
        }
        const auto& info = hs::paramInfo(type);
        opt.fixed.assign(info.size(), std::numeric_limits<double>::quiet_NaN());
        for (auto& [name, val] : fixes) {
            bool found = false;
            for (size_t k = 0; k < info.size(); ++k)
                if (info[k].name == name) { opt.fixed[k] = val; found = true; }
            if (!found) throw std::runtime_error("unknown parameter " + name);
        }

        auto quotes = readSurface(path);
        std::printf("%s: %zu quotes\n", hs::modelName(type).c_str(), quotes.size());
        auto r = hs::calibrate(type, quotes, opt);
        for (size_t k = 0; k < info.size(); ++k)
            std::printf("  %-7s = %10.5f  (+/- %.5f)%s\n", info[k].name.c_str(), r.params[k], r.stdErr[k],
                        std::isnan(opt.fixed[k]) ? "" : "  [fixed]");
        std::printf("  IV RMSE = %.3f vol pts, MAE = %.3f, max = %.3f\n", 100 * r.rmseIv, 100 * r.maeIv,
                    100 * r.maxAbsIv);
        std::printf("  %d LM iterations, %d residual evaluations, %.2f s, converged=%d\n", r.iterations,
                    r.evaluations, r.seconds, int(r.converged));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
