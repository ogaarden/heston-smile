"""Render the result tables (Markdown) from docs/results/*.json into docs/results/tables.md,
and splice the headline table into README.md between the RESULTS markers.

    python analysis/make_tables.py
"""
from __future__ import annotations

import re

from common import REPO, RES, load_json

NAMES = {
    "heston": "Heston",
    "bates": "Bates (Heston + jumps)",
    "rough_param": "Rough Heston, κθ form",
    "rough_ns": "Rough Heston, Volterra form",
    "rough_ns_h05": "↳ same with H = ½ (classical)",
    "rough_fv": "Rough Heston, κ = 0, ξ₀ from var. swaps",
    "rough_fv_h05": "↳ same with H = ½ (classical)",
}


def vp(x):
    return f"{100 * x:.2f}"


def calibration_table(cal):
    rows = ["| model | free params | H | RMSE full surface | RMSE near ATM | near ATM < 30d | near ATM ≥ 30d |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for k, name in NAMES.items():
        f, n = cal["full"][k], cal["near_atm"][k]
        H = n["params"].get("H")
        Hs = "½" if H is not None and abs(H - 0.5) < 1e-9 else (f"{H:.2f}" if H is not None else "–")
        rows.append(f"| {name} | {n['n_free']} | {Hs} | {vp(f['rmse'])} | **{vp(n['rmse'])}** | "
                    f"{vp(n['rmse_short'])} | {vp(n['rmse_long'])} |")
    return "\n".join(rows)


def oos_table(oos):
    rows = ["| model | extrapolation full → full | extrapolation near-ATM → near-ATM | interpolation full → full |"
            " interpolation full → near-ATM |", "|---|---:|---:|---:|---:|"]
    for k, name in [("heston", "Heston"), ("bates", "Bates"), ("rough", "Rough Heston (Volterra form)")]:
        rows.append(f"| {name} | {vp(oos['extrapolation_full'][k]['test_rmse'])} | "
                    f"**{vp(oos['extrapolation_near'][k]['test_rmse_near'])}** | "
                    f"{vp(oos['interpolation'][k]['test_rmse'])} | {vp(oos['interpolation'][k]['test_rmse_near'])} |")
    return "\n".join(rows)


def risk_table(mr):
    rows = ["| product (6 months, % of forward) | Heston | rough Heston | difference |", "|---|---:|---:|---:|"]
    for name, h in mr["prices"]["heston"].items():
        r = mr["prices"]["rough"][name]
        rows.append(f"| {name} | {h['price']:.3f} ± {2 * h['se']:.3f} | {r['price']:.3f} ± {2 * r['se']:.3f} | "
                    f"{100 * (r['price'] / h['price'] - 1):+.1f}% |")
    return "\n".join(rows)


def headline(cal, rts, ide, oos, mr=None):
    m = cal["meta"]
    fv, fv5 = cal["near_atm"]["rough_fv"], cal["near_atm"]["rough_fv_h05"]
    ns, h, b = cal["near_atm"]["rough_ns"], cal["near_atm"]["heston"], cal["near_atm"]["bates"]
    lines = [
        "| question | evidence | result |",
        "|---|---|---|",
        f"| Is SPX volatility rough? | ATM-skew term structure, all 44 expiries (5 days – 1.6 years) | "
        f"ψ(τ) ∝ τ^{m['skew_slope']:.2f} ⇒ **H ≈ {m['skew_H']:.2f}** (model-free) |",
        f"| | S&P 500 realised volatility {rts['sample'][0][:4]}–{rts['sample'][1][:4]}, noise-corrected | "
        f"**H = {rts['H_noise_corrected']:.2f} ± {rts['H_noise_corrected_se']:.2f}**; rolling 4y median {rts['rolling_median']:.2f} |",
        f"| Does roughness improve the fit when *only H* differs? | κ = 0 model, identical forward-variance curve | "
        f"near-ATM RMSE **{vp(fv['rmse'])}** (H = {fv['params']['H']:.2f}) vs {vp(fv5['rmse'])} (H = ½) vol pts |",
        f"| Best near-the-money fit (8 params) | 218 quotes, 12 expiries | rough **{vp(ns['rmse'])}** vs Heston "
        f"{vp(h['rmse'])}, Bates {vp(b['rmse'])} vol pts |",
        f"| Best full-surface fit | 466 quotes incl. deep OTM puts | Bates {vp(cal['full']['bates']['rmse'])} "
        f"(jumps price the crash wing) |",
        f"| Is H identifiable from options? | profile over H, (H, κ) grid | only with the term structure pinned; "
        f"with free mean reversion H trades off against κ (calibrated H = {ns['params']['H']:.2f}) |",
    ]
    if oos:
        e = oos["extrapolation_near"]
        f = oos["extrapolation_full"]
        lines.append(f"| Predicting unseen short expiries (< 30d) from a ≥ 45d fit | near-ATM → near-ATM | rough "
                     f"**{vp(e['rough']['test_rmse_near'])}** vs Heston {vp(e['heston']['test_rmse_near'])}, "
                     f"Bates {vp(e['bates']['test_rmse_near'])} vol pts |")
        lines.append(f"| | full surface → full surface | Heston **{vp(f['heston']['test_rmse'])}** vs Bates "
                     f"{vp(f['bates']['test_rmse'])}, rough {vp(f['rough']['test_rmse'])} vol pts |")
    if mr:
        fs, cq = "Forward-start ATM call (3m -> 6m)", "Cliquet (monthly, cap/floor 3%)"
        hp, rp = mr["prices"]["heston"], mr["prices"]["rough"]
        lines.append(f"| Do models that agree on vanillas agree on exotics? | same 6m ATM anchor, control-variate MC | "
                     f"forward-start **{100 * (rp[fs]['price'] / hp[fs]['price'] - 1):+.1f}%** (forward vol "
                     f"{hp[fs]['forward_vol']:.2f}% vs {rp[fs]['forward_vol']:.2f}%), cliquet "
                     f"**{100 * (rp[cq]['price'] / hp[cq]['price'] - 1):+.1f}%**, down-and-in put within noise |")
    return "\n".join(lines)


def main():
    cal = load_json("calibration.json")
    rts = load_json("roughness_timeseries.json")
    ide = load_json("identifiability.json") if (RES / "identifiability.json").exists() else None
    oos = load_json("out_of_sample.json") if (RES / "out_of_sample.json").exists() else None
    mr = load_json("model_risk.json") if (RES / "model_risk.json").exists() else None
    parts = ["## Headline\n", headline(cal, rts, ide, oos, mr), "\n\n## Calibration (IV RMSE, vol points)\n",
             calibration_table(cal)]
    if oos:
        parts += ["\n\n## Out of sample (test IV RMSE, vol points)\n", oos_table(oos)]
    if mr:
        parts += ["\n\n## Model risk\n", risk_table(mr)]
    text = "".join(parts) + "\n"
    (RES / "tables.md").write_text(text, encoding="utf-8")
    print(text.encode("ascii", "replace").decode())

    readme = REPO / "README.md"
    s = readme.read_text(encoding="utf-8")
    block = "<!-- BEGIN RESULTS (generated by analysis/make_tables.py) -->\n" + headline(cal, rts, ide, oos, mr) + \
            "\n<!-- END RESULTS -->"
    if "<!-- BEGIN RESULTS" in s:
        s = re.sub(r"<!-- BEGIN RESULTS.*?<!-- END RESULTS -->", lambda _: block, s, flags=re.S)
    else:
        s = s.replace("<!-- RESULTS_TABLE -->", block)
    readme.write_text(s, encoding="utf-8")
    print("README.md updated")


if __name__ == "__main__":
    main()
