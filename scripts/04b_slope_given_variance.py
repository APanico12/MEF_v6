"""04b_slope_given_variance - does the MEF switch once the variance may switch?

H0: MSIH-ARX with k regimes in the intercept and the variance and a common slope on dG_t.
H1: the same with a switching slope (the MSIH fits of 05c). Constant transition probabilities.
The number of regimes is the same under both, so the regimes are identified under H0 and the LR is
chi2(k - 1) (Krolzig 1997); also reported: the robust Wald test of beta_1 = ... = beta_k (QML sandwich,
48-lag HAC, from the H1 fit) and the slope gap between the two lowest-variance regimes (k = 3).
H1 fits are loaded from output/models (05c); CISO's are fitted here with the 05c settings. H0 fits
start from the H1 estimates with the slopes averaged, plus random starts, and are saved as
<H1 name>_slopecommon.joblib. If H0 ends above H1, H1 is refitted from the H0 estimates (<name>_refit).
--boot N: parametric bootstrap of the LR from the fitted H0 (warm starts) for --boot-regions, k = 3.
--lags: alternative lag set (robustness rows in the json and csv; separate model files with suffix _L<lags>).
Also: Ljung-Box statistics and autocorrelations at lags 24, 48, 168 of the residuals of the linear
model and of the main model (TVTP; CISO with constant transitions).
Outputs: output/tables/slope_given_variance.{json,csv,tex} (the .tex: main lags), ljung_box.csv.
Usage: python scripts/04b_slope_given_variance.py [--boot 99] [--boot-regions US48 CISO] [--lags 1,2,3,24,25,48,168]
       [--table-only] [REGION ...]
"""
import argparse
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox

from mef.data import ROOT, tvtp_driver, load_config, load_region
from mef.identity import bounds
from mef.msarx import MSARX, build_design, fit_linear
from mef.tests_regime import common_slope, h0_start, h1_start, slope_given_variance_boot, slope_test_stats, t_dof

warnings.simplefilter("ignore")
MODELS = ROOT / "output" / "models"
REGIONS = ["US48", "PJM", "MISO", "ERCO", "CISO"]
ORDER = ["PJM", "MISO", "ERCO", "CISO", "US48"]
LABEL = {"ERCO": "ERCOT", "CISO": "CAISO (benchmark)", "US48": "Contiguous U.S."}
MAIN_LAGS = (1, 2, 24)
H1_FIT = dict(n_starts=24, short_iter=30, n_best=3, em_iter=400, n_jobs=-1, verbose=False)   # as 05c
H0_FIT = dict(n_starts=12, short_iter=30, n_best=3, em_iter=400, n_jobs=-1, verbose=False)


def h1_name(region, k, lags):
    base = "US48_msih" if (region, k) == ("US48", 2) else f"{region}_msih_k{k}"
    return base if tuple(lags) == MAIN_LAGS else f"{base}_L{'-'.join(map(str, lags))}"


def load_or_fit(name, fit):
    path = MODELS / f"{name}.joblib"
    if path.exists():
        return joblib.load(path)
    t0 = time.time()
    r = fit().to_dict()
    joblib.dump(r, path)
    print(f"  fitted {name} in {time.time() - t0:.0f}s, llf {r['llf']:.1f}", flush=True)
    return r


def run_region(region, k, lags, cfg, boot_n=0, old=None):
    df = load_region(region, cfg)
    lo, hi = bounds(df)
    des = build_design(df, form="ecm", lags=lags)
    d0 = common_slope(des)
    name = h1_name(region, k, lags)
    h1 = load_or_fit(name, lambda: MSARX(des, k=k, switching_variance=True).fit(bounds=(lo, hi), seed=20 + k, **H1_FIT))
    p1 = MSARX(des, k=k, switching_variance=True).unpack(np.asarray(h1["vector"]))
    h0 = load_or_fit(f"{name}_slopecommon", lambda: MSARX(d0, k=k, switching_variance=True).fit(
        bounds=(lo, hi), seed=40 + k, extra_starts=[h0_start(p1, des)], **H0_FIT))
    p0 = MSARX(d0, k=k, switching_variance=True).unpack(np.asarray(h0["vector"]))
    if h0["llf"] > h1["llf"]:          # H1 nests H0: an H1 below H0 is a local optimum
        h1 = load_or_fit(f"{name}_refit", lambda: MSARX(des, k=k, switching_variance=True).fit(
            bounds=(lo, hi), seed=60 + k, extra_starts=[h1_start(p0, d0, des.slope), p1], **H1_FIT))
        p1 = MSARX(des, k=k, switching_variance=True).unpack(np.asarray(h1["vector"]))
    res = {"region": region, "lags": list(lags), **slope_test_stats(h0, h1), "theta": [lo, hi]}
    old = old or {}
    for tag in ("boot", "boot_t"):
        if tag in old:
            res[tag] = old[tag]
        elif boot_n:
            t0 = time.time()
            nu = t_dof(common_slope(des), k, p0) if tag == "boot_t" else None
            b = slope_given_variance_boot(des, k, (lo, hi), p0, p1, N=boot_n, seed=70 + k, nu=nu)
            b["p_boot"] = float((1 + sum(x >= res["LR"] for x in b["LR_sim"])) / (b["N"] + 1))
            res[tag] = b
            print(f"  {tag} {region} k={k}{'' if nu is None else f' (t, nu {nu:.1f})'}: N {b['N']}, cv95 {b['cv95']:.2f} "
                  f"(chi2 {b['chi2_cv95']:.2f}), p {b['p_boot']:.3f}, below null {b['share_below_null']:.2f}, "
                  f"{time.time() - t0:.0f}s", flush=True)
    return res


def ljung_box(cfg):
    rows = []
    for region in ORDER:
        df = load_region(region, cfg)
        tvtp = region != "CISO"
        des = build_design(df, form="ecm", z=tvtp_driver(df, cfg) if tvtp else None)
        m = joblib.load(MODELS / f"{region}_msi{'_tvtp' if tvtp else ''}.joblib")
        mod = MSARX(des, tvtp=tvtp)
        p = mod.unpack(np.asarray(m["vector"]))
        es = mod.e_step(p)
        e_ms = (es["smoothed"] * es["e"]).sum(0)
        for lab, e in (("linear", fit_linear(des)["resid"]), ("main", e_ms)):
            lb = acorr_ljungbox(e, lags=[24, 48, 168])
            ec = e - e.mean()
            acf = {j: float(ec[j:] @ ec[:-j] / (ec @ ec)) for j in (24, 48, 168)}
            rows.append({"region": region, "model": lab, **{f"acf{j}": acf[j] for j in acf},
                         **{f"Q{j}": float(lb.loc[j, "lb_stat"]) for j in (24, 48, 168)}})
    return pd.DataFrame(rows)


def pfmt(x):
    return "$<$0.001" if x < 0.001 else f"{x:.3f}"


def to_latex(results, lags):
    lines = [r"\begin{tabular}{llrrrrlll}", r"\toprule",
             r"Region & $K$ & LR & $p$ & Wald & $p$ & MEFs (t/MWh) & $\sigma$ (t/h) & Calm-state gap (s.e.) \\",
             r"\midrule"]
    key = "-".join(map(str, lags))
    for region in ORDER:
        for k in (2, 3):
            r = results.get(f"{region}|k{k}|{key}")
            if r is None:
                continue
            o = np.argsort(r["mef"])
            lines.append(" & ".join([LABEL.get(region, region) if k == 2 else "", str(k), f"{r['LR']:,.1f}",
                                     pfmt(r["p_LR"]), f"{r['Wald']:,.1f}", pfmt(r["p_Wald"]),
                                     " / ".join(f"{r['mef'][j]:.4f}" for j in o),
                                     " / ".join(f"{1e3 * r['sigma'][j]:,.0f}" for j in o),      # kt/h -> t/h
                                     f"{r['gap']:.4f} ({r['gap_se']:.4f})"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def write_tables(results, tables):
    rows = []
    for r in results.values():
        row = {k: v for k, v in r.items() if k not in ("boot", "boot_t")}
        for tag in ("boot", "boot_t"):
            if tag in r:
                row.update({f"p_{tag}": r[tag]["p_boot"], f"{tag}_cv95": r[tag]["cv95"], f"{tag}_nu": r[tag].get("nu")})
        rows.append(row)
    pd.DataFrame(rows).to_csv(tables / "slope_given_variance.csv", index=False)
    (tables / "slope_given_variance.tex").write_text(to_latex(results, MAIN_LAGS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("regions", nargs="*", default=REGIONS)
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--boot", type=int, default=0)
    ap.add_argument("--boot-regions", nargs="+", default=["US48", "CISO"])
    ap.add_argument("--lags", default="1,2,24")
    ap.add_argument("--no-lb", action="store_true")
    ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    tables = ROOT / cfg["paths"]["output"] / "tables"
    path = tables / "slope_given_variance.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    lags = tuple(int(x) for x in a.lags.split(","))
    if not a.table_only:
        for region in a.regions:
            for k in a.k:
                key = f"{region}|k{k}|{'-'.join(map(str, lags))}"
                boot_n = a.boot if (region in a.boot_regions and k == 3) else 0
                if key in results and (not boot_n or {"boot", "boot_t"} <= set(results[key])):
                    continue
                t0 = time.time()
                results[key] = run_region(region, k, lags, cfg, boot_n, results.get(key))
                r = results[key]
                print(f"{key}: LR {r['LR']:.1f} (p {r['p_LR']:.3g}), Wald {r['Wald']:.1f} (p {r['p_Wald']:.3g}), "
                      f"MEFs {np.round(r['mef'], 4).tolist()}, sigma {np.round(r['sigma'], 2).tolist()}, "
                      f"gap {r['gap']:.4f} ({r['gap_se']:.4f}), {time.time() - t0:.0f}s", flush=True)
                path.write_text(json.dumps(results, indent=1, default=float))
        if not a.no_lb and lags == MAIN_LAGS:
            lb = ljung_box(cfg)
            lb.to_csv(tables / "ljung_box.csv", index=False)
            print(lb.round(3).to_string(), flush=True)
    write_tables(results, tables)
    print((tables / "slope_given_variance.tex").read_text())


if __name__ == "__main__":
    main()
