"""04_regime_tests - linearity and number-of-regimes tests on the full hourly sample (finding F5).

For each region, on the same ECM design as the MSI-ARX (scripts 05 and 07):
  CHP     Carrasco-Hu-Ploberger (2014) supTS / expTS against switching in the intercept and the
          slope on dG_t; rho in [-0.7, 0.7]; parametric bootstrap, B = 199.
  LMC-LRT Rodriguez-Rondon & Dufour (2024) local Monte Carlo LR test, N = 99, for k = 1 vs 2 and
          k = 2 vs 3. The observed LR uses 30 random starts per model, the EM length of the saved fits
          and the quasi-Newton refinement; each simulated sample uses a few starts (SIM_FIT). For 1 vs 2 (null fitted by OLS) weaker optimisation of the alternative can
          only lower a simulated LR, which makes the test anti-conservative; for 2 vs 3 both fits are
          weakened and the bias has no definite sign. Table 3 shows the largest simulated LR so the
          margin of rejection is visible.
--null wild: the Gaussian null ignores the fat tails and volatility
clustering of the residuals, and with them it rejects linearity on data simulated without regimes.
The wild bootstrap is established for linear models and autoregressions, not for tests against Markov
switching, so its results are a diagnostic (what heteroskedasticity alone produces), reported in the SI;
the headline test is in 04b. The wild null multiplies the OLS residuals by Rademacher signs (CHP and
LMC 1 vs 2 only); each simulated
fit also starts from the estimates on the observed data (warm start) with WILD_FIT. The mean regime
persistence of the simulated fits is recorded: without regimes it is low, so persistence, not the size
of the errors, is what separates regimes from heteroskedasticity.
Each finished test is cached in output/tables/regime_tests_cache.json and skipped on reruns.
Usage: python scripts/04_regime_tests.py [--null wild] [--no23] [--table-only] [REGION ...]
Output (built from the cache, both for the SI): regime_tests_gauss.csv / .tex (Gaussian null, including
2 vs 3) and regime_tests_wild.csv / .tex (wild-null diagnostic). Table 3 of the paper is built by 04b.
"""
import json
import sys
import time
import warnings

import pandas as pd

from mef.data import ROOT, load_config, load_region
from mef.identity import bounds
from mef.msarx import build_design
from mef.tests_regime import chp_test, lmc_lrt

warnings.simplefilter("ignore", RuntimeWarning)
REGIONS = ["US48", "PJM", "MISO", "ERCO", "CISO"]
SIM_FIT = dict(n_starts=3, short_iter=15, n_best=1, em_iter=100, n_jobs=1)
WILD_FIT = dict(n_starts=6, short_iter=20, n_best=2, em_iter=200, n_jobs=1)
N_JOBS = 18
LABEL = {"ERCO": "ERCOT", "CISO": "CAISO (benchmark)", "US48": "Contiguous U.S."}
ORDER = {r: i for i, r in enumerate(["PJM", "MISO", "ERCO", "CISO", "US48"])}


def wild_latex(cache):
    """Table 3: linearity against Markov switching under the wild null; ISOs first, then US48."""
    fmt = lambda v, f: "--" if v is None or pd.isna(v) else format(v, f)
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{CHP} & \multicolumn{3}{c}{LMC-LRT: 1 vs.\ 2} & \multicolumn{2}{c}{Mean $p_{jj}$} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
             r"Region & supTS (95\% sim.) & $p$ & LR & Max.\ sim. & $p$ & Data & Simulated \\", r"\midrule"]
    rows = []
    for region in sorted(REGIONS, key=ORDER.get):
        c, l = cache.get(f"{region}|chp_wild"), cache.get(f"{region}|lmc12_wild")
        if not (c or l):
            continue
        c, l = c or {}, l or {}
        rows.append({"region": region, **{f"chp_{k}": v for k, v in c.items()}, **{f"lmc_{k}": v for k, v in l.items()}})
        lines.append(f"{LABEL.get(region, region)} & {fmt(c.get('supTS'), ',.1f')} ({fmt(c.get('cv95_supTS'), ',.1f')}) & "
                     f"{fmt(c.get('p_supTS'), '.3f')} & {fmt(l.get('LR'), ',.1f')} & {fmt(l.get('LR_sim_max'), ',.1f')} & "
                     f"{fmt(l.get('p_value'), '.3f')} & {fmt(l.get('mean_pjj_obs'), '.2f')} & {fmt(l.get('mean_pjj_sim'), '.2f')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return pd.DataFrame(rows), "\n".join(lines) + "\n"


def write_tables(cache, tables):
    t = table_from_cache(cache)
    t.to_csv(tables / "regime_tests_gauss.csv", index=False)
    (tables / "regime_tests_gauss.tex").write_text(to_latex(t))
    w, tex = wild_latex(cache)
    if len(w):            # SI diagnostic: what heteroskedasticity alone produces (not a test with known size)
        w.to_csv(tables / "regime_tests_wild.csv", index=False)
        (tables / "regime_tests_wild.tex").write_text(tex)
    return tex


def to_latex(t):
    """SI table (Gaussian null): ISOs first, then US48; LMC-LRT shown with the largest simulated LR."""
    lines = [r"\begin{tabular}{lcccccccc}", r"\toprule",
             r" & \multicolumn{4}{c}{CHP: $K=1$ vs.\ MS} & \multicolumn{2}{c}{LMC-LRT: 1 vs.\ 2} & \multicolumn{2}{c}{LMC-LRT: 2 vs.\ 3} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
             r"Region & supTS (c.v.) & $p$ & $\ln$ expTS & $p$ & LR (max.\ sim.) & $p$ & LR (max.\ sim.) & $p$ \\", r"\midrule"]
    fmt = lambda v, f: "--" if pd.isna(v) else format(v, f)
    lr = lambda v, m: "--" if pd.isna(v) else f"{v:,.1f} ({m:.1f})"
    t = t.assign(_o=t["region"].map(ORDER)).sort_values("_o")
    for _, r in t.iterrows():
        lines.append(f"{LABEL.get(r['region'], r['region'])} & {fmt(r['chp_supTS'], ',.1f')} ({fmt(r['chp_cv95_sup'], '.2f')}) & "
                     f"{fmt(r['chp_p_sup'], '.3f')} & {fmt(r['chp_log_expTS'], ',.1f')} & {fmt(r['chp_p_exp'], '.3f')} & "
                     f"{lr(r['lr12'], r['max_sim_12'])} & {fmt(r['p12'], '.3f')} & {lr(r['lr23'], r['max_sim_23'])} & "
                     f"{fmt(r['p23'], '.3f')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def table_from_cache(cache):
    rows = []
    for region in REGIONS:
        c, l12, l23 = (cache.get(f"{region}|{k}", {}) for k in ("chp", "lmc12", "lmc23"))
        if not (c or l12 or l23):
            continue
        rows.append({"region": region, "chp_supTS": c.get("supTS"), "chp_p_sup": c.get("p_supTS"),
                     "chp_cv95_sup": c.get("cv95_supTS"), "chp_log_expTS": c.get("log_expTS"),
                     "chp_p_exp": c.get("p_expTS"), "lr12": l12.get("LR"), "p12": l12.get("p_value"),
                     "cv95_12": l12.get("cv95"), "max_sim_12": l12.get("LR_sim_max"), "N12": l12.get("N"),
                     "lr23": l23.get("LR"), "p23": l23.get("p_value"), "cv95_23": l23.get("cv95"),
                     "max_sim_23": l23.get("LR_sim_max"), "N23": l23.get("N")})
    return pd.DataFrame(rows)


def main(regions, do23=True, null="gauss"):
    cfg = load_config()
    tables = ROOT / cfg["paths"]["output"] / "tables"
    cache_path = tables / "regime_tests_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    sfx = "" if null == "gauss" else f"_{null}"
    fit_kw = SIM_FIT if null == "gauss" else WILD_FIT

    def save(key, value):
        cache[key] = value
        cache_path.write_text(json.dumps(cache, indent=2, default=float))
        write_tables(cache, tables)

    for region in regions:
        df = load_region(region, cfg)
        lo, hi = bounds(df)
        des = build_design(df, form="ecm")
        if f"{region}|chp{sfx}" not in cache:
            t0 = time.time()
            r = chp_test(des, rho_b=0.7, B=199, seed=1, n_jobs=N_JOBS, null=null)
            save(f"{region}|chp{sfx}", r)
            print(f"{region} CHP ({null}) {time.time() - t0:.0f}s: supTS {r['supTS']:.1f} (p {r['p_supTS']:.3f}, "
                  f"cv95 {r['cv95_supTS']:.2f}), ln expTS {r['log_expTS']:.1f} (p {r['p_expTS']:.3f})", flush=True)
        tests = [("lmc12", 1, 2, 2)] + ([("lmc23", 2, 3, 3)] if do23 and null == "gauss" else [])
        for key, k0, k1, seed in tests:
            if f"{region}|{key}{sfx}" in cache:
                continue
            t0 = time.time()
            r = lmc_lrt(des, k0, k1, (lo, hi), N=99, seed=seed, n_jobs=N_JOBS, fit_kw=fit_kw, null=null,
                        warm=null == "wild")
            r["sim_fit"] = ", ".join(f"{a}={b}" for a, b in fit_kw.items() if a != "n_jobs")
            save(f"{region}|{key}{sfx}", r)
            print(f"{region} LMC {k0}v{k1} ({null}) {time.time() - t0:.0f}s: LR {r['LR']:.1f}, p {r['p_value']:.3f}, "
                  f"cv95 {r['cv95']:.2f}, max sim {r['LR_sim_max']:.2f}, N {r['N']}, below null "
                  f"{r['share_below_null']:.2f}, mean p_jj {r['mean_pjj_obs']:.2f} (sim {r['mean_pjj_sim']:.2f})", flush=True)


if __name__ == "__main__":
    tables = ROOT / load_config()["paths"]["output"] / "tables"
    if "--table-only" in sys.argv:
        print(write_tables(json.loads((tables / "regime_tests_cache.json").read_text()), tables))
        sys.exit()
    null = sys.argv[sys.argv.index("--null") + 1] if "--null" in sys.argv else "gauss"
    args = [a for a in sys.argv[1:] if a not in ("--no23", "--null", null)]
    main(args or REGIONS, do23="--no23" not in sys.argv, null=null)
