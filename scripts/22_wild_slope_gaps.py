"""22_wild_slope_gaps - slope gap of two-regime fits to wild-bootstrap samples without regimes, per ISO.

Same procedure as mef.placebo (src/mef/placebo.py) (the US48 run behind SI S3, gap 0.056): simulate the
linear ECM-ARX (lags 1,2,24) with Rademacher-signed OLS residuals, fit the constant-transition MSI-ARX
K=2 with SIM_FIT (as scripts/04), record the slope gap |beta_2 - beta_1| (regimes ordered by slope, so
the gap is non-negative) and the mean staying probability. The observed fit uses the same specification.
Usage: python scripts/22_wild_slope_gaps.py [--reps 30] [--jobs 18] [REGION ...]
Output: output/tables/wild_slope_gaps.json, paper/tables/wild_slope_gaps.tex
"""
import argparse, json, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed

from mef.placebo import FULL_FIT, SIM_FIT, lr_1v2, simulate_linear  # noqa: E402
from mef.data import ROOT, load_config, load_region
from mef.identity import bounds
from mef.msarx import build_design, fit_linear

warnings.simplefilter("ignore")
REGIONS = ["PJM", "MISO", "ERCO", "CISO", "US48"]
LABEL = {"ERCO": "ERCOT", "CISO": "CAISO (benchmark)", "US48": "Contiguous U.S.", "PJM": "PJM", "MISO": "MISO"}


def main(regions, reps, jobs):
    cfg = load_config()
    tabs = ROOT / cfg["paths"]["output"] / "tables"
    main_tab = pd.read_csv(tabs / "regional_main.csv").set_index("region")
    path = tabs / "wild_slope_gaps.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for reg in regions:
        if reg in res and res[reg]["draws"] >= reps:
            continue
        t0 = time.time()
        df = load_region(reg, cfg); bnds = bounds(df)
        d = build_design(df, form="ecm", lags=(1, 2, 24))
        lin = fit_linear(d); theta, e = lin["params"].to_numpy(), lin["resid"]
        obs = lr_1v2(d, bnds, FULL_FIT, seed=2)
        g_obs = abs(obs["mef"][1] - obs["mef"][0])

        def one(i):
            rng = np.random.default_rng(1000 + i)
            eps = e * rng.choice([-1.0, 1.0], len(e))
            try:
                s = lr_1v2(simulate_linear(d, theta, eps), bnds, SIM_FIT, seed=i)
            except Exception:
                return None
            return abs(s["mef"][1] - s["mef"][0]), float(np.mean(s["P_diag"])), s["LR"]

        out = [r for r in Parallel(n_jobs=jobs)(delayed(one)(i) for i in range(reps)) if r]
        g, p, lr = (np.array(x) for x in zip(*out))
        mm = main_tab.loc[reg]
        res[reg] = {"label": LABEL[reg], "draws": len(g), "failed": reps - len(g),
                    "gap_median": float(np.median(g)), "gap_p95": float(np.quantile(g, .95)),
                    "gap_min": float(g.min()), "gap_max": float(g.max()),
                    "observed_gap_main": float(mm["gap"]), "observed_model": mm["model"],
                    "observed_gap_constant_fit": float(g_obs),
                    "pjj_sim_median": float(np.median(p)), "pjj_obs_constant_fit": float(np.mean(obs["P_diag"])),
                    "LR_sim_median": float(np.median(lr)), "LR_obs": obs["LR"],
                    "gaps": g.tolist(), "pjj": p.tolist(), "seconds": time.time() - t0}
        path.write_text(json.dumps(res, indent=1))
        print(reg, f"{time.time() - t0:.0f}s", {k: v for k, v in res[reg].items() if k not in ("gaps", "pjj")}, flush=True)
    rows = []
    f = lambda v: f"{v:.3f}"
    for reg in REGIONS:
        if reg not in res: continue
        r = res[reg]
        rows.append(f"{r['label']} & {r['draws']} & {f(r['gap_median'])} & {f(r['gap_p95'])} & {f(r['observed_gap_main'])} & "
                    f"{r['pjj_sim_median']:.2f} & {r['pjj_obs_constant_fit']:.2f} \\\\")
    tex = "\n".join([r"\begin{tabular}{lrrrrrr}", r"\toprule",
        r" & & \multicolumn{2}{c}{Wild null: slope gap} & Observed & \multicolumn{2}{c}{Mean $p_{jj}$} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){6-7}",
        r"Region & Draws & Median & 95th pct. & gap & Simulated & Observed \\", r"\midrule", *rows,
        r"\bottomrule", r"\end{tabular}"]) + "\n"
    (ROOT / "paper" / "tables" / "wild_slope_gaps.tex").write_text(tex)
    print(tex)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("regions", nargs="*"); ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=18)
    a = ap.parse_args()
    main(a.regions or REGIONS, a.reps, a.jobs)
