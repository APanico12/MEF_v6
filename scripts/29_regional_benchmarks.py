"""29_regional_benchmarks - Table 2 (model comparison) for each ISO, for the Online Supplement.

The same comparison as the national Table 2 (mef.benchmarks.compare_models, the table builder of script 06): one-regime
ARX, US-FE, Hawkes, ARIMA-FE, net-load threshold, cubic spline, gradient boosting, the MSDR of Ben Amor et al. (2025)
and the regime-switching ARX models, on the same hours, with the in-sample Gaussian log-likelihood, BIC, MEFs with the
implied coal shares, expected durations and the 2025 one-step RMSE of models estimated on 2019-2024.
The full-sample regime fits saved by scripts 07 and 05c are reused (MSI-ARX k=2 with constant and with gas-price
transitions, MSIH-ARX k=2 and k=3); the three-regime MSI-ARX is fitted here. The three-regime model with gas-price
transitions is estimated for the national series only, so its row is left out for the ISOs.
Outputs: output/tables/<R>_benchmark_table.csv, paper/tables/<R>_benchmark_table.tex.
Run: python scripts/29_regional_benchmarks.py [--regions MISO,PJM,ERCO,CISO] [--tex-only]
"""
import argparse
import importlib.util
import time

import joblib
import pandas as pd

from mef.benchmarks import compare_models
from mef.data import ROOT, load_config, load_region, tvtp_driver
from mef.identity import bounds

_spec = importlib.util.spec_from_file_location("bench06", ROOT / "scripts" / "06_benchmarks.py")
bench06 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench06)

REGIONS = ["MISO", "PJM", "ERCO", "CISO"]
SAVED = {"msi": "msi", "msi_tvtp": "msi_tvtp", "msih": "msih_k2", "msih_k3": "msih_k3"}   # compare_models key -> file


def run(region, cfg, tex_only=False):
    df = load_region(region, cfg)
    lo, hi = bounds(df)
    tables = ROOT / cfg["paths"]["output"] / "tables"
    csv = tables / f"{region}_benchmark_table.csv"
    if not tex_only:
        t0 = time.time()
        saved = {}
        for key, name in SAVED.items():
            f = ROOT / "output" / "models" / f"{region}_{name}.joblib"
            if f.exists():
                saved[key] = joblib.load(f)
        comp = compare_models(df, z=tvtp_driver(df, cfg), saved=saved)
        comp.to_csv(csv, index=False)
        print(f"{region}: {time.time() - t0:.0f}s", flush=True)
        print(comp.to_string(index=False), flush=True)
    comp = pd.read_csv(csv)
    (ROOT / "paper" / "tables" / f"{region}_benchmark_table.tex").write_text(bench06.benchmark_latex(comp, lo, hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", default=",".join(REGIONS))
    ap.add_argument("--tex-only", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    for r in a.regions.split(","):
        run(r, cfg, tex_only=a.tex_only)


if __name__ == "__main__":
    main()
