"""18_price_blind - do the regimes follow the gas price without using it? (Table 6 of the main text)

Restored from the v2 scripts 13_price_robustness (part 1) and 18_henry_hub_tests (part B), keeping the regressions that
Table 6 reports. Their fuel-cost (EIA-923) and load-measure parts are not used by the paper and need modules this package
no longer has.
The constant-transition version of the main model (two-regime MSI-ARX, output/models/<region>_msi.joblib) never sees
prices. Its daily share of High-MEF hours (mean smoothed probability) is regressed by OLS on the gas price z = ln Henry
Hub on the previous trading day (mef.data.tvtp_driver), lagged daily load (fuel-sum, over its mean) and its square and
dummies for Winter Storms Uri (10-20 Feb 2021) and Elliott (22-27 Dec 2022), with Newey-West s.e. (30 days):
  all        month-of-year, year and day-of-week fixed effects; also the effect of a one-s.d. rise in z (pp)
  within     month-of-sample and day-of-week fixed effects (identification from moves within a calendar month)
  nonwinter  March to November, month-of-year, year and day-of-week fixed effects
Outputs: output/tables/price_robustness.json (all) and henry_hub_tests.json (within, nonwinter), the names of the two
v2 scripts; 19_exhibits builds Table 6 (tables/price_panel.tex) from them.
Run: python scripts/18_price_blind.py
"""
import json

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm

from mef.data import ROOT, load_region, tvtp_driver

T = ROOT / "output" / "tables"
MODELS = ROOT / "output" / "models"
REGIONS = ["US48", "MISO", "ERCO", "PJM", "CISO"]
STORMS = [("2021-02-10", "2021-02-20"), ("2022-12-22", "2022-12-27")]


def daily_panel(region):
    """Daily means over the hours of the fit: High-MEF probability, z and fuel-sum load; lagged load, storms, calendar."""
    df = load_region(region)
    fit = joblib.load(MODELS / f"{region}_msi.joblib")
    xi = fit["smoothed"][int(np.argmax(fit["mef"]))]                    # High-MEF regime
    g = df.loc[xi.index]
    z = pd.Series(tvtp_driver(df), index=df.index).loc[xi.index]
    d = pd.DataFrame({"p_high": xi.to_numpy(), "z": z.to_numpy(), "date": g["local_date"].to_numpy(),
                      "load": g["load_fuelsum"].to_numpy()}).groupby("date").mean()
    d.index = pd.DatetimeIndex(d.index)
    d["load_lag"] = d["load"].shift(1) / d["load"].mean()
    d["storm"] = 0.0
    for a, b in STORMS:
        d.loc[a:b, "storm"] = 1.0
    d["month"], d["year"], d["dow"] = d.index.month, d.index.year, d.index.dayofweek
    d["mos"] = d.index.to_period("M").astype(str)
    return d.dropna()


def ols_hac(d, fe):
    """Coefficient on z and its Newey-West s.e., with lagged load, its square, storm dummies and the fixed effects fe."""
    X = d[["z", "load_lag"]].copy()
    X["load_lag2"], X["storm"] = d["load_lag"] ** 2, d["storm"]
    for c in fe:
        X = X.join(pd.get_dummies(d[c], prefix=c, drop_first=True, dtype=float))
    r = sm.OLS(d["p_high"], sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 30})
    return [float(r.params["z"]), float(r.bse["z"])]


def region_results(region):
    d = daily_panel(region)
    full = ols_hac(d, ["month", "year", "dow"])
    sd = float(d["z"].std())
    reduced = {"z_all": full, "effect_1sd_pp": 100 * full[0] * sd, "sd_z": sd, "days": int(len(d))}
    within = {"within": ols_hac(d, ["mos", "dow"]), "nonwinter": ols_hac(d[~d["month"].isin([12, 1, 2])], ["month", "year", "dow"])}
    return reduced, within


def main():
    pr, hh = {}, {}
    for r in REGIONS:
        reduced, within = region_results(r)
        pr[r], hh[r] = {"reduced_form": reduced}, within
        print(f"{r}: all {reduced['z_all'][0]:.3f} ({reduced['z_all'][1]:.3f}), +1 s.d. {reduced['effect_1sd_pp']:.1f} pp, "
              + ", ".join(f"{k} {v[0]:.3f} ({v[1]:.3f})" for k, v in within.items()) + f", {reduced['days']} days", flush=True)
    (T / "price_robustness.json").write_text(json.dumps(pr, indent=1))
    (T / "henry_hub_tests.json").write_text(json.dumps({"within": hh}, indent=1))
    print("wrote price_robustness.json, henry_hub_tests.json")


if __name__ == "__main__":
    main()
