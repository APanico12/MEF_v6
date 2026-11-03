"""14_carbon_uncertainty - carbon values of flexible load in tonnes, with parameter and classification uncertainty
(v4 Sections 6 and 9).

  1. Classification in MEF units: given the data, the hourly MEF has posterior s.d. |beta_1 - beta_0| sqrt(xi (1 - xi)),
     at most |beta_1 - beta_0| / 2; also the expected share of mislabelled hours and the share with xi >= 0.9.
  2. Carbon values (t CO2/yr per MW) of the three v3 profiles (flat load, 1 MW / 4 MWh battery, overnight EV charging)
     under the state-dependent demand-side MEF, the static demand-side MEF and the hourly AEF, for 2019-2025 and for
     the hours of cheap, middle and expensive gas (lowest, middle and highest third of z; the middle third enters only
     carbon_uncertainty.json and the battery gas-price panel of script 20). Demand-side MEFs are WLS slopes of dE on
     the fuel-sum net load (fuel-type generation + metered net imports - wind - solar). 95% intervals combine parameter
     uncertainty (day-block bootstrap of the demand-side slopes) with classification uncertainty (regime paths drawn by
     forward filtering, backward sampling).
Outputs: output/tables/carbon_uncertainty.json, si/mef_posterior_sd.tex (SI Table S20).

Run: python scripts/14_carbon_uncertainty.py [--paths 500] [--boot 199]
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd

from mef.application import demand_side_mefs, price_periods, profiles
from mef.data import ROOT, tvtp_driver, load_region
from mef.scheduling import ffbs, transitions

REGIONS = ["MISO", "PJM", "ERCO", "US48", "CISO"]
LABEL = {"MISO": "MISO", "PJM": "PJM", "ERCO": "ERCOT", "US48": "Contiguous U.S.", "CISO": "CAISO (benchmark)"}
TABLES = ROOT / "output" / "tables"
NL = "net_load_fuelsum"
HOURS_PER_YEAR = 8766.0


def main_fit(region):
    return joblib.load(ROOT / "output" / "models" / f"{region}_{'msi' if region == 'CISO' else 'msi_tvtp'}.joblib")


def region_results(region, M, B, rng):
    df = load_region(region)
    fit = main_fit(region)
    xi_s = fit["smoothed"]
    idx = xi_s.index
    T = len(idx)
    filt = fit["filtered"].to_numpy()
    P = transitions(fit, T)
    xs = xi_s.to_numpy()
    beta = np.asarray(fit["mef"])
    dsm = demand_side_mefs(df, {"smoothed": xi_s}, col=NL)
    bNL, static = dsm["beta"], dsm["static"]
    psd = abs(beta[1] - beta[0]) * np.sqrt(xs[:, 0] * xs[:, 1])
    out = {"beta": beta.tolist(), "beta_NL": bNL.tolist(), "beta_NL_se": dsm["se"].tolist(), "static_NL": static,
           "posterior_sd": {"mean": float(psd.mean()), "p95": float(np.quantile(psd, 0.95)), "max": float(abs(beta[1] - beta[0]) / 2),
                            "mean_rel": float(psd.mean() / (xs @ beta).mean())},
           "mislabelled_share": float(1 - xs.max(1).mean()), "share_xi_ge_090": float((xs.max(1) >= 0.9).mean())}
    g = df.loc[idx]
    aef = (g["emissions"] / g["net_gen"]).to_numpy()
    prof = profiles(df, col=NL).loc[idx]
    periods = {k: v.reindex(idx).fillna(False).to_numpy()
               for k, v in price_periods(df, tvtp_driver(df), middle=True).items()}
    S = ffbs(filt, P, M, rng).astype(int)
    days = pd.factorize(g["local_date"])[0]
    nd = days.max() + 1
    dE = df["emissions"].diff().loc[idx].to_numpy()
    dNL = df[NL].diff().loc[idx].to_numpy()
    okd = np.isfinite(dE) & np.isfinite(dNL)

    def slopes(w):
        w = w * okd
        xm, ym = np.average(dNL[okd], weights=w[okd]), np.average(dE[okd], weights=w[okd])
        return np.sum((w * (dNL - xm) * (dE - ym))[okd]) / np.sum((w * (dNL - xm) ** 2)[okd])

    boot = []
    for _ in range(B):
        mult = np.bincount(rng.integers(0, nd, nd), minlength=nd)[days].astype(float)
        boot.append([slopes(mult * xs[:, 0]), slopes(mult * xs[:, 1]), slopes(mult)])
    boot = np.array(boot)
    cv = {}
    for pn in ["flat", "battery", "ev"]:
        cv[pn] = {}
        for per, m in periods.items():
            dl = prof[pn].to_numpy() * m
            years = m.sum() / HOURS_PER_YEAR
            v_state = float((xs @ bNL) @ dl / years)
            v_static = float(static * dl.sum() / years)
            both = np.array([(boot[k % B, :2][S[:, k]] * dl).sum() / years - boot[k % B, 2] * dl.sum() / years for k in range(M)])
            cv[pn][per] = {"state": v_state, "static": v_static, "aef": float(aef @ dl / years),
                           "gap": v_state - v_static, "gap_ci": np.quantile(both, [0.025, 0.975]).tolist(),
                           "gap_pct": 100 * (v_state / v_static - 1)}
    out["carbon_values"] = cv
    return out


def latex_psd(res):
    rows = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
            r"Region & $\beta_2-\beta_1$ & Conditional s.d.\ of the hourly MEF & 95th pct. & Upper bound & Expected mislabelled hours & Hours with $\xi\ge0.9$ \\",
            r"\midrule"]
    for r in REGIONS:
        o = res[r]
        rows.append(f"{LABEL[r]} & {o['beta'][1] - o['beta'][0]:.3f} & {o['posterior_sd']['mean']:.4f} & {o['posterior_sd']['p95']:.4f} & "
                    f"{o['posterior_sd']['max']:.4f} & {100 * o['mislabelled_share']:.1f}\\% & {100 * o['share_xi_ge_090']:.0f}\\% \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", type=int, default=500)
    ap.add_argument("--boot", type=int, default=199)
    a = ap.parse_args()
    (TABLES / "si").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(45)
    res = {}
    for r in REGIONS:
        res[r] = region_results(r, a.paths, a.boot, rng)
        c = res[r]["carbon_values"]
        print(f"{r}: beta_NL {np.round(res[r]['beta_NL'], 3).tolist()} static {res[r]['static_NL']:.3f}; posterior sd "
              f"{res[r]['posterior_sd']['mean']:.4f}; " + "; ".join(
                  f"{pn} {c[pn]['2019-2025']['state']:,.0f}/{c[pn]['2019-2025']['static']:,.0f}/{c[pn]['2019-2025']['aef']:,.0f} gap "
                  f"{c[pn]['2019-2025']['gap']:+.1f} {np.round(c[pn]['2019-2025']['gap_ci'], 1).tolist()} cheap {c[pn]['cheap gas']['gap']:+.1f}"
                  f" exp {c[pn]['expensive gas']['gap']:+.1f}" for pn in c), flush=True)
    (TABLES / "carbon_uncertainty.json").write_text(json.dumps(res, indent=1, default=float))
    (TABLES / "si" / "mef_posterior_sd.tex").write_text(latex_psd(res))
    print("wrote carbon_uncertainty.json, si/mef_posterior_sd.tex")


if __name__ == "__main__":
    main()
