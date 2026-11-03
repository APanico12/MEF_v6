"""Carbon value of flexible load (Section 'Application'): Delta E = sum_t MEF_t * Delta L_t.

Demand-side MEFs. The regimes are those of the fossil-generation MSI-ARX (well identified in every
region). In each regime the demand-side MEF is the slope of a WLS regression of dE_t on dNL_t with
weights xi_t|T(k), as in Eq. (marginal_fuel); the static demand-side MEF is the unweighted slope.
(Estimated directly, an MSI-ARX on net load isolates a one-hour outlier regime in US48 and PJM, so it
is reported only as a robustness check in the SI.)
Three MEF series are compared:
  state  sum_k xi_t|T(k) beta^NL_k (smoothed probabilities: ex-post accounting);
  static the unweighted slope of dE_t on dNL_t;
  aef    hourly average emission factor E_t / net generation_t.
Load profiles (MW, local time):
  flat     1 MW in every hour;
  battery  1 MW / 4 MWh, 85% round trip: charges 1 MW in the 4 lowest-net-load hours of each day and
           discharges 0.85 MW in the 4 highest (a load-following proxy for price arbitrage);
  ev       1 MWh per day spread evenly over 00:00-06:00 (overnight charging).
Results are tonnes CO2 per year of operation, per MW of capacity.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

RTE = 0.85


def price_periods(df, z, middle=False):
    """Periods for the carbon value: the whole sample and the hours in the lowest and in the highest third of the
    gas price z (cheap and expensive gas), the same criterion as the hour-of-day figure.
    z: the TVTP driver aligned to df.index (see mef.data.tvtp_driver; ln Henry Hub since v5).
    middle: also return the hours strictly between the two terciles ("middle gas"); off by default, so callers that
    iterate over the periods (script 05c) are unchanged."""
    zz = pd.Series(np.asarray(z, dtype=float), index=df.index)
    lo, hi = zz.quantile([1 / 3, 2 / 3])
    out = {"2019-2025": pd.Series(True, index=df.index), "cheap gas": zz <= lo, "expensive gas": zz >= hi}
    if middle:
        out["middle gas"] = (zz > lo) & (zz < hi)
    return out


def demand_side_mefs(df, ms, hac_lags=48, col="net_load"):
    """Regime and static demand-side MEFs (t/MWh) from regressions of dE on dNL.
    col: the net-load column ("net_load" from EIA's reported demand, or "net_load_supply" from the supply-side load
    net generation + net imports, which v4 uses)."""
    xi = ms["smoothed"]
    d = pd.concat({"dE": df["emissions"].diff(), "dNL": df[col].diff()}, axis=1).loc[xi.index].dropna()
    X = sm.add_constant(d["dNL"])
    rows = {}
    for k in xi.columns:
        r = sm.WLS(d["dE"], X, weights=xi.loc[d.index, k]).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
        rows[k] = (r.params["dNL"], r.bse["dNL"])
    s = sm.OLS(d["dE"], X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    return {"beta": np.array([rows[k][0] for k in xi.columns]), "se": np.array([rows[k][1] for k in xi.columns]),
            "static": float(s.params["dNL"]), "static_se": float(s.bse["dNL"])}


def profiles(df, schedule="same_day", col="net_load"):
    """Hourly Delta L (MW) for each profile, indexed like df.
    schedule: "same_day" ranks the hours of each day by that day's net load (known only after the fact);
    "previous_day" ranks them by the net load of the same hour on the previous day, which an operator knows in advance.
    col: the net-load column used for the ranking (see demand_side_mefs)."""
    out = pd.DataFrame(index=df.index)
    out["flat"] = 1.0
    nl = df[col] if schedule == "same_day" else df[col].shift(24)
    day = df["local_date"]
    rank_lo = nl.groupby(day).rank(method="first")
    rank_hi = nl.groupby(day).rank(method="first", ascending=False)
    out["battery"] = np.where(rank_lo <= 4, 1.0, 0.0) - np.where(rank_hi <= 4, RTE, 0.0)
    ev_hours = df["hour"].between(0, 5)
    out["ev"] = np.where(ev_hours, 1.0 / 6.0, 0.0)
    return out


def mef_series(df, ms, beta, static_mef, probs="smoothed"):
    """Hourly MEF series (t/MWh) aligned to the model's hours; beta are the regime demand-side MEFs.
    probs: which regime probabilities weight the regimes, "smoothed" (xi_t|T, ex post) or "predicted" (xi_t|t-1,
    available when the decision for hour t is taken); ms must hold that key."""
    xi = ms[probs]
    idx = xi.index
    return pd.DataFrame({"state": xi.to_numpy() @ beta, "static": static_mef,
                         "aef": (df.loc[idx, "emissions"] / df.loc[idx, "net_gen"]).to_numpy()}, index=idx)


def carbon_value(df, mefs, prof, periods):
    """t CO2 per year for each profile x MEF series x period, plus energy drawn (MWh/yr)."""
    rows = []
    for pname, mask in periods.items():
        m = mask.reindex(mefs.index).fillna(False).to_numpy()
        years = m.sum() / 8766.0
        for prof_name in prof.columns:
            dl = prof.loc[mefs.index, prof_name].to_numpy()[m]
            row = {"period": pname, "profile": prof_name, "energy_MWh_yr": dl[dl > 0].sum() / years}
            for mt in mefs.columns:
                row[f"tCO2_yr_{mt}"] = float((mefs[mt].to_numpy()[m] * dl).sum() / years)
            rows.append(row)
    out = pd.DataFrame(rows)
    out["state_vs_static_pct"] = 100 * (out["tCO2_yr_state"] / out["tCO2_yr_static"] - 1)
    out["aef_vs_state_pct"] = 100 * (out["tCO2_yr_aef"] / out["tCO2_yr_state"] - 1)
    return out
