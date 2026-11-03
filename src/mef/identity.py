"""Estimate the emissions identity E_t = sum_f theta_f G_{f,t} by year/region and report R^2 (finding F1).

Two views of theta_f (t CO2/MWh):
- `theta_*_eia`: EIA's published factors (mean and within-year s.d.);
- `theta_*_ols`: no-intercept OLS of E_t on coal, gas and oil generation.
The MEF of coal+gas generation is theta_gas + (theta_coal - theta_gas) * s, s = marginal coal
share in [0, 1], so [theta_gas, theta_coal] are the physical bounds used by msarx.py.
"""
import numpy as np
import pandas as pd

FUELS = ["coal", "gas", "oil"]


def fit_identity(df):
    """No-intercept OLS of emissions on fossil generation. Fuels with no generation are dropped."""
    X = df[[f"gen_{f}" for f in FUELS]]
    X = X.loc[:, X.abs().sum() > 0]
    y = df["emissions"].to_numpy()
    beta, *_ = np.linalg.lstsq(X.to_numpy(), y, rcond=None)
    resid = y - X.to_numpy() @ beta
    r2 = 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))
    out = {f"theta_{c[4:]}_ols": b for c, b in zip(X.columns, beta)}
    out.update(r2=r2, rmse=np.sqrt(np.mean(resid ** 2)), other_share=df["em_other"].sum() / y.sum())
    return out


def identity_table(df, region, by="year"):
    """One row per year (plus 'all'): published and OLS theta, R^2, bounds."""
    rows = []
    groups = list(df.groupby(by)) + [("all", df)]
    for key, g in groups:
        row = {"region": region, by: key, "n": len(g), **fit_identity(g)}
        for f in FUELS:
            th = g[f"theta_{f}"]
            row[f"theta_{f}_eia"] = th.mean()
            row[f"theta_{f}_eia_sd"] = th.std()
        row["coal_share_fossil"] = g["gen_coal"].sum() / g["gen_cg"].sum()
        rows.append(row)
    return pd.DataFrame(rows)


def bounds(df):
    """Physical MEF bounds [theta_gas, theta_coal] (t/MWh) from EIA's published factors."""
    return float(df["theta_gas"].mean()), float(df["theta_coal"].mean())


def coal_share(mef, theta_gas, theta_coal):
    """Marginal coal share s implied by an MEF on coal+gas generation (eq. mef_identity)."""
    return (np.asarray(mef) - theta_gas) / (theta_coal - theta_gas)


def marginal_fuel(df, weights, fuels=("coal", "gas"), driver="net_load", mask=None, hac_lags=48):
    """Eq. (marginal_fuel): WLS of dG_f on d(driver) for each regime, weights = smoothed probabilities.

    weights: DataFrame (index = hours, one column per regime). mask: optional boolean Series that
    restricts the hours (e.g. pre/post break). Returns one row per regime and fuel with the slope
    (marginal fuel probability), its HAC s.e., and the implied coal share s~_k.
    """
    import statsmodels.api as sm

    dx = df[driver].diff()
    rows = []
    for k in weights.columns:
        w = weights[k]
        for f in fuels:
            dy = df[f"gen_{f}"].diff()
            data = pd.concat({"dy": dy, "dx": dx, "w": w}, axis=1).dropna()
            if mask is not None:
                data = data[mask.reindex(data.index).fillna(False).to_numpy()]
            r = sm.WLS(data["dy"], sm.add_constant(data["dx"]), weights=data["w"]).fit(
                cov_type="HAC", cov_kwds={"maxlags": hac_lags})
            rows.append({"regime": k, "fuel": f, "beta": r.params["dx"], "se": r.bse["dx"],
                         "weight_sum": data["w"].sum()})
    out = pd.DataFrame(rows)
    piv = out.pivot(index="regime", columns="fuel", values="beta")
    if {"coal", "gas"} <= set(piv.columns):
        out["coal_share"] = out["regime"].map(piv["coal"] / (piv["coal"] + piv["gas"]))
    return out
