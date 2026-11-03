"""Linear benchmarks with matched regressors, lags and seasonal terms (finding F4).

Every MEF is the slope on coal+gas generation in t/MWh (data rescaled to kt and GWh):
- AEF:      average emission factor, E / total generation (what practitioners use as a default);
- US-FE:    E_t on G_t, oil, renewables and the seasonal dummies of the MSI-ARX (Eq. usfe);
- Hawkes:   dE_t on dG_t, d oil, d renewables (Eq. hawkes);
- ARIMA-FE: regression with ARMA(p, q) errors after partialling out the seasonal dummies,
            (p, q) chosen by BIC (Eq. arma);
- ARX:      the one-regime version of the MSI-ARX (same design), slope on dG_t.
Standard errors are Newey-West with 48 lags except ARIMA-FE (model-based).
The model comparison (compare_models, Table 4) adds, on the ARX design: a threshold in lagged net load (regime-specific
intercept and dG slope, tau by least squares); a cubic spline in net load interacted with dG (spline_row); gradient
boosting (MEF = mean central difference in dG); the MSDR of Ben Amor et al. (2025) (msdr_row); the Markov-switching ARX.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from statsmodels.tsa.arima.model import ARIMA

from mef.msarx import build_design, seasonal_dummies

SCALE = 1e3
HAC = {"cov_type": "HAC", "cov_kwds": {"maxlags": 48}}
ARIMA_MAXITER = 1000                        # ARIMA.fit iterations of the comparison rows (the default 50 stop short)


def _scaled(df):
    return pd.DataFrame({"E": df["emissions"], "G": df["gen_cg"], "oil": df["gen_oil"],
                         "ren": df["gen_ren"]}, index=df.index) / SCALE


def aef(df):
    return {"mef": df["emissions"].sum() / df["net_gen"].sum(), "se": np.nan}


def us_fe(df):
    s = _scaled(df)
    X = pd.concat([s[["G", "oil", "ren"]], seasonal_dummies(df)], axis=1)
    r = sm.OLS(s["E"], sm.add_constant(X)).fit(**HAC)
    return {"mef": r.params["G"], "se": r.bse["G"]}


def hawkes(df):
    s = _scaled(df).diff().dropna()
    r = sm.OLS(s["E"], sm.add_constant(s[["G", "oil", "ren"]])).fit(**HAC)
    return {"mef": r.params["G"], "se": r.bse["G"]}


def arx(df):
    d = build_design(df, form="ecm")
    X = np.column_stack([d.Xs, d.Xc])
    names = d.names_s + d.names_c
    r = sm.OLS(d.y, X).fit(**HAC)
    i = names.index(d.slope)
    return {"mef": r.params[i], "se": r.bse[i]}


def arima_fe(df, p_grid=(1, 2, 3), q_grid=(0, 1, 2)):
    s = _scaled(df)
    D = sm.add_constant(seasonal_dummies(df))
    res = s.apply(lambda c: sm.OLS(c, D).fit().resid)          # partial out seasonality (FWL)
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in p_grid:
            for q in q_grid:
                try:
                    r = ARIMA(res["E"].to_numpy(), exog=res[["G", "oil", "ren"]].to_numpy(),
                              order=(p, 0, q), trend="n").fit()
                except Exception:
                    continue
                if best is None or r.bic < best[0]:
                    best = (r.bic, (p, q), r)
    _, order, r = best
    return {"mef": r.params[0], "se": r.bse[0], "order": order}


METHODS = {"AEF": aef, "US-FE": us_fe, "Hawkes": hawkes, "ARIMA-FE": arima_fe, "ARX": arx}


def by_year(df, methods=METHODS, n_jobs=-1):
    """One row per (year, method): MEF and s.e."""
    jobs = [(y, name) for y in sorted(df["year"].unique()) for name in methods]
    out = Parallel(n_jobs=n_jobs)(delayed(methods[name])(df[df["year"] == y]) for y, name in jobs)
    return pd.DataFrame([{"year": y, "method": name, **o} for (y, name), o in zip(jobs, out)])


# ----------------------------------------------------------------------------------------------
# Full-sample comparison (Table T-bench): same hours, in-sample fit and 2025 one-step RMSE
# ----------------------------------------------------------------------------------------------
LOG2PI = np.log(2 * np.pi)


def _gauss_llf(e):
    return -0.5 * len(e) * (LOG2PI + np.log(np.mean(e ** 2)) + 1)


def _ols_fit(y, X):
    theta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return theta


def _row(name, llf=np.nan, n_params=np.nan, T=np.nan, mef=np.nan, rmse=np.nan, note=""):
    bic = -2 * llf + np.log(T) * n_params if np.isfinite(llf) else np.nan
    return {"model": name, "llf": llf, "n_params": n_params, "bic": bic, "mef": mef, "rmse_2025": rmse, "note": note}


def _linear_rows(df, d, train, test):
    """US-FE, Hawkes and ARIMA-FE rows of compare_models on the hours of design d. Controls that are zero in every hour
    (ERCOT reports no oil generation) are left out, so that they are not counted as parameters."""
    idx = d.index
    T = len(idx)
    s = _scaled(df).loc[idx]
    cols = ["G"] + [c for c in ("oil", "ren") if s[c].abs().sum() > 0]
    rows = []

    # US-FE: static levels, same seasonal dummies, no lags
    Xu = np.column_stack([np.ones(T), s[cols].to_numpy(), seasonal_dummies(df).loc[idx].to_numpy()])
    th = _ols_fit(s["E"].to_numpy(), Xu)
    th_tr = _ols_fit(s["E"].to_numpy()[train], Xu[train])
    rows.append(_row("US-FE", _gauss_llf(s["E"].to_numpy() - Xu @ th), Xu.shape[1] + 1, T, th[1],
                     np.sqrt(np.mean((s["E"].to_numpy() - Xu @ th_tr)[test] ** 2))))

    # Hawkes: first differences
    ds = _scaled(df).diff().loc[idx]
    Xh = np.column_stack([np.ones(T), ds[cols].to_numpy()])
    th = _ols_fit(ds["E"].to_numpy(), Xh)
    th_tr = _ols_fit(ds["E"].to_numpy()[train], Xh[train])
    rows.append(_row("Hawkes", _gauss_llf(ds["E"].to_numpy() - Xh @ th), Xh.shape[1] + 1, T, th[1],
                     np.sqrt(np.mean((ds["E"].to_numpy() - Xh @ th_tr)[test] ** 2))))

    # ARIMA-FE: ARMA(3,2) errors after partialling out the dummies (modal BIC order by year); the in-sample fit
    # partials them out on the full sample, the 2025 forecast on 2019-2024 only
    D = sm.add_constant(seasonal_dummies(df).loc[idx]).to_numpy()
    raw = s[["E"] + cols].to_numpy()
    res_tr = raw - D @ np.linalg.lstsq(D[train], raw[train], rcond=None)[0]
    res = raw - D @ np.linalg.lstsq(D, raw, rcond=None)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a_tr = ARIMA(res_tr[train, 0], exog=res_tr[train, 1:], order=(3, 0, 2), trend="n").fit(
            method_kwargs={"maxiter": ARIMA_MAXITER})
        pred = a_tr.apply(res_tr[:, 0], exog=res_tr[:, 1:]).predict()
        a_full = ARIMA(res[:, 0], exog=res[:, 1:], order=(3, 0, 2), trend="n").fit(
            method_kwargs={"maxiter": ARIMA_MAXITER})
    rows.append(_row("ARIMA-FE (3,2)", a_full.llf, len(a_full.params) + D.shape[1], T, a_full.params[0],
                     np.sqrt(np.mean((res_tr[:, 0] - pred)[test] ** 2)), "dummies partialled out"))
    return rows


def compare_models(df, train_end="2024-12-31", z=None, ms_fit=None, threshold_grid=np.arange(0.15, 0.851, 0.025),
                   saved=None):
    """Benchmark table on the hours of the MSI-ARX design.

    In-sample llf is the Gaussian log-likelihood of E_t (or dE_t, which has the same density given
    E_{t-1}) over the common hours. RMSE: one-step-ahead errors in 2025 from models estimated on
    2019-2024, with lagged values observed. MS models predict with P(S_t | Y_{t-1}).
    saved: optional {"msi": dict, "msi_tvtp": dict, "msi_k3": dict} of full-sample fits from
    05_msarx_us48 (MSARXResults.to_dict()); missing ones are estimated here.
    """
    saved = saved or {}

    ms_fit = ms_fit or dict(n_starts=30, short_iter=60, n_best=4, em_iter=500, seed=1)
    d = build_design(df, form="ecm", z=z)
    idx = d.index
    test = (df.loc[idx, "local_date"] > pd.Timestamp(train_end)).to_numpy()
    train = ~test
    T = len(idx)
    X = np.column_stack([d.Xs, d.Xc])
    names = d.names_s + d.names_c
    rows = []

    # 1. one-regime ARX
    th = _ols_fit(d.y, X)
    th_tr = _ols_fit(d.y[train], X[train])
    rows.append(_row("ARX (1 regime)", _gauss_llf(d.y - X @ th), X.shape[1] + 1, T, th[names.index("dG")],
                     np.sqrt(np.mean((d.y - X @ th_tr)[test] ** 2))))

    # 2-4. US-FE, Hawkes, ARIMA-FE
    rows += _linear_rows(df, d, train, test)

    # 5. Threshold on lagged net load: regime-specific intercept and dG slope
    nl = df["net_load"].shift(1).loc[idx].to_numpy()
    best = None
    for q in threshold_grid:
        tau = np.quantile(nl[train], q)
        hi = (nl > tau).astype(float)
        Xt = np.column_stack([d.Xs * (1 - hi)[:, None], d.Xs * hi[:, None], d.Xc])
        th = _ols_fit(d.y, Xt)
        e = d.y - Xt @ th
        if best is None or e @ e < best[0]:
            best = (e @ e, tau, Xt, th)
    _, tau, Xt, th = best
    th_tr = _ols_fit(d.y[train], Xt[train])
    rows.append(_row("Threshold (net load)", _gauss_llf(d.y - Xt @ th), Xt.shape[1] + 2, T,
                     f"{th[1]:.3f} / {th[3]:.3f}", np.sqrt(np.mean((d.y - Xt @ th_tr)[test] ** 2)),
                     f"tau = {tau / 1e3:.0f} GWh"))

    # 6. Cubic spline in net load interacted with dG
    rows.append(spline_row(df, train_end=train_end, z=z))

    # 7. Gradient boosting on the ARX features; MEF = average partial derivative in dG
    from sklearn.ensemble import HistGradientBoostingRegressor
    keep = [j for j, n in enumerate(names) if n != "const" and not n.startswith(("win_", "spr_", "sum_", "aut_", "m_", "dow_"))]
    assert names[keep[0]] == "dG"
    feats = np.column_stack([X[:, keep], df.loc[idx, ["hour", "month", "dow"]].to_numpy()])
    gb = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=0)
    gb_all = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=0)
    gb.fit(feats[train], d.y[train])
    gb_all.fit(feats, d.y)
    up, dn = feats.copy(), feats.copy()
    up[:, 0] += 0.5
    dn[:, 0] -= 0.5
    rows.append(_row("Gradient boosting", mef=float(np.mean(gb_all.predict(up) - gb_all.predict(dn))),
                     rmse=np.sqrt(np.mean((d.y - gb.predict(feats))[test] ** 2)), note="no likelihood"))

    # 8. MSDR (Ben Amor et al. 2025): MS regression of dE on a switching intercept and dG, no controls, i.i.d. errors,
    #    regime-specific error variance as in their reported estimates; full sample instead of rolling windows
    rows.append(msdr_row(df, z=z, train_end=train_end, ms_fit=ms_fit))

    # 9-14. MSI-ARX variants
    rows.append(_ms_row("MSI-ARX k=2", d, train, test, df, ms_fit, full=saved.get("msi")))
    if z is not None:
        rows.append(_ms_row("MSI-ARX k=2, TVTP", d, train, test, df, ms_fit, tvtp=True, full=saved.get("msi_tvtp")))
    if "msih" in saved:
        rows.append(_ms_row("MSIH-ARX k=2", d, train, test, df, ms_fit, full=saved["msih"], sv=True))
    rows.append(_ms_row("MSI-ARX k=3", d, train, test, df, ms_fit, k=3, full=saved.get("msi_k3")))
    if z is not None and "msi_k3_tvtp" in saved:
        rows.append(_ms_row("MSI-ARX k=3, TVTP", d, train, test, df, ms_fit, k=3, tvtp=True, full=saved["msi_k3_tvtp"]))
    if "msih_k3" in saved:
        rows.append(_ms_row("MSIH-ARX k=3", d, train, test, df, ms_fit, k=3, full=saved["msih_k3"], sv=True))
    return pd.DataFrame(rows)


def _ms_row(name, d, train, test, df, ms_fit, k=2, tvtp=False, full=None, sv=False):
    from mef.identity import bounds
    from mef.msarx import MSARX, Design

    lo, hi = bounds(df)
    if full is None:
        full = MSARX(d, k=k, tvtp=tvtp, switching_variance=sv).fit(bounds=(lo, hi), verbose=False, **ms_fit).to_dict()
    sub = Design(y=d.y[train], Xs=d.Xs[train], Xc=d.Xc[train], names_s=d.names_s, names_c=d.names_c,
                 index=d.index[train], z=None if d.z is None else d.z[train], slope=d.slope, info=d.info)
    p_tr = MSARX(sub, k=k, tvtp=tvtp, switching_variance=sv).fit(bounds=(lo, hi), verbose=False, **ms_fit).params
    m = MSARX(d, k=k, tvtp=tvtp, switching_variance=sv)
    es = m.e_step(p_tr)
    yhat = (es["predicted"] * (d.y[None, :] - es["e"])).sum(0)       # sum_k P(S_t=k|Y_{t-1}) x_t'b_k
    mef = " / ".join(f"{b:.3f}" for b in full["mef"])
    row = _row(name, full["llf"], full["n_params"], len(d.y), mef, np.sqrt(np.mean((d.y - yhat)[test] ** 2)))
    row["s_k"] = " / ".join(f"{(b - lo) / (hi - lo):.2f}" for b in full["mef"])
    row["duration"] = " / ".join(f"{x:.1f}" for x in full["duration"])   # TVTP: at the mean of z
    row["k"] = k
    return row


def spline_row(df, train_end="2024-12-31", z=None, n_df=8):
    """The cubic-spline benchmark as one table row: the one-regime ARX plus a cubic B-spline basis (n_df functions) in
    fuel-sum net load (GWh), entered alone and interacted with dG, so the slope on dG is b_dG + B(NL_t)'b. MEF: the mean of
    that slope over the hours. Same hours, train/test split and Gaussian likelihood as compare_models."""
    from patsy import dmatrix

    d = build_design(df, form="ecm", z=z)
    idx = d.index
    test = (df.loc[idx, "local_date"] > pd.Timestamp(train_end)).to_numpy()
    train = ~test
    X = np.column_stack([d.Xs, d.Xc])
    names = d.names_s + d.names_c
    nl = df.loc[idx, "net_load_fuelsum"].to_numpy() / SCALE
    B = np.asarray(dmatrix(f"bs(z, df={n_df}, degree=3, include_intercept=False) - 1", {"z": nl}))
    Xsp = np.column_stack([X, B, X[:, [names.index("dG")]] * B])
    th = _ols_fit(d.y, Xsp)
    th_tr = _ols_fit(d.y[train], Xsp[train])
    mef = th[names.index("dG")] + B @ th[X.shape[1] + B.shape[1]:]
    return _row("Cubic spline (net load)", _gauss_llf(d.y - Xsp @ th), Xsp.shape[1] + 1, len(idx), float(np.mean(mef)),
                np.sqrt(np.mean((d.y - Xsp @ th_tr)[test] ** 2)), f"df = {n_df}")


def msdr_row(df, z=None, train_end="2024-12-31", ms_fit=None):
    """The MSDR benchmark of Ben Amor et al. (2025) as one table row: two-regime Markov-switching regression of dE on a
    switching intercept and dG, no controls, independent errors, with the error variance switching with the regime (as in
    their reported estimates), on the hours of the MSI-ARX design. Same train/test split and fit settings as compare_models."""
    from mef.msarx import Design, build_design

    ms_fit = ms_fit or dict(n_starts=30, short_iter=60, n_best=4, em_iter=500, seed=1)
    d = build_design(df, form="ecm", z=z)
    idx = d.index
    test = (df.loc[idx, "local_date"] > pd.Timestamp(train_end)).to_numpy()
    train = ~test
    T = len(idx)
    ds = _scaled(df).diff().loc[idx]
    dd = Design(y=ds["E"].to_numpy(), Xs=np.column_stack([np.ones(T), ds["G"].to_numpy()]),
                Xc=np.empty((T, 0)), names_s=["const", "dG"], names_c=[],
                index=idx, slope="dG", info={"regressor": "gen_cg", "form": "diff"})
    return _ms_row("MSDR (1st differences)", dd, train, test, df, ms_fit, sv=True)
