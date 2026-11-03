"""Unit-root tests for Table diagnostics_summary (Phase 1).

- yearly ADF (BIC lags), Phillips-Perron and KPSS on hourly emissions filtered for hour x month,
  day-of-week and a linear trend (the v1 filter), as in Panel A of v1;
- Zivot-Andrews (one break in level and trend) and Lee-Strazicich (2003) LM test with two breaks
  (model C: level and trend) on daily de-seasonalised emissions over 2019-2025.
The LS break dates are searched on a weekly grid with 10% trimming; the augmentation lag is chosen
once by general-to-specific (max 8, 10% level) in the no-break LM regression.
"""
import numpy as np
import pandas as pd
from arch.unitroot import KPSS, PhillipsPerron, ZivotAndrews
from statsmodels.tsa.stattools import adfuller

# Lee & Strazicich (2003), Table 2, model C (T = 100): 1%, 5%, 10% critical values by break fractions.
LS_CV_C = {(0.2, 0.4): (-6.16, -5.59, -5.27), (0.2, 0.6): (-6.41, -5.74, -5.32), (0.2, 0.8): (-6.33, -5.71, -5.33),
           (0.4, 0.6): (-6.45, -5.67, -5.31), (0.4, 0.8): (-6.42, -5.65, -5.32), (0.6, 0.8): (-6.32, -5.73, -5.32)}


def filtered_hourly(df_year):
    """Emissions (kt/h) net of hour x month, day-of-week and a linear trend (v1 filter), plus mean."""
    y = df_year["emissions"].to_numpy() / 1e3
    hm = pd.get_dummies(df_year["hour"].astype(str) + "_" + df_year["month"].astype(str), dtype=float)
    dw = pd.get_dummies(df_year["dow"], prefix="d", dtype=float).iloc[:, 1:]
    X = np.column_stack([hm.to_numpy(), dw.to_numpy(), np.arange(len(y))])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ b + y.mean()


def yearly_tests(df):
    rows = []
    for year, g in df.groupby("year"):
        y = filtered_hourly(g)
        adf = adfuller(y, autolag="BIC")
        pp, kp = PhillipsPerron(y), KPSS(y)
        rows.append({"year": year, "ADF": adf[0], "ADF_p": adf[1], "ADF_lags": adf[2],
                     "PP": pp.stat, "PP_p": pp.pvalue, "KPSS": kp.stat, "KPSS_p": kp.pvalue})
    return pd.DataFrame(rows)


def daily_deseasonalised(df):
    """Daily mean emissions (kt/h) net of month and day-of-week effects (trend left in)."""
    d = df.groupby("local_date")["emissions"].mean() / 1e3
    X = np.column_stack([np.ones(len(d)),
                         pd.get_dummies(d.index.month, dtype=float).iloc[:, 1:].to_numpy(),
                         pd.get_dummies(d.index.dayofweek, dtype=float).iloc[:, 1:].to_numpy()])
    b, *_ = np.linalg.lstsq(X, d.to_numpy(), rcond=None)
    return pd.Series(d.to_numpy() - X[:, 1:] @ b[1:], index=d.index)


def zivot_andrews(y):
    za = ZivotAndrews(y, trend="ct", method="aic", trim=0.15)
    return {"ZA": za.stat, "ZA_p": za.pvalue, "ZA_lags": za.lags,
            "ZA_cv5": za.critical_values["5%"]}


def _ls_tau(y, Z, dZ, k):
    """LM t-statistic for given break dummies (Lee & Strazicich 2003)."""
    dy = np.diff(y)
    delta, *_ = np.linalg.lstsq(dZ, dy, rcond=None)
    Zn = Z[:, 1:]                           # the constant is absorbed by psi
    psi = y[0] - Zn[0] @ delta
    S = y - psi - Zn @ delta
    dS = np.diff(S)
    n = len(dy)
    cols = [dZ[k:], S[k:-1]]
    for i in range(1, k + 1):
        cols.append(dS[k - i:n - i])
    X = np.column_stack(cols)
    Y = dy[k:]
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    e = Y - X @ b
    s2 = e @ e / (len(Y) - X.shape[1])
    V = s2 * np.linalg.inv(X.T @ X)
    j = dZ.shape[1]
    return b[j] / np.sqrt(V[j, j]), b


def _ls_design(T, breaks, model):
    t = np.arange(1, T + 1, dtype=float)
    cols = [np.ones(T), t]
    for tb in breaks:
        D = (t > tb).astype(float)
        cols.append(D)
        if model == "C":
            cols.append(D * (t - tb))
    Z = np.column_stack(cols)
    dZ = np.diff(Z, axis=0)[:, 1:]          # the constant differences out
    return Z, dZ


def _ls_lag(y, max_lag=8, alpha=0.10):
    T = len(y)
    Z, dZ = _ls_design(T, [], "C")
    for k in range(max_lag, 0, -1):
        # t-statistic of the last augmentation lag
        dy = np.diff(y)
        delta, *_ = np.linalg.lstsq(dZ, dy, rcond=None)
        S = y - (y[0] - Z[0, 1:] @ delta) - Z[:, 1:] @ delta
        dS = np.diff(S)
        n = len(dy)
        X = np.column_stack([dZ[k:], S[k:-1]] + [dS[k - i:n - i] for i in range(1, k + 1)])
        Y = dy[k:]
        bb, *_ = np.linalg.lstsq(X, Y, rcond=None)
        e = Y - X @ bb
        V = (e @ e / (len(Y) - X.shape[1])) * np.linalg.inv(X.T @ X)
        if abs(bb[-1] / np.sqrt(V[-1, -1])) > 1.645:
            return k
    return 0


def lee_strazicich(y, model="C", trim=0.10, step=7, max_lag=8):
    """Two-break LM unit-root test; returns the minimum tau, the break dates and LS critical values."""
    y = np.asarray(y, dtype=float)
    T = len(y)
    k = _ls_lag(y, max_lag)
    lo, hi = int(trim * T), int((1 - trim) * T)
    grid = np.arange(lo, hi, step)
    best = (np.inf, None)
    for i, t1 in enumerate(grid):
        for t2 in grid[i + 1:]:
            if t2 - t1 < 2 * step:
                continue
            Z, dZ = _ls_design(T, [t1, t2], model)
            tau, _ = _ls_tau(y, Z, dZ, k)
            if tau < best[0]:
                best = (tau, (t1, t2))
    lam = tuple(min(LS_CV_C, key=lambda c: abs(c[0] - best[1][0] / T) + abs(c[1] - best[1][1] / T)))
    return {"LS": best[0], "LS_breaks": best[1], "LS_lags": k, "LS_lambda": (best[1][0] / T, best[1][1] / T),
            "LS_cv": LS_CV_C[lam], "LS_cv_lambda": lam}
