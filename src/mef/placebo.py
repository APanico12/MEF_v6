"""Size check of the regime tests: is the test of the one-regime ARX against two regimes informative?

1. Residual diagnostics of the linear Model 4 (kurtosis, ARCH(24) LM, s.d. by |dG| quartile, ACF).
2. Size check: simulate the linear Model 4 (no regimes) with Gaussian or wild (Rademacher)
   errors and compute the 1-vs-2 LR exactly as lmc_lrt does for simulated samples.
3. Slope switching given variance regimes: MSIH with common vs switching MEF.

Reads only; writes output/regime_test_size_<REGION>.json.
Usage: python -m mef.placebo US48 --reps 30 [--lags 1,2,24] [--jobs 8]
"""
import argparse
import json

import numpy as np
from joblib import Parallel, delayed
from scipy import stats

from mef.data import ROOT, load_config, load_region
from mef.identity import bounds
from mef.msarx import MSARX, Design, build_design, fit_linear

SIM_FIT = dict(n_starts=3, short_iter=15, n_best=1, em_iter=100, n_jobs=1)     # as scripts/04
FULL_FIT = dict(n_starts=10, short_iter=30, n_best=2, em_iter=300, n_jobs=1)


def lag_cols(d):
    lags = [int(n[3:]) for n in d.names_c if n.startswith("y_l")]
    return lags, [d.names_c.index(f"y_l{j}") for j in lags]


def simulate_linear(d, theta, eps):
    """y from the linear ARX at theta with errors eps (no regimes); lag columns rebuilt from y."""
    ps = d.Xs.shape[1]
    lags, cols = lag_cols(d)
    T = len(d.y)
    y0 = d.Xc[:, cols].copy()
    c = d.Xs @ theta[:ps] + np.delete(d.Xc, cols, axis=1) @ np.delete(theta[ps:], cols) + eps
    phi = theta[ps:][cols]
    y = np.empty(T)
    for t in range(T):
        v = c[t]
        for i, j in enumerate(lags):
            v += phi[i] * (y[t - j] if t >= j else y0[t, i])
        y[t] = v
    Xc = d.Xc.copy()
    for i, j in enumerate(lags):
        Xc[j:, cols[i]] = y[:-j]
    return Design(y=y, Xs=d.Xs, Xc=Xc, names_s=d.names_s, names_c=d.names_c, index=d.index,
                  slope=d.slope, info=d.info)


def lr_1v2(d, bnds, fit_kw, seed):
    l0 = fit_linear(d)["llf"]
    r = MSARX(d, k=2).fit(bounds=bnds, verbose=False, refine=False, seed=seed, **fit_kw)
    ib = d.names_s.index(d.slope)
    return {"LR": max(2 * (r.llf - l0), 0.0), "mef": r.params.b[:, ib].tolist(),
            "P_diag": np.diag(r.params.P).tolist()}


def diagnostics(d):
    lin = fit_linear(d)
    e = lin["resid"]
    T, L = len(e), 24
    z = e / e.std()
    e2 = e ** 2
    X = np.column_stack([np.ones(T - L)] + [e2[L - j:T - j] for j in range(1, L + 1)])
    b, *_ = np.linalg.lstsq(X, e2[L:], rcond=None)
    r2 = 1 - ((e2[L:] - X @ b) ** 2).sum() / ((e2[L:] - e2[L:].mean()) ** 2).sum()
    adg = np.abs(d.Xs[:, d.names_s.index(d.slope)])
    q = np.digitize(adg, np.quantile(adg, [.25, .5, .75]))
    ec = e - e.mean()
    return {"excess_kurtosis": float(stats.kurtosis(z)), "share_abs_z_gt4": float((np.abs(z) > 4).mean()),
            "ARCH24_TR2": float((T - L) * r2), "ARCH24_crit5": float(stats.chi2.ppf(.95, L)),
            "sd_by_absdG_quartile": [float(e[q == i].std()) for i in range(4)],
            "acf": {j: float(ec[j:] @ ec[:-j] / (ec @ ec)) for j in (1, 2, 24, 48, 168)}}


def slope_given_msih(d, bnds):
    """LR of switching vs common MEF, both with switching intercept and variance (k = 2)."""
    r1 = MSARX(d, k=2, switching_variance=True).fit(bounds=bnds, verbose=False, seed=6, **FULL_FIT)
    dc = Design(y=d.y, Xs=d.Xs[:, [0]], Xc=np.column_stack([d.Xs[:, [1]], d.Xc]), names_s=["const"],
                names_c=[d.slope] + d.names_c, index=d.index, slope="const", info=d.info)
    r0 = MSARX(dc, k=2, switching_variance=True).fit(bounds=bnds, verbose=False, seed=7, **FULL_FIT)
    ib = d.names_s.index(d.slope)
    return {"LR": 2 * (r1.llf - r0.llf), "mef": r1.params.b[:, ib].tolist(),
            "sd": np.sqrt(r1.params.sigma2).tolist(), "P_diag": np.diag(r1.params.P).tolist(),
            "chi2_1_p": float(stats.chi2.sf(max(2 * (r1.llf - r0.llf), 0), 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("region")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--lags", default="1,2,24")
    ap.add_argument("--jobs", type=int, default=-1)
    a = ap.parse_args()
    cfg = load_config()
    df = load_region(a.region, cfg)
    bnds = bounds(df)
    d = build_design(df, form="ecm", lags=tuple(int(x) for x in a.lags.split(",")))
    lin = fit_linear(d)
    theta, e = lin["params"].to_numpy(), lin["resid"]
    out = {"region": a.region, "lags": a.lags, "T": len(d.y), "diagnostics": diagnostics(d),
           "observed_1v2": lr_1v2(d, bnds, FULL_FIT, seed=2)}
    print(json.dumps(out, indent=1), flush=True)

    def one(null, i):
        rng = np.random.default_rng(1000 * (null == "wild") + i)
        eps = (rng.normal(0, np.sqrt(lin["sigma2"]), len(e)) if null == "gauss"
               else e * rng.choice([-1.0, 1.0], len(e)))
        return {"null": null, **lr_1v2(simulate_linear(d, theta, eps), bnds, SIM_FIT, seed=i)}

    sims = Parallel(n_jobs=a.jobs)(delayed(one)(n, i) for n in ("gauss", "wild") for i in range(a.reps))
    for n in ("gauss", "wild"):
        L = np.array([s["LR"] for s in sims if s["null"] == n])
        g = np.array([s["mef"][1] - s["mef"][0] for s in sims if s["null"] == n])
        out[f"no_regime_{n}"] = {"LR_q05_med_max": [float(np.quantile(L, .05)), float(np.median(L)), float(L.max())],
                                 "mef_gap_median": float(np.median(g)), "runs": len(L)}
    out["slope_given_MSIH"] = slope_given_msih(d, bnds)
    print(json.dumps({k: v for k, v in out.items() if k not in ("diagnostics", "observed_1v2")}, indent=1))
    dest = ROOT / cfg["paths"]["output"] / f"regime_test_size_{a.region}.json"
    dest.write_text(json.dumps(out, indent=1, default=float))
    print("saved", dest)


if __name__ == "__main__":
    main()
