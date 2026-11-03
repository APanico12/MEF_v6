"""Tests for the number of regimes in the MSI-ARX (finding F5).

- chp_test: Carrasco, Hu & Ploberger (2014) optimal test of a linear ARX against Markov switching
  in the intercept and the slope on dG_t (two switching parameters). Follows MSTest's chpStat
  (Rodriguez-Rondon & Dufour) for one parameter, extended to a direction c on the unit circle;
  rho in [-rho_b, rho_b] with step 0.01. Critical values by parametric bootstrap under the null.
- lmc_lrt: local Monte Carlo likelihood-ratio test (Rodriguez-Rondon & Dufour 2024) of k0 against
  k1 regimes: LR on the data, N samples simulated from the k0 model at its estimates, both models
  re-estimated on each, p = (1 + #{LR_i >= LR_0}) / (N + 1). MSTest's LMCLRTest cannot be used
  directly because its MS-ARX switches only the mean and variance, in Hamilton's mean-adjusted form.
  null="gauss" draws Gaussian, homoskedastic errors under the null (the original tests); null="wild"
  (k0 = 1 only) multiplies the null residuals by Rademacher signs, which keeps the size of every hour's
  error (fat tails, volatility clustering, the link to |dG_t|) and removes any persistent structure
  (Liu 1988; Davidson & Flachaire 2008; Goncalves & Kilian 2004). The wild bootstrap is established for
  linear models and autoregressions but not for tests against Markov switching, and the wild null is
  not a fully specified model (Dufour 2006), so the paper uses it as a diagnostic, not as a test.
- slope_given_variance: does the MEF switch once the variance may switch? H0 is an MSIH-ARX with k
  regimes in the intercept and the variance and a common slope on dG_t, H1 adds a switching slope. The
  number of regimes is the same, so the regimes are identified under H0 and the LR is chi2(k - 1)
  (Krolzig 1997); the robust Wald test uses the QML sandwich covariance of H1. slope_given_variance_boot
  gives a parametric-bootstrap check from the fitted H0, with warm starts on every simulated sample.
"""
import dataclasses
import functools

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from scipy.special import log_ndtr, logsumexp
from scipy.signal import lfilter

from mef.msarx import MSARX, Design, MSARXResults, Params, fit_linear


# ----------------------------------------------------------------------------------------------
# CHP (2014)
# ----------------------------------------------------------------------------------------------
def _ols(y, X):
    theta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ theta
    return theta, e, np.mean(e ** 2)


def chp_stat(y, Xs, Xc, rho_b=0.7, n_angles=36, return_grid=False, tol_abs=None, tol_rel=1e-8,
             standardize=True, n_norm=None):
    """supTS and log(expTS) of CHP (2014) for switching in the columns of Xs.

    The switching columns are rescaled to unit standard deviation (constant left at 1) so that the
    directions c are uniform in a scale-free parameter space. expTS is returned in logs because
    exp((t - 1)^2 / 2) overflows for the t-ratios found in hourly data.
    Points where mu2t lies in the span of the null scores (e.g. rho = 0) give 0/0; like MSTest they
    contribute supTS = 0 and expTS term = 1. MSTest flags them with an absolute tolerance on
    mean(eps^2) (tol_abs = 1e-5 reproduces it); by default a scale-free tolerance is used,
    mean(eps^2) < tol_rel * mean(mu2t^2).
    standardize=False and n_norm (MSTest divides gamma by sqrt(n + p)) exist only to reproduce
    MSTest's chpStat in tests/test_tests_regime.py.
    """
    if standardize:
        sd = Xs.std(0)
        sd[sd == 0] = 1.0
        Xs = Xs / sd
    X = np.column_stack([Xs, Xc])
    T = len(y)
    _, e, s2 = _ols(y, X)
    L = X * (e / s2)[:, None]                                    # scores of all coefficients
    lsig = e ** 2 / (2 * s2 ** 2) - 1 / (2 * s2)
    Lall = np.column_stack([L, lsig])
    Q, _ = np.linalg.qr(Lall)                                    # projection on the null scores
    ls = L[:, :Xs.shape[1]]                                      # scores of the switching parameters
    if ls.shape[1] == 1:                                         # one switching parameter (MSTest's case)
        ls = np.column_stack([ls[:, 0], np.zeros(T)])
        Xs = np.column_stack([Xs[:, 0], np.zeros(T)])
        n_angles = 1
    elif ls.shape[1] != 2:
        raise ValueError("chp_stat handles one or two switching parameters")
    # 0.5 * (second derivative + outer product of scores), entries (11, 12, 22)
    base = 0.5 * np.column_stack([-Xs[:, 0] ** 2 / s2 + ls[:, 0] ** 2,
                                  -Xs[:, 0] * Xs[:, 1] / s2 + ls[:, 0] * ls[:, 1],
                                  -Xs[:, 1] ** 2 / s2 + ls[:, 1] ** 2])
    angles = np.linspace(0, np.pi, n_angles, endpoint=False)
    C = np.column_stack([np.cos(angles) ** 2, 2 * np.cos(angles) * np.sin(angles), np.sin(angles) ** 2])
    rhos = np.linspace(-rho_b, rho_b, int(round(2 * rho_b * 100)) + 1)
    sup, logexp = [], []
    for rho in rhos:
        # XS_t = rho * (XS_{t-1} + l_{t-1}), XS_0 = 0
        XS = lfilter([0.0, rho], [1.0, -rho], ls, axis=0)
        A = base + np.column_stack([ls[:, 0] * XS[:, 0],
                                    0.5 * (ls[:, 0] * XS[:, 1] + ls[:, 1] * XS[:, 0]),
                                    ls[:, 1] * XS[:, 1]])
        R = A - Q @ (Q.T @ A)
        gam = C @ A.sum(0) / np.sqrt(n_norm or T)
        esqe = np.einsum("ai,ij,aj->a", C, R.T @ R / T, C)
        m2 = np.einsum("ai,ij,aj->a", C, A.T @ A / T, C)
        degen = esqe < (tol_abs if tol_abs is not None else tol_rel * m2)
        t = gam / np.sqrt(np.maximum(esqe, 1e-300))
        sup.append(np.where(degen, 0.0, 0.5 * np.maximum(t, 0) ** 2))
        logexp.append(np.where(degen, 0.0, 0.5 * np.log(2 * np.pi) + 0.5 * (t - 1) ** 2 + log_ndtr(t - 1)))
    sup, logexp = np.array(sup), np.array(logexp)
    out = {"supTS": float(sup.max()), "log_expTS": float(logsumexp(logexp) - np.log(logexp.size))}
    if return_grid:
        out.update(rhos=rhos, angles=angles, sup_grid=sup)
    return out


def _wild(e, rng):
    """Rademacher wild draws e_t v_t: the size of every hour's error is kept, its sign randomised."""
    return e * rng.choice([-1.0, 1.0], len(e))


def _simulate_arx(theta, s2, X, ylag_cols, lags, y0_lags, rng, eps=None):
    """Simulate y_t = X_t theta + e_t recursively; the columns ylag_cols of X hold y_{t-j}.
    y0_lags[t, i] is the observed value of lag i used whenever t - lags[i] < 0.
    eps: error draws (default Gaussian with variance s2)."""
    T = X.shape[0]
    fixed = X.copy()
    fixed[:, ylag_cols] = 0.0
    c = fixed @ theta + (rng.normal(0, np.sqrt(s2), T) if eps is None else eps)
    phi = theta[ylag_cols]
    y = np.empty(T)
    for t in range(T):
        v = c[t]
        for i, j in enumerate(lags):
            v += phi[i] * (y[t - j] if t >= j else y0_lags[t, i])
        y[t] = v
    Xn = X.copy()
    for i, j in enumerate(lags):
        Xn[j:, ylag_cols[i]] = y[:-j]
        Xn[:j, ylag_cols[i]] = y0_lags[:j, i]
    return y, Xn


def chp_test(d: Design, rho_b=0.7, n_angles=36, B=199, seed=0, n_jobs=-1, null="gauss"):
    """CHP test with bootstrap p-values (share of bootstrap statistics >= observed).
    null: "gauss" (parametric bootstrap) or "wild" (Rademacher wild bootstrap of the OLS residuals)."""
    if null not in ("gauss", "wild"):
        raise ValueError("null must be 'gauss' or 'wild'")
    ps = d.Xs.shape[1]
    obs = chp_stat(d.y, d.Xs, d.Xc, rho_b, n_angles)
    X = np.column_stack([d.Xs, d.Xc])
    theta, e, s2 = _ols(d.y, X)
    lags = [int(n[3:]) for n in d.names_c if n.startswith("y_l")]
    cols = [ps + d.names_c.index(f"y_l{j}") for j in lags]
    y0 = X[:, cols].copy()

    def one(sd):
        rng = np.random.default_rng(sd)
        y, Xn = _simulate_arx(theta, s2, X, cols, lags, y0, rng, _wild(e, rng) if null == "wild" else None)
        return chp_stat(y, Xn[:, :ps], Xn[:, ps:], rho_b, n_angles)

    seeds = np.random.default_rng(seed).integers(0, 2 ** 31, B)
    boot = pd.DataFrame(Parallel(n_jobs=n_jobs)(delayed(one)(s) for s in seeds))
    return {**obs, "B": B, "rho_b": rho_b, "null": null,
            "p_supTS": float((1 + (boot["supTS"] >= obs["supTS"]).sum()) / (B + 1)),
            "p_expTS": float((1 + (boot["log_expTS"] >= obs["log_expTS"]).sum()) / (B + 1)),
            "cv95_supTS": float(boot["supTS"].quantile(0.95)),
            "cv95_log_expTS": float(boot["log_expTS"].quantile(0.95))}


# ----------------------------------------------------------------------------------------------
# LMC-LRT (Rodriguez-Rondon & Dufour 2024)
# ----------------------------------------------------------------------------------------------
def _fit_ms(d, k, bounds, fit_kw, sv=False, extra_starts=(), refine=False):
    """MSARX fit without the Hessian (standard errors are not needed for a likelihood ratio)."""
    m = MSARX(d, k=k, switching_variance=sv)
    m.results = lambda p, **meta: MSARXResults(m, p, compute_se=False, **meta)
    return m.fit(bounds=bounds, verbose=False, refine=refine, extra_starts=extra_starts, **fit_kw)


def _fit(d, k, bounds, fit_kw, extra_starts=(), refine=False):
    if k == 1:
        r = fit_linear(d)
        theta = r["params"].to_numpy()
        return r["llf"], {"theta": theta, "s2": r["sigma2"]}
    res = _fit_ms(d, k, bounds, fit_kw, extra_starts=extra_starts, refine=refine)
    return res.llf, res.params


def _t_draws(rng, T, nu):
    """Student-t draws with nu degrees of freedom, scaled to unit variance."""
    return rng.standard_t(nu, T) * np.sqrt((nu - 2) / nu)


def _simulate_ms(d, k, est, rng, eps=None, draw=None):
    """Simulate the design's y from a k-regime MSI-ARX or MSIH-ARX (k = 1: linear ARX) at estimates
    `est`. eps: error draws for k = 1. draw(rng, T): unit-variance innovations, scaled by the regime
    s.d. (default standard normal)."""
    ps = d.Xs.shape[1]
    lags = [int(n[3:]) for n in d.names_c if n.startswith("y_l")]
    cols = [d.names_c.index(f"y_l{j}") for j in lags]
    T = len(d.y)
    y0 = d.Xc[:, cols].copy()
    if k == 1:
        theta = est["theta"]
        mean_fixed = d.Xs @ theta[:ps] + np.delete(d.Xc, cols, axis=1) @ np.delete(theta[ps:], cols)
        phi, sig = theta[ps:][cols], np.full(T, np.sqrt(est["s2"]))
    else:
        p = est
        P = p.P
        s = np.empty(T, dtype=int)
        pi = np.linalg.matrix_power(P, 200)[:, 0]
        s[0] = rng.choice(k, p=pi / pi.sum())
        u = rng.random(T)
        for t in range(1, T):
            s[t] = np.searchsorted(np.cumsum(P[:, s[t - 1]]), u[t])
        s = np.minimum(s, k - 1)
        mean_fixed = np.einsum("tj,tj->t", d.Xs, p.b[s]) + np.delete(d.Xc, cols, axis=1) @ np.delete(p.c, cols)
        phi, sig = p.c[cols], np.sqrt(p.sigma2[s])
    if eps is None:
        eps = (rng.normal(size=T) if draw is None else draw(rng, T)) * sig
    c = mean_fixed + eps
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


def lmc_lrt(d: Design, k0, k1, bounds, N=99, seed=0, n_jobs=-1, fit_kw=None, null="gauss", warm=False):
    """Local Monte Carlo LR test of k0 against k1 regimes on design d.
    null: "gauss" or "wild" (k0 = 1 only; Rademacher signs on the OLS residuals).
    warm: each simulated fit also starts from the estimates on the observed data, so that the simulated
    fits are not weaker than the observed ones. Also returned: the share of simulated samples whose
    k1 fit ends below the k0 likelihood, and the mean regime persistence (mean p_jj) of the k1 fits."""
    if null not in ("gauss", "wild") or (null == "wild" and k0 != 1):
        raise ValueError("null must be 'gauss', or 'wild' with k0 = 1")
    fit_kw = fit_kw or dict(n_starts=10, short_iter=40, n_best=2, em_iter=300, n_jobs=1)
    # observed fits: more starts, the EM length of the saved fits and the quasi-Newton refinement, so that the
    # observed LR is the maximised one (the simulated fits keep fit_kw)
    obs_kw = {**fit_kw, "n_starts": 30, "n_best": 4, "n_jobs": -1,
              "short_iter": max(fit_kw.get("short_iter", 30), 60), "em_iter": max(fit_kw.get("em_iter", 300), 500)}
    llf0, est0 = _fit(d, k0, bounds, obs_kw, refine=True)
    llf1, est1 = _fit(d, k1, bounds, obs_kw, refine=True)
    lr0 = max(2 * (llf1 - llf0), 0.0)
    resid = fit_linear(d)["resid"] if null == "wild" else None

    def one(sd):
        rng = np.random.default_rng(sd)
        ds = _simulate_ms(d, k0, est0, rng, _wild(resid, rng) if null == "wild" else None)
        try:
            l0, _ = _fit(ds, k0, bounds, fit_kw, [est0] if warm and k0 > 1 else ())
            l1, p1 = _fit(ds, k1, bounds, fit_kw, [est1] if warm else ())
        except Exception:
            return np.nan, np.nan
        return 2 * (l1 - l0), float(np.mean(np.diag(p1.P)))

    seeds = np.random.default_rng(seed).integers(0, 2 ** 31, N)
    with np.errstate(all="ignore"):
        sims = np.array(Parallel(n_jobs=n_jobs)(delayed(one)(s) for s in seeds), dtype=float)
    sims = sims[np.isfinite(sims[:, 0])]
    raw, pjj = sims[:, 0], sims[:, 1]
    lrs = np.maximum(raw, 0.0)
    return {"k0": k0, "k1": k1, "LR": lr0, "N": int(lrs.size), "null": null, "warm": warm,
            "p_value": float((1 + (lrs >= lr0).sum()) / (lrs.size + 1)),
            "cv95": float(np.quantile(lrs, 0.95)), "LR_sim_max": float(lrs.max()),
            "LR_sim_median": float(np.median(lrs)), "share_below_null": float((raw < 0).mean()),
            "mean_pjj_obs": float(np.mean(np.diag(est1.P))), "mean_pjj_sim": float(np.median(pjj))}


# ----------------------------------------------------------------------------------------------
# Slope switching given switching variance
# ----------------------------------------------------------------------------------------------
def common_slope(d: Design):
    """H0 design: the slope column moves to the common block; the regimes keep intercept and variance."""
    ib = d.names_s.index(d.slope)
    keep = [j for j in range(d.Xs.shape[1]) if j != ib]
    return dataclasses.replace(d, Xs=d.Xs[:, keep], names_s=[d.names_s[j] for j in keep],
                               Xc=np.column_stack([d.Xs[:, ib], d.Xc]), names_c=[d.slope] + list(d.names_c),
                               slope=d.names_s[keep[0]])


def switching_slope(d0: Design, slope):
    """Inverse of common_slope: the column `slope` of the common block moves back to the switching block."""
    ic = d0.names_c.index(slope)
    keep = [j for j in range(d0.Xc.shape[1]) if j != ic]
    return dataclasses.replace(d0, Xs=np.column_stack([d0.Xs, d0.Xc[:, ic]]), names_s=list(d0.names_s) + [slope],
                               Xc=d0.Xc[:, keep], names_c=[d0.names_c[j] for j in keep], slope=slope)


def h0_start(p1: Params, d: Design):
    """H0 start from H1 estimates: the regime slopes are replaced by their mean."""
    ib = d.names_s.index(d.slope)
    keep = [j for j in range(d.Xs.shape[1]) if j != ib]
    return Params(p1.b[:, keep].copy(), np.r_[p1.b[:, ib].mean(), p1.c], p1.sigma2.copy(), P=p1.P.copy())


def h1_start(p0: Params, d0: Design, slope):
    """H1 start from H0 estimates: every regime gets the common slope (H1 then starts at the H0 likelihood)."""
    ic = d0.names_c.index(slope)
    return Params(np.column_stack([p0.b, np.full(len(p0.b), p0.c[ic])]), np.delete(p0.c, ic), p0.sigma2.copy(),
                  P=p0.P.copy())


def slope_test_stats(h0: dict, h1: dict):
    """LR, robust Wald (beta_1 = ... = beta_k) and the slope gap from fitted H0 and H1 (to_dict output).
    For k = 3 the gap is between the two lowest-variance regimes; for k = 2 between the two regimes."""
    k = h1["k"]
    b, V = np.asarray(h1["mef"], dtype=float), np.asarray(h1["mef_cov"], dtype=float)
    R = np.eye(k)[1:] - np.eye(k)[:-1]
    rb = R @ b
    wald = float(rb @ np.linalg.solve(R @ V @ R.T, rb))
    lr = max(2 * (h1["llf"] - h0["llf"]), 0.0)
    sig = np.sqrt(np.asarray(h1["sigma2"], dtype=float))
    calm = sorted([j for j in range(k) if k == 2 or j != int(np.argmax(sig))], key=lambda j: b[j])
    lo, hi = calm[0], calm[-1]
    return {"k": k, "df": k - 1, "LR": lr, "p_LR": float(stats.chi2.sf(lr, k - 1)), "Wald": wald,
            "p_Wald": float(stats.chi2.sf(wald, k - 1)), "gap": float(b[hi] - b[lo]),
            "gap_se": float(np.sqrt(V[hi, hi] + V[lo, lo] - 2 * V[hi, lo])), "mef": b.tolist(),
            "sigma": sig.tolist(), "share": np.asarray(h1["smoothed"].mean()).tolist(),
            "duration": np.asarray(h1["duration"], dtype=float).tolist(), "llf0": h0["llf"], "llf1": h1["llf"],
            "sigma_h0": np.sqrt(np.asarray(h0["sigma2"], dtype=float)).tolist()}


def t_dof(d0: Design, k, p0: Params):
    """Degrees of freedom of a Student-t fitted by ML to the standardized residuals of the fitted H0
    (MSIH): z_t = sum_j xi_{j,t|T} e_{j,t} / sigma_j. Bounded below at 2.5 so the variance exists."""
    es = MSARX(d0, k=k, switching_variance=True).e_step(p0)
    z = (es["smoothed"] * es["e"] / np.sqrt(p0.sigma2)[:, None]).sum(0)
    nu, _, _ = stats.t.fit(z / z.std(), floc=0)
    return float(max(nu, 2.5))


def slope_given_variance_boot(d: Design, k, bounds, p0: Params, p1: Params, N=99, seed=0, n_jobs=-1, fit_kw=None,
                              nu=None):
    """Parametric bootstrap of the slope LR from the fitted H0 (MSIH, common slope). Every simulated fit
    starts from the observed estimates (and H1 also from the simulated H0 fit), plus a few random starts.
    nu: Student-t innovations with nu degrees of freedom within each regime (default Gaussian); the null
    remains fully specified (Dufour 2006)."""
    fit_kw = fit_kw or dict(n_starts=4, short_iter=20, n_best=2, em_iter=300, n_jobs=1)
    d0 = common_slope(d)
    draw = None if nu is None else functools.partial(_t_draws, nu=nu)

    def one(sd):
        rng = np.random.default_rng(sd)
        ds0 = _simulate_ms(d0, k, p0, rng, draw=draw)
        ds1 = switching_slope(ds0, d.slope)
        try:
            r0 = _fit_ms(ds0, k, bounds, fit_kw, sv=True, extra_starts=[p0])
            r1 = _fit_ms(ds1, k, bounds, fit_kw, sv=True, extra_starts=[p1, h1_start(r0.params, ds0, d.slope)])
        except Exception:
            return np.nan
        return 2 * (r1.llf - r0.llf)

    seeds = np.random.default_rng(seed).integers(0, 2 ** 31, N)
    with np.errstate(all="ignore"):
        raw = np.array(Parallel(n_jobs=n_jobs)(delayed(one)(s) for s in seeds), dtype=float)
    raw = raw[np.isfinite(raw)]
    return {"N": int(raw.size), "LR_sim": np.maximum(raw, 0).tolist(), "share_below_null": float((raw < 0).mean()),
            "cv95": float(np.quantile(np.maximum(raw, 0), 0.95)), "chi2_cv95": float(stats.chi2.ppf(0.95, k - 1)),
            "errors": "gauss" if nu is None else "t", "nu": nu}
