"""CHP statistic: exact agreement with MSTest's chpStat (R, v0.1.8) on three AR(2) series.

tests/data/chp_ref.R generated the series and the reference values. MSTest scores the switching
mean mu (score = intercept score x (1 - sum phi)), divides gamma by sqrt(n + p) and flags
degenerate rho with an absolute tolerance of 1e-5; the options below reproduce those conventions.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mef.msarx import MSARX, Design, Params
from mef.tests_regime import (_simulate_arx, _t_draws, _wild, chp_stat, common_slope, h0_start, h1_start,
                              slope_given_variance_boot, slope_test_stats, switching_slope, t_dof)

DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize("case", [1, 2, 3])
def test_chp_matches_mstest(case):
    ref = pd.read_csv(DATA / "chp_ref_out.csv").set_index("case").loc[case]
    y = pd.read_csv(DATA / f"chp_case{case}.csv")["y"].to_numpy()
    Y, Xc = y[2:], np.column_stack([y[1:-1], y[:-2]])
    th, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(Y)), Xc]), Y, rcond=None)
    k = 1 - th[1:].sum()
    r = chp_stat(Y, np.full((len(Y), 1), k), Xc, rho_b=0.7, tol_abs=1e-5, standardize=False, n_norm=len(Y) + 2)
    assert r["supTS"] == pytest.approx(ref["supTS"], abs=1e-6)
    assert np.exp(r["log_expTS"]) == pytest.approx(ref["expTS"], abs=1e-6)


# ---- wild null and slope-given-variance test ----
def _toy_design(T=400, seed=0):
    rng = np.random.default_rng(seed)
    dG = rng.normal(size=T)
    ylag = rng.normal(size=T)
    other = rng.normal(size=T)
    y = 0.2 + 0.6 * dG + 0.3 * ylag + 0.1 * other + rng.normal(scale=0.5, size=T)
    return Design(y=y, Xs=np.column_stack([np.ones(T), dG]), Xc=np.column_stack([ylag, other]),
                  names_s=["const", "dG"], names_c=["y_l1", "x"], index=pd.RangeIndex(T), slope="dG")


def test_wild_keeps_error_size():
    e = np.random.default_rng(1).standard_t(3, 1000)
    w = _wild(e, np.random.default_rng(2))
    assert np.allclose(np.abs(w), np.abs(e))
    assert 0.4 < (np.sign(w) == np.sign(e)).mean() < 0.6


def test_gaussian_default_unchanged():
    """eps=None must draw the same Gaussian errors as before the wild option existed."""
    rng = np.random.default_rng(3)
    T = 200
    X = np.column_stack([np.ones(T), rng.normal(size=T), np.zeros(T)])
    theta, s2, y0 = np.array([0.1, 0.5, 0.4]), 0.3, np.zeros((T, 1))
    y_def, _ = _simulate_arx(theta, s2, X, [2], [1], y0, np.random.default_rng(7))
    eps = np.random.default_rng(7).normal(0, np.sqrt(s2), T)
    y_eps, _ = _simulate_arx(theta, s2, X, [2], [1], y0, np.random.default_rng(99), eps)
    assert np.allclose(y_def, y_eps)


def test_common_slope_round_trip():
    d = _toy_design()
    d0 = common_slope(d)
    assert d0.names_s == ["const"] and d0.names_c[0] == "dG" and d0.slope == "const"
    d1 = switching_slope(d0, "dG")
    assert d1.names_s == d.names_s and d1.names_c == d.names_c and d1.slope == "dG"
    assert np.array_equal(d1.Xs, d.Xs) and np.array_equal(d1.Xc, d.Xc)


def test_h1_start_has_h0_likelihood():
    """H1 started at the H0 estimates (common slope in every regime) has exactly the H0 likelihood."""
    d = _toy_design()
    d0 = common_slope(d)
    p0 = Params(b=np.array([[0.1], [0.4]]), c=np.array([0.6, 0.3, 0.1]), sigma2=np.array([0.2, 0.5]),
                P=np.array([[0.9, 0.2], [0.1, 0.8]]))
    l0 = MSARX(d0, k=2, switching_variance=True).loglike(p0)
    l1 = MSARX(d, k=2, switching_variance=True).loglike(h1_start(p0, d0, "dG"))
    assert l1 == pytest.approx(l0, abs=1e-8)
    back = h0_start(h1_start(p0, d0, "dG"), d)
    assert np.allclose(back.b, p0.b) and np.allclose(back.c, p0.c)


def test_t_draws_unit_variance():
    x = _t_draws(np.random.default_rng(4), 400_000, 5.0)
    assert x.var() == pytest.approx(1.0, rel=0.05)


def test_slope_boot_t_smoke():
    """The Student-t bootstrap runs end to end on a toy design and reports its settings."""
    d = _toy_design()
    d0 = common_slope(d)
    p0 = Params(b=np.array([[0.1], [0.4]]), c=np.array([0.6, 0.3, 0.1]), sigma2=np.array([0.2, 0.5]),
                P=np.array([[0.9, 0.2], [0.1, 0.8]]))
    nu = t_dof(d0, 2, p0)
    assert nu >= 2.5
    kw = dict(n_starts=1, short_iter=5, n_best=1, em_iter=10, n_jobs=1)
    b = slope_given_variance_boot(d, 2, (0.3, 0.9), p0, h1_start(p0, d0, "dG"), N=2, n_jobs=1, fit_kw=kw, nu=nu)
    assert b["N"] == 2 and b["errors"] == "t" and b["nu"] == nu and min(b["LR_sim"]) >= 0


def test_slope_wald_two_regimes():
    """k = 2: the restriction-matrix Wald equals (b1 - b0)^2 / var(b1 - b0)."""
    V = np.array([[4e-6, 1e-6], [1e-6, 9e-6]])
    smoothed = pd.DataFrame({0: [0.3, 0.6], 1: [0.7, 0.4]})
    h1 = {"k": 2, "mef": [0.55, 0.61], "mef_cov": V, "llf": -100.0, "sigma2": [0.2, 0.3],
          "smoothed": smoothed, "duration": [5.0, 6.0]}
    h0 = {"llf": -110.0, "sigma2": [0.2, 0.3]}
    r = slope_test_stats(h0, h1)
    assert r["Wald"] == pytest.approx(0.06 ** 2 / (4e-6 + 9e-6 - 2e-6))
    assert r["LR"] == pytest.approx(20.0) and r["df"] == 1
    assert r["gap"] == pytest.approx(0.06) and r["gap_se"] == pytest.approx(np.sqrt(11e-6))
