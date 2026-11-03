"""Simulation checks for the MSI-ARX estimator: gradient, recovery (constant TP and TVTP), RCM."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from mef.msarx import MSARX, Design, Params


def simulate(T=4000, tvtp=False, seed=0):
    rng = np.random.default_rng(seed)
    G = 5 + np.cumsum(rng.normal(0, 0.05, T)) + np.sin(np.arange(T) * 2 * np.pi / 24)
    x = rng.normal(size=T)
    z = np.repeat(rng.normal(size=T // 24 + 1), 24)[:T]
    b = np.array([[1.0, 0.45], [-1.5, 0.95]])           # [const, G] by regime
    c = np.array([0.3])
    P = np.array([[0.97, 0.05], [0.03, 0.95]])
    tv = np.array([[3.0, 1.0], [2.5, -1.0]])
    s, y = 0, np.empty(T)
    for t in range(T):
        stay = expit(tv[s, 0] + tv[s, 1] * z[t]) if tvtp else P[s, s]
        if t and rng.random() > stay:
            s = 1 - s
        y[t] = b[s, 0] + b[s, 1] * G[t] + c[0] * x[t] + rng.normal(0, 0.2)
    d = Design(y=y, Xs=np.column_stack([np.ones(T), G]), Xc=x[:, None], names_s=["const", "G"],
               names_c=["x"], index=pd.RangeIndex(T), z=z if tvtp else None)
    truth = Params(b, c, np.full(2, 0.04), P=None if tvtp else P, tv=tv if tvtp else None)
    return d, truth


@pytest.mark.parametrize("tvtp", [False, True])
def test_gradient_matches_numerical(tvtp):
    d, truth = simulate(T=1500, tvtp=tvtp)
    m = MSARX(d, tvtp=tvtp)
    v = m.pack(truth) + 0.01
    g = m.scores(m.unpack(v)).sum(0)
    num = np.array([(m.loglike(m.unpack(v + h)) - m.loglike(m.unpack(v - h))) / 2e-6
                    for h in np.eye(len(v)) * 1e-6])
    # the ergodic initial distribution is held fixed in the analytic gradient: O(1) on llf ~ -T
    assert np.allclose(g, num, rtol=1e-3, atol=0.5), np.c_[g, num]


@pytest.mark.parametrize("tvtp", [False, True])
def test_recovery(tvtp):
    d, truth = simulate(T=6000, tvtp=tvtp, seed=3)
    r = MSARX(d, tvtp=tvtp).fit(bounds=(0.4, 1.0), n_starts=8, n_best=2, em_iter=200, n_jobs=1,
                                verbose=False)
    assert np.allclose(r.mef, [0.45, 0.95], atol=0.03)
    se = r.mef_se()
    assert np.all((se > 0) & (se < 0.05))
    if tvtp:
        assert np.allclose(r.params.tv, truth.tv, atol=0.6)
    else:
        assert np.allclose(np.diag(r.params.P), np.diag(truth.P), atol=0.02)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_rcm_normalisation(k):
    """RCM (Ang & Bekaert 2002) is 100 for uniform probabilities and 0 for certain ones, for any k."""
    from mef.msarx import MSARXResults

    class R:
        pass

    r = R()
    r.k = k
    r.smoothed = pd.DataFrame(np.full((10, k), 1.0 / k))
    assert np.isclose(MSARXResults.rcm(r), 100.0)
    r.smoothed = pd.DataFrame(np.eye(k)[np.arange(10) % k])
    assert np.isclose(MSARXResults.rcm(r), 0.0)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_rmm_scale(k):
    """RMM is 100 for uniform probabilities and 0 for certain ones, and equals the scaled expected error."""
    from mef.msarx import MSARXResults

    class R:
        pass

    r = R()
    r.k = k
    r.smoothed = pd.DataFrame(np.full((10, k), 1.0 / k))
    assert np.isclose(MSARXResults.rmm(r), 100.0)
    r.smoothed = pd.DataFrame(np.eye(k)[np.arange(10) % k])
    assert np.isclose(MSARXResults.rmm(r), 0.0)
    if k == 2:      # hours at 0.8 / 0.2: 20% expected error, RMM = 40 (RCM = 64)
        r.smoothed = pd.DataFrame(np.tile([0.8, 0.2], (10, 1)))
        assert np.isclose(MSARXResults.rmm(r), 40.0) and np.isclose(MSARXResults.rcm(r), 64.0)


def test_gradient_two_tvtp_drivers():
    """TVTP with two drivers (fuel-price ratio and a post-date indicator): analytic = numerical gradient."""
    d, truth = simulate(T=1500, tvtp=True)
    step = (np.arange(len(d.y)) > 900).astype(float)
    d.z = np.column_stack([d.z, step])
    m = MSARX(d, tvtp=True)
    p = truth.copy()
    p.tv = np.column_stack([truth.tv, [0.3, -0.2]])
    v = m.pack(p) + 0.01
    g = m.scores(m.unpack(v)).sum(0)
    num = np.array([(m.loglike(m.unpack(v + h)) - m.loglike(m.unpack(v - h))) / 2e-6
                    for h in np.eye(len(v)) * 1e-6])
    assert len(m.param_names()) == len(v)
    assert np.allclose(g, num, rtol=1e-3, atol=0.5), np.c_[g, num]


def test_slope_start_with_common_intercept():
    """With the constant in the common block, random slope starts set only the slopes."""
    d, _ = simulate(T=1000)
    dc = Design(y=d.y, Xs=d.Xs[:, 1:], Xc=np.column_stack([d.Xs[:, 0], d.Xc]), names_s=["G"],
                names_c=["const", "x"], index=d.index)
    m = MSARX(dc)
    p = m.start_from_ols(np.random.default_rng(1), (0.4, 1.0), "slopes")
    assert np.all(np.diff(p.b[:, 0]) > 0) and np.all((p.b[:, 0] > 0.25) & (p.b[:, 0] < 1.15))
