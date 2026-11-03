"""Checks for the k = 3 TVTP (multinomial-logit transitions): reduction to constant transitions, gradient,
regime relabelling and recovery on simulated data."""
import numpy as np
import pandas as pd
import pytest

from mef.msarx import MSARX, Design, Params, _weighted_mlogit

B = np.array([[0.5, 0.45], [0.0, 0.70], [-0.5, 0.95]])      # [const, G] by regime
TV = np.zeros((3, 2, 2))                                     # leave logits [origin, destination, (c, d)]
TV[:, :, 0] = -3.5
TV[0, :, 1] = [-1.0, -1.0]                                   # high z: regime 0 more persistent
TV[2, :, 1] = [1.0, 1.0]                                     # high z: regime 2 less persistent


def simulate(T=4000, seed=0, tv=TV):
    rng = np.random.default_rng(seed)
    G = 5 + np.cumsum(rng.normal(0, 0.05, T)) + np.sin(np.arange(T) * 2 * np.pi / 24)
    x = rng.normal(size=T)
    z = np.repeat(rng.normal(size=T // 24 + 1), 24)[:T]
    s, y = 0, np.empty(T)
    for t in range(T):
        if t:
            eta = tv[s, :, 0] + tv[s, :, 1] * z[t]
            p = np.r_[1.0, np.exp(eta)] / (1 + np.exp(eta).sum())          # stay, then destinations i != s
            u = rng.random()
            if u > p[0]:
                dests = [i for i in range(3) if i != s]
                s = dests[0] if u <= p[0] + p[1] else dests[1]
        y[t] = B[s, 0] + B[s, 1] * G[t] + 0.3 * x[t] + rng.normal(0, 0.2)
    d = Design(y=y, Xs=np.column_stack([np.ones(T), G]), Xc=x[:, None], names_s=["const", "G"],
               names_c=["x"], index=pd.RangeIndex(T), z=z)
    return d, Params(B.copy(), np.array([0.3]), np.full(3, 0.04), tv=tv.copy())


def test_zero_slopes_reproduce_constant_transitions():
    d, truth = simulate(T=1500)
    P = np.array([[0.95, 0.03, 0.02], [0.03, 0.90, 0.04], [0.02, 0.07, 0.94]])
    const = Params(truth.b, truth.c, truth.sigma2, P=P)
    tv = np.zeros((3, 2, 2))
    for j in range(3):
        tv[j, :, 0] = [np.log(P[i, j] / P[j, j]) for i in range(3) if i != j]
    m3 = MSARX(d, k=3, tvtp=True)
    assert m3.loglike(Params(truth.b, truth.c, truth.sigma2, tv=tv)) == pytest.approx(
        MSARX(d, k=3).loglike(const), abs=1e-8)


def test_gradient_matches_numerical():
    d, truth = simulate(T=1500)
    m = MSARX(d, k=3, tvtp=True)
    v = m.pack(truth) + 0.01
    g = m.scores(m.unpack(v)).sum(0)
    num = np.array([(m.loglike(m.unpack(v + h)) - m.loglike(m.unpack(v - h))) / 2e-6
                    for h in np.eye(len(v)) * 1e-6])
    assert len(v) == len(m.param_names())
    # the ergodic initial distribution is held fixed in the analytic gradient: O(1) on llf ~ -T
    assert np.allclose(g, num, rtol=1e-3, atol=0.5), np.c_[g, num]


def test_relabelling_preserves_likelihood():
    d, truth = simulate(T=1500)
    m = MSARX(d, k=3, tvtp=True)
    o = np.array([2, 0, 1])
    shuffled = truth.copy()
    shuffled.b, shuffled.sigma2 = truth.b[o], truth.sigma2[o]      # shuffled regime a is true regime o[a]
    shuffled.tv = np.empty_like(truth.tv)
    for b in range(3):
        old = m.dests(o[b])
        for mm, a in enumerate(m.dests(b)):
            shuffled.tv[b, mm] = truth.tv[o[b], old.index(o[a])]
    assert m.loglike(shuffled) == pytest.approx(m.loglike(truth), abs=1e-8)
    back = m._order(shuffled)
    assert np.allclose(back.b, truth.b) and np.allclose(back.tv, truth.tv)


def test_weighted_mlogit_matches_constant_solution():
    rng = np.random.default_rng(1)
    n = 500
    Z = np.column_stack([np.ones(n), np.zeros(n)])
    W = rng.uniform(0, 1, (2, n)) * 0.1
    w0 = rng.uniform(0, 1, n)
    beta = _weighted_mlogit(Z, w0, W, np.zeros((2, 2)) + [[0.0, 0.0], [0.0, 0.0]])
    # with a constant driver the MLE is log(sum W_m / sum w0); the slope is not identified (Z[:, 1] = 0)
    assert np.allclose(beta[:, 0], np.log(W.sum(1) / w0.sum()), atol=1e-6)


def test_recovery():
    d, truth = simulate(T=20000, seed=3)
    r = MSARX(d, k=3, tvtp=True).fit(bounds=(0.4, 1.0), n_starts=8, n_best=2, em_iter=300, n_jobs=1,
                                     verbose=False)
    assert np.allclose(r.mef, B[:, 1], atol=0.03)
    d_hat = r.params.tv[:, :, 1]
    assert np.all(d_hat[0] < 0) and np.all(d_hat[2] > 0), d_hat
    assert np.allclose(d_hat, TV[:, :, 1], atol=0.6), d_hat
    dur = r.expected_duration()
    assert np.all(dur > 5) and r.ergodic_shares().sum() == pytest.approx(1.0)
