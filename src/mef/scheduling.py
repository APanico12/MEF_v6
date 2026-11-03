"""Regime transitions, predicted probabilities and posterior draws of the regime path from a saved fit (scripts 14, 25).

Transition convention as in msarx.MSARX.transition: P[i, j, t] = P(S_t = i | S_{t-1} = j).
"""
import numpy as np


def transitions(fit, T):
    """(2, 2, T) transition matrices of a saved two-regime fit (TVTP with one driver, or constant)."""
    if fit["tvtp"]:
        z = np.asarray(fit["z"], float)
        tv = np.asarray(fit["tv"], float)
        stay = 1 / (1 + np.exp(-(tv[:, :1] + tv[:, 1:2] * z[None, :])))
        P = np.empty((2, 2, T))
        P[0, 0], P[1, 0], P[1, 1], P[0, 1] = stay[0], 1 - stay[0], stay[1], 1 - stay[1]
        return P
    return np.repeat(np.asarray(fit["P"], float)[:, :, None], T, axis=2)


def predicted(filt, P):
    """One-step predicted probabilities xi_t|t-1 from the filtered ones."""
    pred = np.empty_like(filt)
    pred[0] = filt[0]
    pred[1:] = np.einsum("ijt,tj->ti", P[:, :, 1:], filt[:-1])
    return pred


def ffbs(filt, P, M, rng):
    """M posterior draws (T, M) of the regime path: forward filtering, backward sampling, parameters fixed."""
    T = len(filt)
    S = np.empty((T, M), dtype=np.int8)
    S[-1] = rng.random(M) < filt[-1, 1]
    u = rng.random((T, M))
    for t in range(T - 2, -1, -1):
        nxt = S[t + 1]
        a1 = filt[t, 1] * P[nxt, 1, t + 1]
        a0 = filt[t, 0] * P[nxt, 0, t + 1]
        S[t] = u[t] < a1 / (a0 + a1)
    return S
