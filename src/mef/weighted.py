"""Regime-weighted regressions used by the hour-of-day and ladder scripts (17, 34).

Every estimator takes hourly weights w (a regime's smoothed probabilities, possibly multiplied by day-block
bootstrap counts) and an optional fixed-effect group g (hour-by-month cells), removed by a weighted within
transformation. All slopes are on first differences, so the intercept is absorbed by the transformation.
"""
import numpy as np


def demean(X, w, g=None):
    """Weighted within transformation of the columns of X (by group g, or around the weighted mean if g is None)."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if g is None:
        return X - np.average(X, axis=0, weights=w)
    ng = g.max() + 1
    sw = np.maximum(np.bincount(g, weights=w, minlength=ng), 1e-300)
    out = np.empty_like(X)
    for j in range(X.shape[1]):
        out[:, j] = X[:, j] - (np.bincount(g, weights=w * X[:, j], minlength=ng) / sw)[g]
    return out


def partial_out(Y, C, w):
    """Residuals of the (already demeaned) columns of Y on the controls C, by weighted least squares."""
    if C is None or C.shape[1] == 0:
        return Y
    sw = np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(C * sw, Y * sw, rcond=None)
    return Y - C @ coef


def slope(y, x, w, g=None, controls=None):
    """WLS slope of y on x (with fixed effects g and further controls)."""
    Z = demean(np.column_stack([y, x] + ([] if controls is None else [controls])), w, g)
    yx = partial_out(Z[:, :2], Z[:, 2:], w)
    return float(np.sum(w * yx[:, 0] * yx[:, 1]) / np.sum(w * yx[:, 1] ** 2))
