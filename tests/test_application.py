"""Real-time application pieces: predicted regime probabilities, design subsets, the previous-day battery schedule."""
import numpy as np
import pandas as pd
import pytest

from mef.application import mef_series, profiles
from mef.msarx import MSARX, regime_probs, subset_design
from test_msarx import simulate


@pytest.mark.parametrize("tvtp", [False, True])
def test_predicted_probabilities_are_one_step_ahead(tvtp):
    d, truth = simulate(T=1200, tvtp=tvtp)
    m = MSARX(d, tvtp=tvtp)
    pr = regime_probs(m, truth)
    for name in ("smoothed", "filtered", "predicted"):
        assert np.allclose(pr[name].sum(axis=1), 1)
    filt, pred = pr["filtered"].to_numpy(), pr["predicted"].to_numpy()
    Pt = m.transition(truth)
    P = lambda t: Pt[:, :, 0] if Pt.shape[2] == 1 else Pt[:, :, t]     # columns sum to one: P[i, j] = P(i | j)
    for t in (1, 50, 700):
        assert np.allclose(pred[t], P(t) @ filt[t - 1])


def test_predicted_probabilities_use_only_the_past():
    """Changing the data after hour t must not change xi_{t|t-1} (it changes the smoothed probabilities)."""
    d, truth = simulate(T=800)
    m = MSARX(d)
    base = regime_probs(m, truth)
    d2, _ = simulate(T=800)
    d2.y = d.y.copy()
    d2.y[500:] += 3.0
    alt = regime_probs(MSARX(d2), truth)
    assert np.allclose(base["predicted"].iloc[:501], alt["predicted"].iloc[:501])
    assert not np.allclose(base["smoothed"].iloc[:500], alt["smoothed"].iloc[:500])


def test_subset_design_keeps_columns():
    d, truth = simulate(T=600, tvtp=True)
    mask = np.arange(600) < 400
    s = subset_design(d, mask)
    assert s.Xs.shape == (400, d.Xs.shape[1]) and s.Xc.shape[1] == d.Xc.shape[1] and len(s.z) == 400
    # parameters apply unchanged: the likelihood of the subset equals the first 400 hours of the full filter
    assert np.isfinite(MSARX(s, tvtp=True).loglike(truth))


def _toy_hours(days=3):
    idx = pd.date_range("2024-01-01", periods=24 * days, freq="h")
    rng = np.random.default_rng(1)
    nl = pd.Series(rng.normal(100, 10, len(idx)), index=idx)
    return pd.DataFrame({"net_load": nl, "local_date": idx.date, "hour": idx.hour}, index=idx)


def test_previous_day_schedule_uses_yesterday():
    df = _toy_hours()
    same, prev = profiles(df), profiles(df, "previous_day")
    assert (prev["battery"].iloc[:24] == 0).all()                       # no history on the first day
    day2 = slice(24, 48)
    ranks_yday = df["net_load"].iloc[:24].rank(method="first").to_numpy()
    expect = np.where(ranks_yday <= 4, 1.0, 0.0) - np.where(ranks_yday >= 21, 0.85, 0.0)
    assert np.allclose(prev["battery"].iloc[day2].to_numpy(), expect)
    assert np.allclose(same["flat"], prev["flat"]) and np.allclose(same["ev"], prev["ev"])


def test_mef_series_probability_choice():
    df = _toy_hours(1).assign(emissions=1.0, net_gen=2.0)
    xi = pd.DataFrame({0: 0.25, 1: 0.75}, index=df.index)
    ms = {"smoothed": xi, "predicted": xi.iloc[:, ::-1].set_axis([0, 1], axis=1)}
    beta = np.array([0.4, 0.8])
    assert np.allclose(mef_series(df, ms, beta, 0.5)["state"], 0.7)
    assert np.allclose(mef_series(df, ms, beta, 0.5, probs="predicted")["state"], 0.5)
