"""Analytic and independent numerical checks of the physical Gaussian mixture."""
import numpy as np
import pandas as pd
import pytest
from pm25_edl.ensemble_metrics import (
    combine_members,
    mixture_moments,
    predictive_interval,
    predictive_pit,
    score_predictions,
    score_training_predictions,
)
from scipy.optimize import brentq
from scipy.stats import norm


def member(mean, variance):
    return pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=4), "stcode": "01", "region5": "north",
        "pm25": [0., 13., 34., np.nan], "gamma": mean, "pred": mean, "variance": variance,
    })


def test_law_of_total_variance_population_denominator_and_stability():
    # At a large offset, E[mu**2] - E[mu]**2 can lose the entire disagreement.
    offset = 1e12
    assert mixture_moments([offset - 2, offset + 2], [1., 9.]) == (offset, 5., 4., 9.)
    means = np.array([[[1., 4.]], [[5., 4.]]])
    mean, al, ep, total = mixture_moments(means, np.ones_like(means))
    np.testing.assert_array_equal(mean, [[3., 4.]])
    np.testing.assert_array_equal(al, [[1., 1.]])
    np.testing.assert_array_equal(ep, [[4., 0.]])
    np.testing.assert_array_equal(total, [[5., 1.]])


def test_single_member_equals_normal_including_extreme_log_density():
    frame = combine_members([member(2., .25)])
    y = frame.pm25.dropna().to_numpy()
    assert (frame.epistemic_variance == 0).all() and (frame.total_std == .5).all()
    np.testing.assert_allclose(predictive_pit(frame), norm.cdf(y, 2., .5))
    lo, hi = predictive_interval(frame)
    assert len(lo) == len(hi) == len(frame)  # unobserved dates retain their forecast
    np.testing.assert_allclose(lo, norm.ppf(.05, 2., .5))
    np.testing.assert_allclose(hi, norm.ppf(.95, 2., .5))
    # One label is 64 standard deviations away; taking log(pdf) would underflow.
    assert score_predictions(frame)["nll"] == pytest.approx(-norm.logpdf(y, 2., .5).mean())


def test_asymmetric_mixture_scores_use_density_cdf_and_quantiles():
    frame = combine_members([member(4., 1.), member(20., 9.)])
    y = frame.pm25.dropna().to_numpy()

    def cdf(x):
        return (norm.cdf(x, 4., 1.) + norm.cdf(x, 20., 3.)) / 2

    lower, upper = [brentq(lambda x, p=p: cdf(x) - p, -60., 60.) for p in (.1, .9)]
    lo, hi = predictive_interval(frame, interval_level=.8)
    np.testing.assert_allclose(lo, lower, atol=1e-10, rtol=0)
    np.testing.assert_allclose(hi, upper, atol=1e-10, rtol=0)
    np.testing.assert_allclose(predictive_pit(frame), cdf(y))
    expected_density = (norm.pdf(y, 4., 1.) + norm.pdf(y, 20., 3.)) / 2
    scores = score_predictions(frame, interval_level=.8, pit_bins=2)
    assert scores["n_obs"] == 3
    assert scores["nll"] == pytest.approx(-np.log(expected_density).mean())
    assert scores["pitd"] == pytest.approx(1/6)
    assert scores["coverage"] == pytest.approx(1/3)
    assert scores["mean_width"] == pytest.approx(upper - lower)
    winkler = upper - lower + 10 * (lower + 34. - upper) / 3
    assert scores["mean_winkler"] == pytest.approx(winkler)
    assert scores["mae"] == pytest.approx(np.abs(y - 12).mean())


def test_sources_are_averaged_and_sum_exactly():
    a, b = member(10., 4.), member(15., 9.)
    for frame, parts in [(a, [1.1, 3.2, 5.7]), (b, [4.8, 2.9, 7.3])]:
        for name, contribution in zip(("bb", "anthro", "othr"), parts):
            frame["s_corrected_cmaq_pm25_" + name] = contribution
    pooled = combine_members([a, b])
    corrected = pooled.filter(like="s_corrected_")
    np.testing.assert_allclose(corrected.iloc[0], [2.95, 3.05, 6.5])
    np.testing.assert_array_equal(corrected.sum(axis=1), pooled.pred)
    np.testing.assert_array_equal(pooled.gamma, pooled.pred)
    np.testing.assert_allclose(pooled.total_variance, 6.5 + 6.25)
    with pytest.raises(ValueError, match="corrected"):
        combine_members([a, b.assign(s_corrected_cmaq_pm25_bb=2.)])


def test_training_scores_never_leak_into_evaluation():
    pooled = combine_members([member(10., 4.).assign(pm25_filled=[10., 10., np.nan, 10.])])
    assert score_training_predictions(pooled)["mae"] == 0
    assert score_predictions(pooled)["mae"] == pytest.approx(37/3)
    with pytest.raises(ValueError, match="observed"):
        score_predictions(pooled.drop(columns="pm25"))
    with pytest.raises(ValueError, match="finite"):
        predictive_pit(pooled.assign(pm25=np.nan))


def test_reject_bad_components_and_misaligned_station_days():
    a = member(2., 4.)
    for b in [a.iloc[::-1], a.assign(pm25=7.), a.assign(variance=0.), a.assign(pred=np.nan)]:
        with pytest.raises(ValueError):
            combine_members([a, b])
    with pytest.raises(ValueError):
        mixture_moments([], [])
    with pytest.raises(ValueError):
        mixture_moments([1., 2.], [[1., 1.]])
    with pytest.raises(ValueError):
        mixture_moments([1.], [-1.])
    with pytest.raises(ValueError):
        predictive_interval(combine_members([a]).drop(columns="member_0_variance"))


def test_quantile_between_widely_separated_components():
    # Five equally weighted N(0,1), N(100,1), ..., N(100,1). At the 20th
    # percentile the first component's upper tail equals four lower tails.
    frame = combine_members([member(0., 1.)] + [member(100., 1.)] * 4)
    lo, _ = predictive_interval(frame, interval_level=.60)
    expected = brentq(lambda x: norm.logsf(x) - np.log(4.) - norm.logcdf(x - 100.), 0., 100.)
    np.testing.assert_allclose(lo, expected, rtol=1e-12)
