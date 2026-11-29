"""Daily spatial summaries, missing observations, and axes of the fitted scatter."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pm25_edl.plots import daily_station_summary, plot_daily, plot_observed_predicted


def _frame():
    return pd.DataFrame({"date": ["2024-01-03", "2024-01-01", "2024-01-01"],
                         "stcode": ["A", "B", "A"], "pred": [5., 12., 20.],
                         "pm25": [2., np.nan, 12.], "aleatoric_std": [3., 1., 3.],
                         "epistemic_std": [2., 2., 4.]})


def test_equal_station_daily_aggregation_and_missing_day():
    frame = _frame()
    daily = daily_station_summary(frame)
    assert daily.index.tolist() == list(pd.date_range("2024-01-01", periods=3, freq="D"))
    np.testing.assert_allclose(daily["pred"], [16., np.nan, 5.], equal_nan=True)
    np.testing.assert_allclose(daily["paired_pred"], [20., np.nan, 5.], equal_nan=True)
    np.testing.assert_allclose(daily["observed"], [12., np.nan, 2.], equal_nan=True)
    assert daily["n_stations"].tolist() == [2, 0, 1]
    assert daily["n_observed"].tolist() == [1, 0, 1]
    np.testing.assert_allclose(daily.iloc[0][["aleatoric_rms_sd", "epistemic_rms_sd"]],
                               np.sqrt([5., 10.]))
    with pytest.raises(ValueError, match="one forecast"):
        daily_station_summary(pd.concat([frame, frame.iloc[:1]]))
    fig = plot_daily(frame)
    assert len(fig.axes) == 3
    plt.close(fig)


def test_scatter_uses_only_observations_and_fits_prediction_on_observed():
    frame = _frame()
    fig = plot_observed_predicted(frame)
    ax = fig.axes[0]
    np.testing.assert_array_equal(ax.collections[0].get_offsets(), [[2., 5.], [12., 20.]])
    diagonal, fitted = ax.lines
    np.testing.assert_array_equal(diagonal.get_xdata(), diagonal.get_ydata())
    np.testing.assert_allclose(fitted.get_ydata(), 1.5 * fitted.get_xdata() + 2)
    assert "1.5" in ax.texts[0].get_text() and "+2" in ax.texts[0].get_text()
    assert ax.texts[0].get_position()[1] > .9
    plt.close(fig)
    fig = plot_observed_predicted(frame.assign(pm25=4.))
    assert len(fig.axes[0].lines) == 1
    assert "undefined" in fig.axes[0].texts[0].get_text()
    plt.close(fig)
    with pytest.raises(ValueError, match="No finite"):
        plot_observed_predicted(frame.assign(pm25=np.nan))
