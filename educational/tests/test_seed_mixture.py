"""Closed-form checks for pooling repeated station-days and predictive CDFs."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from pm25_edl.seed_predictions import aggregate_seed_predictions


def member(stations, gamma, nu, a, b):
    rows = pd.DataFrame(
        dict(
            stcode=stations,
            date="2025-01-01",
            region5="north",
            pm25=0.5,
            gamma=gamma,
            pred=gamma,
            nu=nu,
            alpha=a,
            beta=b,
            aleatoric_std=np.sqrt(b / (a - 1)),
            epistemic_std=np.sqrt(b / ((a - 1) * nu)),
        )
    )
    for k, f in [("bb", 0.2), ("anthro", 0.3), ("othr", 0.5)]:
        rows["s_corrected_cmaq_pm25_" + k] = gamma * f
    return rows


def test_station_day_mixture_has_correct_moments_sources_and_cdf():
    a, b = member(["X", "U"], 0.0, 1, 2, 1), member(["X", "V"], 2.0, 2, 3, 8)
    pooled = aggregate_seed_predictions({88: a, 89: b}).set_index("stcode")
    row = pooled.loc["X"]
    np.testing.assert_allclose(
        row[
            [
                "pred",
                "aleatoric_variance",
                "within_epistemic_variance",
                "between_seed_variance",
                "epistemic_variance",
                "total_variance",
            ]
        ].astype(float),
        [1, 2.5, 1.5, 1, 2.5, 5],
    )
    assert row.pit == pytest.approx((t.cdf(0.5, 4) + t.cdf(0.5, 6, loc=2, scale=2)) / 2)
    np.testing.assert_allclose(pooled.filter(like="s_corrected_").sum(axis=1), pooled.pred)
    assert pooled.n_seeds.to_dict() == {"U": 1, "V": 1, "X": 2}
    assert pooled.loc["U", "between_seed_variance"] == 0
    assert list(aggregate_seed_predictions({88: a, 89: b}, min_seeds=2).stcode) == ["X"]


@pytest.mark.parametrize("kind", ["observation", "missing", "region", "duplicate", "sources"])
def test_reject_conflicting_overlap(kind):
    a = member(["X"], 0.0, 1, 2, 1)
    b = a.copy()
    if kind == "duplicate":
        b = pd.concat([b, b])
    elif kind == "region":
        b["region5"] = "south"
    elif kind == "sources":
        b = b.drop(columns=["s_corrected_cmaq_pm25_bb"])
    else:
        b["pm25"] = np.nan if kind == "missing" else 7.0
    with pytest.raises(ValueError):
        aggregate_seed_predictions({88: a, 89: b})
