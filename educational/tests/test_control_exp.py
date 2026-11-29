"""Matched-intervention tests; uncertainty monotonicity is not a software invariant."""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
from pm25_edl.control_exp import (nested_training_stations, noisy_targets, plot_control,
                                 run_controls)
from schema_fixture import station_fixture, write_fixture


def test_noise_scales_one_seeded_innovation_and_changes_only_filled_target():
    train = station_fixture("train").assign(pm25=999.)
    original = train.copy()
    base = noisy_targets(train, 0., 3)
    low = noisy_targets(train, 2., 3)
    high = noisy_targets(train.sample(frac=1, random_state=77), 4., 3).reindex(train.index)
    pd.testing.assert_frame_equal(base, train)
    pd.testing.assert_frame_equal(original, train)
    pd.testing.assert_frame_equal(low.drop(columns="pm25_filled"), train.drop(columns="pm25_filled"))
    np.testing.assert_allclose(2*(low.pm25_filled - base.pm25_filled), high.pm25_filled - base.pm25_filled)
    assert not np.allclose(low.pm25_filled, noisy_targets(train, 2., 4).pm25_filled)
    with pytest.raises(ValueError, match="nonnegative"):
        noisy_targets(train, -1., 3)


def test_nested_reduction_includes_all_dates_and_preserves_feasible_region_counts():
    counts = [1, 12, 21, 31]
    train = pd.DataFrame([(f"s{r}_{i}", str(r)) for r, n in enumerate(counts) for i in range(n)
                          for _ in range(2)], columns=["stcode", "region5"])
    fractions = [.8, .6, .5, .25, .1, .02, 0.]
    selections = nested_training_stations(train, fractions, 83)
    assert selections == nested_training_stations(train.sample(frac=1, random_state=99), fractions, 83)
    assert selections != nested_training_stations(train, fractions, 84)
    previous = set(train.stcode)
    for f, retained in selections.items():
        assert retained <= previous and "s0_0" in retained
        remaining = train.loc[train.stcode.isin(retained)].groupby("region5").stcode.nunique()
        assert len(remaining) == 4 and (remaining >= 1).all()
        if f in [.25, .5, .6, .8]:
            assert len(previous) > len(retained)
            assert len(retained) == sum(counts) - round(sum(counts) * f)
            np.testing.assert_allclose(remaining.iloc[1:], np.array(counts[1:])*(len(retained)-1)/sum(counts[1:]),
                                       atol=1)
        previous = retained
    singleton_only = train.drop_duplicates("region5")
    with pytest.raises(ValueError, match="impossible"):
        nested_training_stations(singleton_only, [.5], 85)
    with pytest.raises(ValueError, match="reduction"):
        nested_training_stations(train, [1], 85)


def test_control_runs_train_only_scalers_station_rosters_observed_scores_and_artifacts(tmp_path):
    splits = write_fixture(tmp_path/"splits")
    raw = station_fixture("train").rename(columns={"pm25_filled": "pm25"})
    raw.loc[raw.index[::4], "pm25"] = np.nan
    imputer_calls = []
    def impute(retained):
        assert "pm25_filled" not in retained
        imputer_calls.append(set(retained.stcode))
        return retained.assign(pm25_filled=retained.pm25.fillna(retained.pm25.mean()))

    experiment = tmp_path / "controls"
    summary = run_controls(splits, experiment, model_name="TwoStageMLP", heldout_region="region1",
                           noise_levels=[2.], reduction_fractions=[.5], seeds=(8, 9),
                           fit_kwargs=dict(epochs=1), train_observations=raw, train_imputer=impute)
    assert len(summary) == 12 and len(imputer_calls) == 6
    assert all(s <= set(raw.stcode) for s in imputer_calls)
    import matplotlib.pyplot as plt
    for exp in "ABC":
        fig = plot_control(summary, exp)
        assert len(fig.axes) == 2 and all(len(ax.lines) == 2 for ax in fig.axes)
        fig.canvas.draw()
        plt.close(fig)
    for seed, rows in summary.groupby("seed"):
        assert len(rows[rows.experiment == "A"]) == 2
        b = rows[rows.experiment == "B"].sort_values("requested_reduction")
        assert list(b.n_train_stations) == [3, 2]
        for col in ["n_test_rows", "n_obs"]:
            assert rows[rows.experiment.isin(["A", "B"])][col].nunique() == 1
        c = rows[rows.experiment == "C"].set_index("condition")
        assert c.train_contrast.all() and c.n_removed_train_stations.eq(1).all()
        full, held = [experiment/d for d in c.directory]
        rosters = pd.read_csv(held/"stations.csv")
        assert set(rosters[rosters.split != "test"].region5) == {"region0"}
        assert set(rosters[rosters.split == "test"].region5) == {"region1"}
        assert tuple(len(s) for s in imputer_calls) == (3, 2, 2, 3, 2, 2)
        assert set(rosters.loc[rosters.split == "train", "stcode"]) in imputer_calls
        scalar = json.loads((held/"preprocessor.json").read_text())
        selector = raw.region5 != "region1"
        assert scalar["target_mean"] == pytest.approx(raw.loc[selector, "pm25"].mean())
        preds = pd.read_csv(held/"predictions.csv", float_precision="round_trip")
        ref = pd.read_csv(full/"predictions.csv", float_precision="round_trip")
        pd.testing.assert_frame_equal(ref[["date","stcode","pm25"]], preds[["date","stcode","pm25"]])
        assert np.isfinite(preds.pm25).sum() == c.loc["region excluded", "n_obs"]
        np.testing.assert_allclose(preds.aleatoric_variance, preds.beta/(preds.alpha-1))
        np.testing.assert_allclose(preds.epistemic_variance, preds.aleatoric_variance/preds.nu)
        np.testing.assert_allclose(preds.pred, preds.filter(like="s_corrected_").sum(axis=1))


def test_missing_regional_test_stations_fail_before_fitting(tmp_path):
    with pytest.raises(ValueError, match="test set with stations"):
        run_controls(write_fixture(tmp_path/"data"), tmp_path/"controls", heldout_region="not-here")
