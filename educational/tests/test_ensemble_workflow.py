"""Cross-stage checks: freeze before test, paired controls and pooled CDFs."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

pytest.importorskip("optuna")
from pm25_edl import ensemble, ensemble_tuning
from pm25_edl.control_exp import load_control_settings, run_control
from pm25_edl.seed_predictions import aggregate_seed_predictions
from schema_fixture import station_fixture


def test_frozen_ensemble_and_paired_control(tmp_path):
    config = {"model_name": "TwoStageDB", "feature_option": "at-bb"}
    split, run = tmp_path / "split", tmp_path / "study"
    split.mkdir()
    for role in ("train", "val"):
        station_fixture(role).to_csv(split / f"{role}.csv", index=False)
    ensemble_tuning.run_study(split, run, seed=88, n_members=2, epochs=2, n_trials=1, **config)
    settings = load_control_settings({88: split}, {88: run}, mode="ensemble", **config)
    best = settings[88]
    record = ensemble.freeze_fit(split, run, best, seed=88)
    assert record["member_seeds"] == best["member_seeds"]
    assert record["best_epochs"] == best["best_epochs"]
    assert record == ensemble.freeze_fit(split, run, best, seed=88, refit=False)

    # No test file existed during tuning, member selection or freezing.
    test = station_fixture("test")
    test.to_csv(split / "test.csv", index=False)
    scores = ensemble.evaluate_fit(split, run, best, seed=88)
    assert scores["test"]["n_obs"] == test.pm25.notna().sum()
    assert scores["train"]["nll"] == pytest.approx(best["training_scores"]["nll"])
    pred = pd.read_csv(run / "evaluation/test_predictions.csv", float_precision="round_trip")
    np.testing.assert_array_equal(pred.filter(like="s_corrected_").sum(axis=1), pred.pred)
    observed = pred.dropna(subset=["pm25"])
    covered = observed.pm25.between(observed.lower, observed.upper)
    assert scores["test"]["coverage"] == pytest.approx(covered.mean())
    assert (pred.upper > pred.lower).all() and len(pred) == len(test)

    controls = tmp_path / "controls"
    result = run_control("B", split, controls, settings_by_seed=settings, seeds=[88],
                         reduction_fractions=[0, 0.33], progress=False, **config)
    assert result.n_train_stations.tolist() == [3, 2]
    assert result.n_obs.nunique() == 1
    assert result.iloc[0].nll == pytest.approx(scores["test"]["nll"])
    assert result.iloc[0].coverage == pytest.approx(covered.mean())
    assert result.iloc[0].member_best_epochs == record["best_epochs"]
    (run / "fit/model.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen fit"):
        ensemble.evaluate_fit(split, run, best, seed=88)


def test_pooled_ensembles_are_a_mixture_over_seeds_and_members():
    def run(offset):
        return pd.DataFrame({
            "stcode": ["s1"], "date": ["2022-05-12"], "region5": ["r"], "pm25": [3.0], "pred": [2 + offset],
            "aleatoric_std": [np.sqrt(2.5)], "epistemic_std": [1.0],
            "member_0_mean": [1 + offset], "member_0_variance": [1.0],
            "member_1_mean": [3 + offset], "member_1_variance": [4.0],
        })

    pooled = aggregate_seed_predictions({1: run(0), 2: run(4)}).iloc[0]
    means = np.array([1, 3, 5, 7])
    assert pooled.pred == pytest.approx(means.mean())
    assert pooled.epistemic_variance == pytest.approx(means.var())
    assert pooled.total_variance == pytest.approx(means.var() + 2.5)
    assert pooled.pit == pytest.approx(ndtr((3 - means) / [1, 2, 1, 2]).mean())
