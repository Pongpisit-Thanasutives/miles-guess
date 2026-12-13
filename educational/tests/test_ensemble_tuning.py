"""Exercise real ensemble trials and refit settings without a test file."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

pytest.importorskip("torch")
pytest.importorskip("optuna")

from pm25_edl import ensemble_tuning as tuning
from pm25_edl.ensemble import predict_ensemble
from pm25_edl.nn_data import Preprocessor, load_split
from pm25_edl.nn_training import fit_ensemble, member_seeds
from schema_fixture import station_fixture


def test_validation_mixture_and_resumable_settings(tmp_path, capsys):
    splits, run = tmp_path / "splits", tmp_path / "run"
    splits.mkdir()
    station_fixture("train").to_csv(splits / "train.csv", index=False)
    station_fixture("val").assign(pm25_filled=-999.).to_csv(splits / "val.csv", index=False)
    config = {"model_name": "TwoStageMLP", "feature_option": "at-bb"}
    settings = {**config, "seed": 22, "n_members": 2, "epochs": 1, "patience": 1, "pit_bins": 7,
                "search_space": {"h1": [16, 32], "h2": 16, "hout": 8, "lr": .001}}
    study = tuning.run_study(splits, run, n_trials=1, **settings)
    logged = capsys.readouterr().out
    assert "Final search space" in logged and "lambda_sim" not in logged and "evidential_weight" not in logged
    trial = study.best_trial
    best = tuning.load_best(run, split_dir=splits, **config)
    assert best["member_seeds"] == list(member_seeds(22, 2))
    assert best["best_epochs"] == [1, 1] and best["pit_bins"] == 7
    assert best["training_scores"]["n_obs"] == 21 and best["validation_scores"]["n_obs"] == 13

    # Refit the selected settings and compare against an independent density calculation.
    prep = Preprocessor.load(run / "preprocessor.json")
    train, val = (prep.transform(load_split(splits, role), role) for role in ("train", "val"))
    models, _ = fit_ensemble(prep, train, val, model_kwargs=best["model_kwargs"], **best["fit_kwargs"])
    frame = predict_ensemble(models, val).dropna(subset=["pm25"])
    np.testing.assert_array_equal(frame.filter(like="s_corrected_").sum(axis=1), frame.pred)
    pdf = [norm.pdf(frame.pm25, frame[f"member_{i}_mean"], np.sqrt(frame[f"member_{i}_variance"]))
           for i in range(2)]
    assert trial.value == pytest.approx(-np.log(np.mean(pdf, axis=0)).mean())

    resumed = tuning.run_study(splits, run, n_trials=2, **settings)
    assert len(resumed.trials) == 2 and resumed.trials[0].datetime_start == trial.datetime_start
    assert resumed.trials[0].user_attrs == trial.user_attrs
    table = pd.read_csv(run / "trials.csv")
    assert table.nll.min() == pytest.approx(resumed.best_value)
    assert table.train_nll.iloc[0] == pytest.approx(best["training_scores"]["nll"])
    assert json.loads((run / "best.json").read_text())["best_trial"] == resumed.best_trial.number
    with pytest.raises(ValueError, match="Incompatible"):
        tuning.run_study(splits, run, n_trials=3, **{**settings, "n_members": 3})
    resumed.set_user_attr("manifest_sha256", "wrong database")
    with pytest.raises(ValueError, match="SQLite"):
        tuning.run_study(splits, run, n_trials=3, **settings)
    (splits / "val.csv").write_text("changed")
    with pytest.raises(ValueError, match="val.csv"):
        tuning.load_best(run, split_dir=splits, **config)


@pytest.mark.parametrize("penalty", ["evidential_weight", "lambda_sim"])
def test_no_penalties_in_ensemble_search(tmp_path, penalty):
    with pytest.raises(ValueError, match=penalty):
        tuning.run_study(tmp_path, tmp_path / "run", model_name="TwoStageDB", search_space={penalty: .01})
