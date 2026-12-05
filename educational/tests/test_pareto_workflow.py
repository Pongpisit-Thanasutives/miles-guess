"""Validation-only selection, configurable objective directions, and calibration."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

optuna = pytest.importorskip("optuna")
from pm25_edl import final_eval as final, multi_obs_tuning as multi, tuning
from pm25_edl.metrics import pit_deviation, score_predictions
from schema_fixture import station_fixture
from test_multi_obs_tuning import _splits, _fake_factory


def test_raw_pitd_uses_observed_student_t_probabilities():
    u = [0.125, 0.375, 0.625, 0.875]
    f = pd.DataFrame(dict(pm25=[*t.ppf(u, 4), np.nan], gamma=0.0, nu=1.0, alpha=2.0, beta=1.0))
    assert score_predictions(f, pit_bins=4)["pitd"] == 0
    assert pit_deviation([0.0, 0.0, 1.0, 1.0], bins=4) == pytest.approx(0.25)
    for bad in ([np.nan], [], [1.1]):
        with pytest.raises(ValueError):
            pit_deviation(bad)


@pytest.mark.parametrize(
    "sampler,objectives,names",
    [
        ("random", {"r2": False, "nll": True, "mean_winkler": True}, ("nll", "mean_winkler")),
        ("tpe", "pitd", ("pitd",)),
        ("random", ["pitd", "nll"], ("nll", "pitd")),
    ],
)
def test_nondefault_objectives_constant_validation_resume(tmp_path, sampler, objectives, names):
    val = station_fixture("val")
    val["pm25"] = val.pm25.where(val.pm25.isna(), 12.0)
    splits = _splits(tmp_path, val)  # No test file supplied.
    opt = dict(
        model_name="MLP",
        sampler=sampler,
        objectives=objectives,
        pit_bins=4,
        n_startup_trials=1,
        epochs=1,
        patience=1,
    )
    run = tmp_path / "run"
    first = multi.run_study(splits, run, n_trials=1, **opt)
    study = multi.run_study(splits, run, n_trials=2, **opt)
    assert study.trials[0].datetime_start == first.trials[0].datetime_start
    assert [d.name for d in study.directions] == ["MINIMIZE"] * len(names)
    assert isinstance(
        study.sampler, optuna.samplers.TPESampler if sampler == "tpe" else optuna.samplers.RandomSampler
    )
    assert study.user_attrs["objective_names"] == list(names)
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["sampler"].get("n_startup_trials") == (1 if sampler == "tpe" else None)
    table = pd.read_csv(run / "trials.csv")
    assert list(table.filter(regex="^objective_")) == ["objective_" + k for k in names]
    for tr in study.trials:
        assert tr.user_attrs["r2"] is None
        assert np.all(np.isfinite(tr.values))
        assert tr.values == [tr.user_attrs[k] for k in names]
    with pytest.raises(ValueError, match="Incompatible"):
        multi.run_study(splits, run, n_trials=2, **dict(opt, pit_bins=5))


@pytest.mark.parametrize("objectives", [[], ["nll", "nll"], {"pitd": False}, {"nll": 1}, ["unknown"]])
def test_validate_objectives(objectives):
    with pytest.raises(ValueError):
        multi.active_objectives(objectives)


@pytest.mark.parametrize(
    "rule,number", [("max_r2", 0), ("min_nll", 1), ("min_winkler", 2), ("min_pitd", 0), ("balanced", 3)]
)
def test_validation_selection_rule_with_constant_objective(rule, number):
    front = [
        dict(best_trial=i, objective_names=list(multi.OBJECTIVES), values=v)
        for i, v in enumerate(
            [[1.0, 8.0, 7.0, 0.1], [0.3, -1.0, 8.0, 0.1], [0.4, 5.0, 0.0, 0.1], [0.8, 1.0, 2.0, 0.1]]
        )
    ]
    assert multi.select_pareto(front[::-1], rule)["best_trial"] == number


def test_effective_space_printed_before_study(tmp_path, monkeypatch, capsys):
    splits = _splits(tmp_path)

    def stop(**_):
        msg = capsys.readouterr().out
        assert msg.index("Final search space") < msg.index("Validation objectives")
        info, _ = json.JSONDecoder().raw_decode(msg[msg.index("{") :])
        assert info["h2"] == [16] and info["hh1"] == [24] and info["lambda_sim"] == 0
        assert "pitd" in msg
        raise StopIteration("logged before creating study")

    monkeypatch.setattr(optuna, "create_study", stop)
    with pytest.raises(StopIteration):
        multi.run_study(
            splits,
            tmp_path / "run",
            model_name="TwoStageMLP",
            objectives=["pitd"],
            search_space={"h1": 32, "h2": [16, 64], "hh1": 24, "hh2": 16},
            use_cosine_similarity=False,
        )


def test_saved_pareto_choice_fits_reload_and_checks_front(tmp_path, monkeypatch):
    splits = _splits(tmp_path)
    run = tmp_path / "run"
    monkeypatch.setattr(
        tuning, "make_objective", _fake_factory([], vectors=[(0.8, 2.0, 5.0), (0.4, 1.0, 4.0)])
    )
    multi.run_study(splits, run, model_name="MLP", epochs=1, patience=1, seed=17, n_trials=2)
    ctx = dict(split_dir=splits, model_name="MLP", feature_option="at-bb-aod")
    default = multi.load_best(run, **ctx)
    saved = multi.save_selection(run, selection="max_r2", **ctx)
    assert default["best_trial"] == 1 and saved == multi.load_selection(run, **ctx)
    assert saved["best_trial"] == 0
    station_fixture("test").to_csv(splits / "test.csv", index=False)
    for best in (saved, default):
        final.freeze_fit(splits, run, best, seed=17)
        scores = final.evaluate_fit(splits, run, best, seed=17)
        assert scores["test"]["n_obs"] == 13
        final.freeze_fit(splits, run, best, seed=17, refit=False)
    assert final.result_directory(run, default) != final.result_directory(run, saved)
    with (run / "pareto_front.json").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="front changed"):
        multi.load_selection(run, **ctx)
