"""Model-specific search spaces and reproducible study customization."""
import inspect
import json

import pytest

pytest.importorskip("torch")
optuna = pytest.importorskip("optuna")
from pm25_edl import multi_obs_tuning, tuning
from pm25_edl.nn_models import MODELS
from schema_fixture import write_fixture


@pytest.mark.parametrize("name", tuning.MODELS)
def test_each_architecture_parameter_is_searchable_except_threshold(name):
    defaults = tuning.default_search_space(name)
    defaults["lr"]["high"] = 9.
    assert tuning.default_search_space(name)["lr"]["high"] == .01
    study = optuna.create_study()
    trial = study.ask()
    model, lr = tuning.suggest_parameters(trial, name)
    preprocessing = {"self", "n_features", "n_static", "target_mean", "target_scale",
                     "source_mean", "source_scale"}
    assert set(model) == set(inspect.signature(MODELS[name].__init__).parameters) - preprocessing
    assert lr == trial.params["lr"]
    assert "threshold" not in trial.params
    for key in model.keys() - {"threshold"}:
        if key in trial.params:
            assert model[key] == trial.params[key]
        else:
            assert model[key] == 2 ** trial.params[key + "_exp"]
    if name.startswith("TwoStage"):
        assert model["threshold"] == 0.
        assert all(key in trial.params for key in ("hh1", "hh2", "hsk", "hdrop_rate"))


def test_custom_non_power_widths_remain_feasible_in_sqlite(tmp_path):
    study = optuna.create_study(storage=f"sqlite:///{tmp_path/'s.sqlite3'}",
                                sampler=optuna.samplers.RandomSampler(seed=3))
    for i in (0, 1, 2):
        study.enqueue_trial({"h1_index": i})
    models = []
    def objective(trial):
        model, lr = tuning.suggest_parameters(
            trial, "TwoStageMLP", h1=[15, 18, 21], h2=[9, 14, 16, 20], hout=14,
            hh1=16, hh2=32, hsk=[4, 7], threshold=.01, lr=.001)
        models.append(model)
        assert model["h1"] >= model["h2"] >= model["hout"] == 14
        assert model["hh1"] == 16 and model["hh2"] == 32
        assert model["threshold"] == .01 and lr == .001
        return float(model["h2"])
    study.optimize(objective, n_trials=8)
    assert {m["h1"] for m in models} == {15, 18, 21}


@pytest.mark.parametrize("name,settings", [
    ("DB", {"hh1": 32}), ("MLP", {"drop_rate": [0, 1.1]}),
    ("TwoStageDB", {"threshold": [0, 1]}), ("MLP", {"h1": 12, "h2": 16}),
    ("CNN1D", {"h1": [8, -2]}), ("TwoStageMLP", {"lr": {"low": 0, "high": 1, "log": True}}),
])
def test_invalid_or_inapplicable_parameters_fail_before_tuning(name, settings):
    with pytest.raises(ValueError):
        tuning.suggest_parameters(optuna.create_study().ask(), name, **settings)


@pytest.mark.parametrize("tuner", [tuning, multi_obs_tuning])
def test_tuner_uses_effective_search_space_and_rejects_changes(tmp_path, tuner):
    splits = write_fixture(tmp_path / "splits")
    run = tmp_path / "run"
    space = dict(h1=[16, 32], h2=16, hout=16, hh1=14, hh2=[8, 9], hsk=8,
                 drop_rate=.0, hdrop_rate=.0, lr=.001, threshold=.025,
                 evidential_weight=.002, lambda_sim=.04)
    args = dict(model_name="TwoStageMLP", n_trials=1, epochs=1, patience=1)
    study = tuner.run_study(splits, run, search_space=space, **args)
    trial = study.trials[0]
    model = trial.user_attrs["model_kwargs"]
    assert model["hh1"] == 14 and model["hh2"] in (8, 9) and model["threshold"] == .025
    assert trial.user_attrs["fit_kwargs"]["evidence_weight"] == .002
    assert trial.user_attrs["fit_kwargs"]["lambda_sim"] == .04
    assert json.loads((run / "manifest.json").read_text())["search_space"]["hh1"] == [14]
    previous = (run / "best.json").read_bytes()
    # Equivalent candidate ordering accepted; a different search range rejected.
    tuner.run_study(splits, run, search_space=dict(space, h1=(32, 16)), **args)
    with pytest.raises(ValueError, match="Incompatible"):
        tuner.run_study(splits, run, search_space=dict(space, hh2=[8, 16]), **args)
    assert (run / "best.json").read_bytes() == previous
