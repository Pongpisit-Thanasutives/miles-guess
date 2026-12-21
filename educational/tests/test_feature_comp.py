"""Check paired station experiments and both routes to a frozen mapping fit."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("optuna")
from pm25_edl import ensemble, ensemble_tuning, final_eval, multi_obs_tuning, tuning
from pm25_edl.checkpoints import load_comparison_fit, load_final_fit
from pm25_edl.feature_comp import check_tuning_parity, run_comparison
from pm25_edl.nn_data import Preprocessor, load_split
from pm25_edl.seeds import run_for_seed
from schema_fixture import write_fixture


@pytest.mark.parametrize("mode,tuner", [
    ("single", tuning), ("multi", multi_obs_tuning), ("ensemble", ensemble_tuning),
])
def test_fixed_pair_and_frozen_fits(tmp_path, mode, tuner):
    split = write_fixture(tmp_path / "data")
    run, out = tmp_path / "study", tmp_path / "paired"
    context = dict(model_name="DB", feature_option="baseline")
    options = {"n_members": 2} if mode == "ensemble" else {}
    tuner.run_study(split, run, n_trials=1, epochs=1, **context, **options)
    if mode == "multi":
        best = tuner.save_selection(run, selection="balanced", split_dir=split, **context)
    else:
        best = tuner.load_best(run, split_dir=split, **context)
    workflow = ensemble if mode == "ensemble" else final_eval
    workflow.freeze_fit(split, run, best, seed=88)
    original = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    scores, differences = run_comparison({88: split}, {88: run}, out, mode=mode, progress=False)
    assert original == {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    reference, _, _ = load_final_fit(split, run, seed=88, mode=mode, **context)

    test = pd.read_csv(split / "test.csv")
    observed = test.pm25.notna()
    result = scores[scores.split == "test"].set_index("feature_option")
    for feature, width in (("baseline", 5), ("at-bb", 7)):
        folder = out / "seed_88" / "fixed" / feature
        models, prep, cfg = load_comparison_fit(folder)
        assert cfg["source"] == best and cfg["feature_option"] == feature
        assert cfg["model_kwargs"] == best["model_kwargs"] and cfg["fit_kwargs"] == best["fit_kwargs"]
        assert prep == Preprocessor.fit(load_split(split, "train"), "DB", feature)
        assert prep.model_kwargs["n_features"] == width
        assert len(models) == len(reference) and all(not m.training for m in models)
        if feature == "baseline":
            for actual, expected in zip(models, reference):
                torch.testing.assert_close(actual.state_dict(), expected.state_dict())
        pred = pd.read_csv(folder / "evaluation" / "test_predictions.csv")
        keys = ["stcode", "date", "pm25"]
        pd.testing.assert_frame_equal(pred[keys], test[keys])
        assert np.isfinite(pred.pred).all() and result.loc[feature, "n_obs"] == observed.sum()
        np.testing.assert_allclose(pred.total_variance, pred.aleatoric_variance + pred.epistemic_variance)
        assert result.loc[feature, "mean_total_variance"] == pytest.approx(pred.total_variance[observed].mean())
    delta = differences.set_index("split").loc["test"]
    assert delta.rmse == pytest.approx(result.loc["at-bb", "rmse"] - result.loc["baseline", "rmse"])

    with pytest.raises(FileExistsError):
        run_comparison({88: split}, {88: run}, out, mode=mode)
    (folder / "fit" / "model.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen fit"):
        load_comparison_fit(folder)
    with (split / "val.csv").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError):
        run_comparison({88: split}, {88: run}, tmp_path / "other", mode=mode)


def test_only_evidence_weight_varies(tmp_path):
    split = write_fixture(tmp_path / "data")
    run, out = tmp_path / "study", tmp_path / "weights"
    tuning.run_study(split, run, model_name="DB", feature_option="baseline", n_trials=1, epochs=1)
    best = json.loads((run / "best.json").read_text())
    weights = [0., 0.02]
    _, delta = run_comparison({88: split}, {88: run}, out, evidential_weights=weights, progress=False)
    assert sorted(delta.loc[delta.split == "test", "evidence_weight"]) == weights
    for weight in weights:
        for feature in ("baseline", "at-bb"):
            _, _, cfg = load_comparison_fit(out / "seed_88" / f"weight_{weight}" / feature)
            assert cfg["source"] == best and cfg["model_kwargs"] == best["model_kwargs"]
            assert cfg["fit_kwargs"] == dict(best["fit_kwargs"], evidence_weight=weight)
    with pytest.raises(ValueError, match="only to EDL"):
        run_comparison({88: split}, {88: run}, out, mode="ensemble", evidential_weights=weights)


def test_separate_studies_require_equal_completed_budgets(tmp_path):
    split = write_fixture(tmp_path / "data")
    (split / "test.csv").unlink()  # No test data needed for the design audit.
    for feature in ("baseline", "at-bb"):
        run = run_for_seed(tmp_path, "DB", feature, 88)
        tuning.run_study(split, run, model_name="DB", feature_option=feature, n_trials=1, epochs=1)
    assert check_tuning_parity({88: split}, tmp_path).completed_trials.tolist() == [1, 1]
    tuning.run_study(split, run, model_name="DB", feature_option="at-bb", n_trials=2, epochs=1)
    with pytest.raises(ValueError, match="completed_trials"):
        check_tuning_parity({88: split}, tmp_path)
