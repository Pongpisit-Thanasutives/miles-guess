"""Refit or reload a selected model and evaluate it independently for each seed."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .metrics import score_predictions, score_training_predictions
from .nn_data import Preprocessor, load_split, validate_disjoint_stations
from .nn_models import build_model
from .nn_training import fit_model, predict_frame, seed_everything


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _checked_record(run, fit, seed, selection_id):
    record = json.loads((fit / "fit.json").read_text(encoding="utf-8"))
    # Legacy records did not repeat the seed; their selection hash already
    # binds them to the checked seed in best.json.
    if (record.get("seed", seed) != seed or record["selection_sha256"] != selection_id
            or record["weights_sha256"] != _digest(fit / "model.pt")
            or record["scaler_sha256"] != _digest(fit / "preprocessor.json")
            or record["scaler_sha256"] != _digest(run / "preprocessor.json")):
        raise ValueError("Frozen fit does not match this seed, HPT selection or scaler; refit.")
    return record


def result_directory(run_dir, best):
    """A distinct fit/evaluation per Pareto member (legacy default checkpoints stay readable)."""
    run = Path(run_dir)
    if "objective_names" not in best:
        return run
    if "pit_bins" not in best and (run/"fit"/"fit.json").exists():
        if best["best_trial"] == json.loads((run/"best.json").read_text(encoding="utf-8"))["best_trial"]:
            return run
    return run / "pareto_trials" / f"trial_{best['best_trial']}"


def _selection_id(run, best, seed):
    if best["fit_kwargs"]["seed"] != seed:
        raise ValueError("Saved tuning seed differs from requested evaluation seed.")
    # The loader validated this selection against the model/split provenance.
    path = run / "best.json"
    if "objective_names" in best:
        record = {k:v for k,v in best.items() if k != "selection_rule"}
        if record not in json.loads((run/"pareto_front.json").read_text(encoding="utf-8"))["trials"]:
            raise ValueError("Selected settings differ from the saved Pareto front.")
        if result_directory(run,best) != run:
            return hashlib.sha256(json.dumps(record,sort_keys=True,allow_nan=False).encode()).hexdigest()
        return _digest(path)
    if best != json.loads(path.read_text(encoding="utf-8")):
        raise ValueError("Selected settings differ from the saved best.json.")
    return _digest(path)


def freeze_fit(split_dir, run_dir, best, *, seed, refit=True):
    """Fit one seed with validation early stopping, or verify its frozen checkpoint.

    Pass the validated best.json settings returned by the matching tuning
    loader. Any validated Pareto member is supported. Test files remain unopened.
    """
    run = Path(run_dir)
    fit = result_directory(run,best) / "fit"
    selection_id = _selection_id(run, best, seed)
    if refit:
        prep = Preprocessor.load(run / "preprocessor.json")
        train_df, val_df = load_split(split_dir, "train"), load_split(split_dir, "val")
        validate_disjoint_stations(train_df, val_df)
        train, val = prep.transform(train_df, split="train"), prep.transform(val_df, split="val")
        seed_everything(seed)
        model = build_model(best["model_name"], **prep.model_kwargs, **best["model_kwargs"])
        history = fit_model(model, train, val, **best["fit_kwargs"])
        fit.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), fit / "model.pt")
        prep.save(fit / "preprocessor.json")
        record = dict(seed=seed, best_trial=best["best_trial"], selection_sha256=selection_id, weights_sha256=_digest(fit / "model.pt"),
                      scaler_sha256=_digest(fit / "preprocessor.json"), best_epoch=history.best_epoch,
                      best_val_nll=history.best_val_nll)
        (fit / "fit.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        pd.DataFrame({"train_loss": history.train_loss, "val_nll": history.val_nll},
                     index=np.arange(1, len(history.train_loss) + 1)).rename_axis("epoch").to_csv(
                         fit / "history.csv")
    return _checked_record(run,fit,seed,selection_id)


def evaluate_fit(split_dir, run_dir, best, *, seed):
    """Reload a frozen fit, export all predictions and score each split in physical units."""
    run = Path(run_dir)
    dest = result_directory(run,best)
    fit, evaluation = dest/"fit", dest/"evaluation"
    record = _checked_record(run,fit,seed,_selection_id(run,best,seed))
    prep = Preprocessor.load(fit / "preprocessor.json")
    model = build_model(best["model_name"], **prep.model_kwargs, **best["model_kwargs"])
    model.load_state_dict(torch.load(fit / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    frames = {role: load_split(split_dir, role) for role in ("train", "val", "test")}
    validate_disjoint_stations(frames["train"], frames["val"], frames["test"])
    evaluation.mkdir(parents=True, exist_ok=True)
    scores = {}
    for role, target, scorer in (("train", "pm25_filled", score_training_predictions),
                                 ("test", "pm25", score_predictions)):
        split = prep.transform(frames[role], split=role)
        predictions = predict_frame(model, split, batch_size=best["fit_kwargs"]["batch_size"])
        metrics = scorer(predictions, interval_level=best["interval_level"], pit_bins=best.get("pit_bins",10))
        assert len(predictions) == len(frames[role])
        assert metrics["n_obs"] == np.isfinite(frames[role][target]).sum()
        if best["model_name"].startswith("TwoStage"):
            sources = ["s_corrected_cmaq_pm25_" + name for name in ("bb", "anthro", "othr")]
            np.testing.assert_array_equal(predictions[sources].to_numpy().sum(axis=1), predictions["pred"])
        predictions.to_csv(evaluation / f"{role}_predictions.csv", index=False)
        pd.DataFrame([metrics], index=[best["model_name"]]).to_csv(
            evaluation / f"{role}_scores.csv", index_label="model")
        scores[role] = metrics
    manifest = dict(record, seed=seed, model=best["model_name"], feature_option=best["feature_option"],
                    selection_rule=best.get("selection_rule","Minimum validation NLL."), pit_bins=best.get("pit_bins",10),
                    test_csv_sha256=_digest(Path(split_dir) / "test.csv"),
                    interval_level=best["interval_level"], n_obs=int(scores["test"]["n_obs"]))
    (evaluation / "evaluation.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return scores
