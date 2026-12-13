"""Prediction and frozen evaluation for independent Gaussian PM2.5 regressors."""
import json
from pathlib import Path

import pandas as pd
import torch

from .ensemble_metrics import (
    combine_members,
    predictive_interval,
    score_predictions,
    score_training_predictions,
)
from .final_eval import _checked_record, _digest, _selection_id
from .nn_data import Preprocessor, load_split, validate_disjoint_stations
from .nn_models import build_gaussian_model
from .nn_training import fit_ensemble, member_seeds, predict_member


def predict_ensemble(models, split, *, batch_size=64, device="cpu"):
    """Predict on the same ordered inputs, keeping only one member on the accelerator."""
    frames = []
    for model in models:
        try:
            frames.append(predict_member(model, split, batch_size=batch_size, device=device))
        finally:
            model.cpu()
    return combine_members(frames)


def _selection(split_dir, run, best, seed):
    # Local import: tuning itself uses predict_ensemble to score each trial.
    from .ensemble_tuning import load_best

    saved = load_best(run, model_name=best["model_name"], feature_option=best["feature_option"],
                      split_dir=split_dir)
    if saved != best:
        raise ValueError("Use the ensemble settings saved for this split.")
    return _selection_id(run, best, seed)


def freeze_fit(split_dir, run_dir, best, *, seed, refit=True):
    """Refit the chosen configuration or check a frozen ensemble, without reading test.csv."""
    run = Path(run_dir)
    fit = run / "fit"
    selection_id = _selection(split_dir, run, best, seed)
    if refit:
        prep = Preprocessor.load(run / "preprocessor.json")
        train, val = (load_split(split_dir, role) for role in ("train", "val"))
        validate_disjoint_stations(train, val)
        options = best["fit_kwargs"]
        models, histories = fit_ensemble(
            prep, prep.transform(train, "train"), prep.transform(val, "val"),
            model_kwargs=best["model_kwargs"], **options,
        )
        fit.mkdir(parents=True, exist_ok=True)
        torch.save([m.state_dict() for m in models], fit / "model.pt")
        prep.save(fit / "preprocessor.json")
        record = {
            "seed": seed, "best_trial": best["best_trial"], "selection_sha256": selection_id,
            "member_seeds": list(member_seeds(seed, options["n_members"])),
            "weights_sha256": _digest(fit / "model.pt"), "scaler_sha256": _digest(fit / "preprocessor.json"),
            "best_epochs": [h.best_epoch for h in histories], "best_val_nll": [h.best_val_nll for h in histories],
        }
        (fit / "fit.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
        pd.DataFrame(
            (i, s, epoch, loss, val_nll)
            for i, (s, h) in enumerate(zip(record["member_seeds"], histories))
            for epoch, (loss, val_nll) in enumerate(zip(h.train_loss, h.val_nll), 1)
        ).set_axis(["member", "seed", "epoch", "train_loss", "val_nll"], axis=1).to_csv(
            fit / "history.csv", index=False
        )
    return _checked_record(run, fit, seed, selection_id)


def evaluate_fit(split_dir, run_dir, best, *, seed):
    """Reload every member; report scores and station-day mixture predictions in physical units."""
    run = Path(run_dir)
    fit, output = run / "fit", run / "evaluation"
    record = freeze_fit(split_dir, run, best, seed=seed, refit=False)
    prep = Preprocessor.load(fit / "preprocessor.json")
    states = torch.load(fit / "model.pt", map_location="cpu", weights_only=True)
    options = best["fit_kwargs"]
    if len(states) != options["n_members"] or record["member_seeds"] != list(member_seeds(seed, len(states))):
        raise ValueError("Member count or seeds disagree with the selected ensemble.")
    models = []
    for state in states:
        model = build_gaussian_model(best["model_name"], **prep.model_kwargs, **best["model_kwargs"])
        model.load_state_dict(state)
        models.append(model.eval())
    frames = {role: load_split(split_dir, role) for role in ("train", "val", "test")}
    validate_disjoint_stations(frames["train"], frames["val"], frames["test"])
    output.mkdir(parents=True, exist_ok=True)
    scores = {}
    for role, scorer in (("train", score_training_predictions), ("test", score_predictions)):
        predictions = predict_ensemble(models, prep.transform(frames[role], role),
                                       batch_size=options["batch_size"], device=options["device"])
        scores[role] = scorer(predictions, interval_level=best["interval_level"], pit_bins=best["pit_bins"])
        predictions["lower"], predictions["upper"] = predictive_interval(
            predictions, interval_level=best["interval_level"]
        )
        predictions.to_csv(output / f"{role}_predictions.csv", index=False)
        pd.DataFrame([scores[role]], index=[best["model_name"]]).to_csv(
            output / f"{role}_scores.csv", index_label="model"
        )
    manifest = dict(record, model=best["model_name"], feature_option=best["feature_option"],
                    test_csv_sha256=_digest(Path(split_dir) / "test.csv"), interval_level=best["interval_level"],
                    pit_bins=best["pit_bins"], n_obs=scores["test"]["n_obs"])
    (output / "evaluation.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return scores
