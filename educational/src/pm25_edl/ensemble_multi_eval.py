"""Refit and evaluate a selected Gaussian ensemble in its own Pareto trial directory."""
from pathlib import Path

import pandas as pd
import torch

from .checkpoints import _restore
from .ensemble import predict_ensemble
from .ensemble_metrics import predictive_interval, score_predictions, score_training_predictions
from .ensemble_multi_obs_tuning import load_best
from .final_eval import _checked_record, _digest, _selection_id, result_directory
from .nn_data import Preprocessor, load_split, validate_disjoint_stations
from .nn_training import fit_ensemble, member_seeds
from .tuning import _save_json


def freeze_fit(split_dir, run_dir, best, *, seed, refit=True):
    """Refit a verified Pareto member or check its frozen weights without opening test.csv."""
    run = Path(run_dir)
    saved = load_best(run, model_name=best["model_name"], feature_option=best["feature_option"],
                      split_dir=split_dir, trial_number=best["best_trial"])
    # Several validation rules can select the same trial. Only the rule may differ.
    saved.pop("selection_rule", None)
    if saved != {k: v for k, v in best.items() if k != "selection_rule"}:
        raise ValueError("Use the ensemble settings saved for this Pareto trial.")
    selection_id = _selection_id(run, best, seed)
    fit = result_directory(run, best) / "fit"
    options = best["fit_kwargs"]
    seeds = list(member_seeds(seed, options["n_members"]))
    if seeds != best["member_seeds"]:
        raise ValueError("Member seeds disagree with the selected ensemble.")
    if refit:
        prep = Preprocessor.load(run / "preprocessor.json")
        train, val = (load_split(split_dir, role) for role in ("train", "val"))
        validate_disjoint_stations(train, val)
        models, histories = fit_ensemble(
            prep, prep.transform(train, "train"), prep.transform(val, "val"),
            model_kwargs=best["model_kwargs"], **options,
        )
        fit.mkdir(parents=True, exist_ok=True)
        torch.save([m.state_dict() for m in models], fit / "model.pt")
        prep.save(fit / "preprocessor.json")
        rows = ((i, s, epoch, loss, nll)
                for i, (s, h) in enumerate(zip(seeds, histories))
                for epoch, (loss, nll) in enumerate(zip(h.train_loss, h.val_nll), 1))
        pd.DataFrame(rows, columns=["member", "seed", "epoch", "train_loss", "val_nll"]).to_csv(
            fit / "history.csv", index=False
        )
        _save_json(fit / "fit.json", dict(
            seed=seed, best_trial=best["best_trial"], selection_sha256=selection_id,
            member_seeds=seeds, weights_sha256=_digest(fit / "model.pt"),
            scaler_sha256=_digest(fit / "preprocessor.json"),
            best_epochs=[h.best_epoch for h in histories], best_val_nll=[h.best_val_nll for h in histories],
        ))
    record = _checked_record(run, fit, seed, selection_id)
    if record["best_trial"] != best["best_trial"] or record["member_seeds"] != seeds:
        raise ValueError("Frozen ensemble does not match this trial or member seeds.")
    return record


def load_frozen_fit(split_dir, run_dir, best, *, seed):
    """Load models, train-fitted scaler and provenance for evaluation or mapping."""
    record = freeze_fit(split_dir, run_dir, best, seed=seed, refit=False)
    fit = result_directory(run_dir, best) / "fit"
    return _restore(fit, record, dict(best, mode="ensemble_multi", fit_record=record))


def evaluate_fit(split_dir, run_dir, best, *, seed):
    """Score the frozen mixture against filled training labels and observed test labels."""
    models, prep, provenance = load_frozen_fit(split_dir, run_dir, best, seed=seed)
    frames = {role: load_split(split_dir, role) for role in ("train", "val", "test")}
    validate_disjoint_stations(*frames.values())
    output = result_directory(run_dir, best) / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    options, level = best["fit_kwargs"], best["interval_level"]
    scores = {}
    for role, scorer in (("train", score_training_predictions), ("test", score_predictions)):
        predictions = predict_ensemble(models, prep.transform(frames[role], role),
                                       batch_size=options["batch_size"], device=options["device"])
        scores[role] = scorer(predictions, interval_level=level, pit_bins=best["pit_bins"])
        predictions["lower"], predictions["upper"] = predictive_interval(predictions, interval_level=level)
        predictions.to_csv(output / f"{role}_predictions.csv", index=False)
        pd.DataFrame([scores[role]], index=[prep.model_name]).to_csv(
            output / f"{role}_scores.csv", index_label="model"
        )
    _save_json(output / "evaluation.json", dict(
        provenance["fit_record"], model=prep.model_name, feature_option=prep.feature_option,
        objective_names=best["objective_names"], directions=best["directions"],
        selection_rule=best.get("selection_rule", "Explicitly selected Pareto trial."),
        test_csv_sha256=_digest(Path(split_dir) / "test.csv"), interval_level=level,
        pit_bins=best["pit_bins"], n_obs=scores["test"]["n_obs"],
    ))
    return scores
