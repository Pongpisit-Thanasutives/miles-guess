"""Tune independent Gaussian ensembles on saved train/validation station splits."""
import json
import math
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from . import tuning
from .ensemble_metrics import score_predictions, score_training_predictions
from .nn_data import Preprocessor, load_split, validate_disjoint_stations
from .nn_training import fit_ensemble, member_seeds
from .seeds import _seed

_SCORES = (*tuning.SCORES, "coverage", "mean_width", "n_obs")
_OBJECTIVE = "validation Gaussian mixture NLL"
_SHARED = ("model_name", "feature_option", "split_sha256", "preprocessor_sha256",
           "member_seeds", "interval_level", "pit_bins")


def default_search_space(model_name):
    """Notebook-editable backbone and learning-rate choices; no penalty terms."""
    return {k: v for k, v in tuning.default_search_space(model_name).items()
            if k not in ("evidential_weight", "lambda_sim")}


def _code_hashes():
    files = ("ensemble.py", "ensemble_metrics.py", "ensemble_tuning.py", "seeds.py")
    return {**tuning._code_hashes(), **{f: tuning._digest(Path(__file__).with_name(f)) for f in files}}


def _make_objective(prep, train, val, manifest):
    # Import here so the evaluation workflow can load best.json independently.
    from .ensemble import predict_ensemble

    def objective(trial):
        model, lr = tuning.suggest_parameters(trial, prep.model_name, **manifest["search_space"])
        fit = dict(manifest["fixed_fit"], lr=lr)
        trial.set_user_attr("model_kwargs", model)
        trial.set_user_attr("fit_kwargs", fit)
        # Each member minimizes its own Gaussian NLL. Only after fitting all
        # members do we rank the hyperparameters by the mixture's predictive NLL.
        models, histories = fit_ensemble(prep, train, val, model_kwargs=model, **fit)
        trial.set_user_attr("best_epochs", [h.best_epoch for h in histories])
        for split, prefix, score in ((train, "train_", score_training_predictions),
                                     (val, "", score_predictions)):
            frame = predict_ensemble(models, split, batch_size=fit["batch_size"], device=fit["device"])
            scores = score(frame, interval_level=manifest["interval_level"], pit_bins=manifest["pit_bins"])
            for key, value in scores.items():
                if not math.isfinite(value) and key != "r2":
                    raise FloatingPointError(f"Non-finite {split.role} {key}.")
                # R² is undefined for a constant target, including a single observation.
                trial.set_user_attr(prefix + key, value if math.isfinite(value) else None)
        return trial.user_attrs["nll"]

    return objective


def _save_history(study, root, manifest):
    rows = []
    for trial in study.get_trials(deepcopy=False):
        attrs = trial.user_attrs
        rows.append({
            "trial": trial.number, "state": trial.state.name, "best_epochs": attrs.get("best_epochs"),
            "n_members": len(manifest["member_seeds"]), "interval_level": manifest["interval_level"],
            "pit_bins": manifest["pit_bins"],
            **{p + k: attrs.get(p + k) for p in ("", "train_") for k in _SCORES},
            **trial.params, **attrs.get("model_kwargs", {}), "lr": attrs.get("fit_kwargs", {}).get("lr"),
        })
    tmp = root / "trials.tmp"
    table = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["trial", "state"])
    table.to_csv(tmp, index=False)
    tmp.replace(root / "trials.csv")
    if not any(row["state"] == "COMPLETE" for row in rows):
        return
    best = study.best_trial
    attrs = best.user_attrs
    record = {key: manifest[key] for key in _SHARED}
    record.update(manifest_sha256=study.user_attrs["manifest_sha256"], best_trial=best.number,
                  model_kwargs=attrs["model_kwargs"], fit_kwargs=attrs["fit_kwargs"],
                  best_epochs=attrs["best_epochs"], training_scores={k: attrs["train_" + k] for k in _SCORES},
                  validation_scores={k: attrs[k] for k in _SCORES})
    tuning._save_json(root / "best.json", record)


def load_best(run_dir, *, model_name, feature_option, split_dir):
    """Validate an exported selection for refitting without requiring Optuna."""
    root = Path(run_dir)
    path = root / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    best = json.loads((root / "best.json").read_text(encoding="utf-8"))
    if (manifest.get("objective") != _OBJECTIVE or best["manifest_sha256"] != tuning._digest(path)
            or any(best[k] != manifest[k] for k in _SHARED)
            or any(best["fit_kwargs"][k] != v for k, v in manifest["fixed_fit"].items())):
        raise ValueError("Best settings do not match the ensemble study manifest.")
    if manifest["code_sha256"] != _code_hashes() or manifest["versions"] != tuning._versions():
        raise ValueError("Training code or core package versions changed since tuning.")
    if (best["model_name"], best["feature_option"]) != (model_name, feature_option):
        raise ValueError("Best settings belong to a different model or feature option.")
    if best["split_sha256"] != tuning._split_hashes(split_dir):
        raise ValueError("train.csv or val.csv has changed since tuning.")
    if best["preprocessor_sha256"] != tuning._digest(root / "preprocessor.json"):
        raise ValueError("The saved preprocessor no longer matches this study.")
    return best


def run_study(split_dir, run_dir, *, model_name, feature_option="at-bb-aod", n_members=5,
              seed=88, n_trials=25, epochs=100, patience=10, batch_size=64, search_space=None,
              interval_level=0.90, pit_bins=10, device="cpu"):
    """Run or resume a single-worker study. n_trials is the *total* completed count.

    Each trial reuses the same preprocessed data and member seeds. Use a new
    directory if changing the split, member count, search space or fit settings.
    Test data are never read. The training scores include filled training labels.
    """
    import optuna

    if any(type(n) is not int or n < 1 for n in (n_trials, epochs, patience, batch_size)):
        raise ValueError("Trial count, epochs, patience and batch_size must be positive integers.")
    if not 0 < interval_level < 1 or type(pit_bins) is not int or pit_bins < 2:
        raise ValueError("Require 0 < interval_level < 1 and an integer pit_bins >= 2.")
    seed = _seed(seed)
    seeds = list(member_seeds(seed, n_members))
    allowed = default_search_space(model_name)
    unsupported = set(search_space or {}) - allowed.keys()
    if unsupported:
        raise ValueError(f"Unsupported ensemble search parameters: {sorted(unsupported)}")
    resolved = tuning._resolve_search_space(model_name, search_space)
    space = {k: resolved[k] for k in allowed}
    tuning._print_search_space(model_name, space, use_cosine_similarity=False)
    print(f"Minimize {_OBJECTIVE} | member seeds: {seeds}", flush=True)

    tr, vl = load_split(split_dir, "train"), load_split(split_dir, "val")
    validate_disjoint_stations(tr, vl)
    if "pm25" not in vl or not vl.pm25.notna().any():
        raise ValueError("Validation requires observed pm25.")
    fixed_fit = {"n_members": len(seeds), "seed": seed, "epochs": epochs, "patience": patience,
                 "batch_size": batch_size, "device": str(device)}
    manifest = {
        "model_name": model_name, "feature_option": feature_option, "member_seeds": seeds,
        "split_sha256": tuning._split_hashes(split_dir), "fixed_fit": fixed_fit,
        "interval_level": interval_level, "pit_bins": pit_bins, "objective": _OBJECTIVE,
        "search_space": space, "sampler": "RandomSampler", "versions": tuning._versions(),
        "optuna_version": version("optuna"), "code_sha256": _code_hashes(),
    }
    root = Path(run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / "manifest.json"
    scaler = root / "preprocessor.json"
    if path.exists():
        manifest["preprocessor_sha256"] = tuning._digest(scaler)
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Incompatible study or scaler. Use the original setup or a new directory.")
        prep = Preprocessor.load(scaler)
    else:
        if any(root.iterdir()):
            raise ValueError("No manifest in this nonempty directory. Choose an empty directory.")
        prep = Preprocessor.fit(tr, model_name, feature_option)
        tmp = scaler.with_suffix(".tmp")
        prep.save(tmp)
        tmp.replace(scaler)
        manifest["preprocessor_sha256"] = tuning._digest(scaler)
        tuning._save_json(path, manifest)
    train, val = prep.transform(tr, split="train"), prep.transform(vl, split="val")

    history = root / "study.sqlite3"
    db = "sqlite:///" + history.as_posix()
    name = f"{model_name}/{feature_option}/ensemble"
    if history.exists():
        study = optuna.load_study(study_name=name, storage=db, sampler=optuna.samplers.RandomSampler(seed=seed))
        if study.direction.name != "MINIMIZE" or study.user_attrs.get("manifest_sha256") != tuning._digest(path):
            raise ValueError("SQLite study does not match the ensemble manifest.")
    else:
        if (root / "trials.csv").exists() or (root / "best.json").exists():
            raise FileNotFoundError("Restore study.sqlite3 to resume this study.")
        study = optuna.create_study(study_name=name, storage=db, direction="minimize")
        study.set_user_attr("manifest_sha256", tuning._digest(path))

    trials = study.get_trials(deepcopy=False)
    completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in trials)
    if completed > n_trials:
        raise ValueError(f"{completed} trials already completed; requested only {n_trials}.")
    if trials:
        _save_history(study, root, manifest)
    objective = _make_objective(prep, train, val, manifest)
    for _ in range(n_trials - completed):
        # Index the sampler by trial number to resume without repeating candidates.
        number = len(study.get_trials(deepcopy=False))
        study.sampler = optuna.samplers.RandomSampler(seed=(seed + number) % (2**32))
        try:
            study.optimize(objective, n_trials=1, n_jobs=1)
        finally:
            _save_history(study, root, manifest)
        last, best = study.get_trials(deepcopy=False)[-1], study.best_trial
        print(f"Trial #{last.number}: validation mixture NLL = {last.value:.5g} | "
              f"best #{best.number}: {best.value:.5g}", flush=True)
    return study
