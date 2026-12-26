"""Validation-only Pareto tuning for independent Gaussian deep ensembles.

One Optuna trial fits one complete ensemble, then scores its predictive
mixture. The original single-objective studies and their code fingerprints
remain separate. Only run_study requires Optuna.
"""
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import ensemble_tuning as single
from . import multi_obs_tuning as pareto
from . import tuning
from .nn_data import Preprocessor, load_split, validate_disjoint_stations
from .nn_training import member_seeds
from .seeds import _seed

# Share the same validation criteria, order, tie breaks and sampler policy as EDL.
OBJECTIVES = pareto.OBJECTIVES
OBJECTIVE_NAMES = pareto.OBJECTIVE_NAMES
DIRECTIONS = pareto.DIRECTIONS
active_objectives = pareto.active_objectives
select_pareto = pareto.select_pareto
default_search_space = single.default_search_space
SCORES = (*tuning.SCORES, "coverage", "mean_width")
_SHARED = (*single._SHARED, "objective_names", "directions")


def _code_hashes():
    return {**single._code_hashes(), "multi_obs_tuning.py": tuning._digest(pareto.__file__),
            Path(__file__).name: tuning._digest(__file__)}


def _search_space(model_name, overrides):
    allowed = default_search_space(model_name)
    unsupported = set(overrides or {}) - allowed.keys()
    if unsupported:
        raise ValueError(f"Unsupported ensemble search parameters: {sorted(unsupported)}")
    resolved = tuning._resolve_search_space(model_name, overrides)
    return {k: resolved[k] for k in allowed}


def make_objective(prep, train, val, manifest):
    """Use exactly the same member fits and mixture metrics as NLL-only HPT."""
    names = active_objectives(manifest["objective_names"])
    fit_and_score = single._make_objective(prep, train, val, manifest)

    def objective(trial):
        fit_and_score(trial)  # Records all training and validation scores once.
        attrs = trial.user_attrs
        values = tuple(attrs[k] for k in names)
        if any(v is None or not math.isfinite(v) for v in values):
            raise FloatingPointError(f"Non-finite active validation objective: {dict(zip(names, values))}")
        return values

    return objective


def _save_history(study, root, manifest):
    """Keep unsuccessful attempts in trials.csv, but only completed trials on the front."""
    names = manifest["objective_names"]
    front = sorted(study.best_trials, key=lambda t: t.number)
    numbers = {t.number for t in front}
    rows = []
    for trial in study.get_trials(deepcopy=False):
        attrs = trial.user_attrs
        values = trial.values or [None] * len(names)
        rows.append({
            "trial": trial.number, "state": trial.state.name, "is_pareto": trial.number in numbers,
            "best_epochs": attrs.get("best_epochs"), "n_members": len(manifest["member_seeds"]),
            "interval_level": manifest["interval_level"], "pit_bins": manifest["pit_bins"],
            **{prefix + k: attrs.get(prefix + k) for prefix in ("", "train_") for k in single._SCORES},
            **{"objective_" + k: v for k, v in zip(names, values)},
            **trial.params, **attrs.get("model_kwargs", {}), "lr": attrs.get("fit_kwargs", {}).get("lr"),
            **{"param_" + k: v for k, v in trial.params.items()},
        })
    table = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["trial", "state", "is_pareto"])
    pareto._save_csv(root / "trials.csv", table)
    pareto._save_csv(root / "pareto_front.csv", table.loc[table.is_pareto.astype(bool)])

    context = {k: manifest[k] for k in _SHARED}
    context["manifest_sha256"] = study.user_attrs["manifest_sha256"]
    records = []
    for trial in front:
        attrs = trial.user_attrs
        records.append(dict(
            **context, best_trial=trial.number, values=list(trial.values), params=trial.params,
            model_kwargs=attrs["model_kwargs"], fit_kwargs=attrs["fit_kwargs"],
            best_epochs=attrs["best_epochs"],
            training_scores={k: attrs["train_" + k] for k in single._SCORES},
            validation_scores={k: attrs[k] for k in single._SCORES},
        ))
    tuning._save_json(root / "pareto_front.json", dict(**context, trials=records))
    if records:
        tuning._save_json(root / "best.json", select_pareto(records))
    else:
        (root / "best.json").unlink(missing_ok=True)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_pareto(run_dir, *, model_name, feature_option, split_dir):
    """Validate the saved study, preprocessing, member design and Pareto scores."""
    root = Path(run_dir)
    path = root / "manifest.json"
    manifest = _read(path)
    if "objective_names" not in manifest or "member_seeds" not in manifest:
        raise ValueError("Expected a multi-objective ensemble study.")
    if manifest["code_sha256"] != _code_hashes() or manifest["versions"] != tuning._versions():
        raise ValueError("Training code or core package versions changed since tuning.")
    if (manifest["model_name"], manifest["feature_option"]) != (model_name, feature_option):
        raise ValueError("Settings belong to a different model or feature option.")
    if manifest["split_sha256"] != tuning._split_hashes(split_dir):
        raise ValueError("train.csv or val.csv has changed since tuning.")
    if manifest["preprocessor_sha256"] != tuning._digest(root / "preprocessor.json"):
        raise ValueError("The saved preprocessor no longer matches this study.")
    names = active_objectives(manifest["objective_names"])
    if list(names) != manifest["objective_names"] or [OBJECTIVES[k] for k in names] != manifest["directions"]:
        raise ValueError("Invalid objective order or directions in manifest.")
    fixed = manifest["fixed_fit"]
    if manifest["member_seeds"] != list(member_seeds(fixed["seed"], fixed["n_members"])):
        raise ValueError("Member seeds disagree with the study design.")

    exported = _read(root / "pareto_front.json")
    digest = tuning._digest(path)
    for item in (exported, *exported["trials"]):
        if item["manifest_sha256"] != digest or any(item[k] != manifest[k] for k in _SHARED):
            raise ValueError("Pareto export does not match the ensemble study manifest.")
    for item in exported["trials"]:
        if (any(item["fit_kwargs"].get(k) != v for k, v in fixed.items())
                or len(item["best_epochs"]) != fixed["n_members"]):
            raise ValueError("Pareto fit settings do not match the ensemble study.")
        values = [item["validation_scores"][k] for k in names]
        if item["values"] != values or any(v is None or not math.isfinite(v) for v in values):
            raise ValueError("Pareto values differ from the active validation scores.")
    return exported["trials"]


def load_best(run_dir, *, model_name, feature_option, split_dir, trial_number=None, selection=None):
    """Read the validation representative, an explicit Pareto trial, or a custom choice."""
    front = load_pareto(run_dir, model_name=model_name, feature_option=feature_option, split_dir=split_dir)
    default = select_pareto(front)
    if _read(Path(run_dir) / "best.json") != default:
        raise ValueError("best.json does not match the Pareto summary.")
    if trial_number is None:
        return default if selection is None else select_pareto(front, selection)
    if selection is not None:
        raise ValueError("Specify selection or trial_number, not both.")
    for item in front:
        if item["best_trial"] == trial_number:
            return dict(item, selection_rule="Explicitly selected Pareto trial.")
    raise ValueError(f"Trial {trial_number} is not in the saved Pareto front.")


def save_selection(run_dir, *, selection=None, **context):
    """Store the validation choice separately so best.json always represents the default."""
    root = Path(run_dir)
    chosen = load_best(root, selection=selection, **context)
    tuning._save_json(root / "validation_choice.json", dict(
        selection=selection, best_trial=chosen["best_trial"], manifest_sha256=chosen["manifest_sha256"],
        front_sha256=tuning._digest(root / "pareto_front.json"),
    ))
    return chosen


def load_selection(run_dir, *, selection=None, **context):
    """Use an explicit rule, the saved validation choice, or the study default."""
    root = Path(run_dir)
    path = root / "validation_choice.json"
    if selection is not None or not path.exists():
        return load_best(root, selection=selection, **context)
    saved = _read(path)
    if saved["front_sha256"] != tuning._digest(root / "pareto_front.json"):
        raise ValueError("The Pareto front changed. Select again on validation.")
    chosen = load_best(root, selection=saved["selection"], **context)
    if any(saved[k] != chosen[k] for k in ("best_trial", "manifest_sha256")):
        raise ValueError("Saved validation choice differs from the current selection.")
    return chosen


def _prepare(root, train, manifest):
    """Persist a train-only scaler, or verify an exact match on resume."""
    root.mkdir(parents=True, exist_ok=True)
    scaler, path = root / "preprocessor.json", root / "manifest.json"
    if path.exists():
        manifest["preprocessor_sha256"] = tuning._digest(scaler)
        if _read(path) != manifest:
            raise ValueError("Incompatible study or scaler. Use the original setup or a new directory.")
        return Preprocessor.load(scaler)
    if any(root.iterdir()):
        raise ValueError("No manifest in this nonempty directory. Choose an empty directory.")
    prep = Preprocessor.fit(train, manifest["model_name"], manifest["feature_option"])
    tmp = scaler.with_suffix(".tmp")
    prep.save(tmp)
    tmp.replace(scaler)
    manifest["preprocessor_sha256"] = tuning._digest(scaler)
    tuning._save_json(path, manifest)
    return prep


def _open_study(root, manifest):
    """Never resume from CSV summaries or a different study's SQLite history."""
    import optuna

    history = root / "study.sqlite3"
    directions = manifest["directions"]
    digest = tuning._digest(root / "manifest.json")
    options = dict(
        storage="sqlite:///" + history.as_posix(),
        study_name=f"{manifest['model_name']}/{manifest['feature_option']}/ensemble/multi-objective",
        sampler=pareto._make_sampler(manifest["fixed_fit"]["seed"], 0, manifest["sampler"]),
    )
    if history.exists():
        study = optuna.load_study(**options)
        if ([d.name.lower() for d in study.directions] != directions
                or study.user_attrs.get("manifest_sha256") != digest
                or study.user_attrs.get("objective_names") != manifest["objective_names"]):
            raise ValueError("SQLite study does not match this manifest or objective directions.")
    else:
        summaries = ("trials.csv", "best.json", "pareto_front.json", "pareto_front.csv", "validation_choice.json")
        if any((root / name).exists() for name in summaries):
            raise FileNotFoundError("Restore study.sqlite3 to resume this study.")
        study = optuna.create_study(directions=directions, **options)
        study.set_user_attr("manifest_sha256", digest)
        study.set_user_attr("objective_names", manifest["objective_names"])
    return study


def run_study(split_dir, run_dir, *, model_name, feature_option="at-bb-aod", n_members=5,
              seed=88, n_trials=25, epochs=100, patience=10, batch_size=64, search_space=None,
              interval_level=0.90, pit_bins=10, device="cpu", sampler="tpe", n_startup_trials=10,
              objectives=OBJECTIVE_NAMES):
    """Run or extend an ensemble study to n_trials completed trials.

    Supply objective names or a mapping of names to booleans. Only observed
    validation labels determine Pareto rank. Each member still trains and
    stops independently using Gaussian NLL. Use a separate directory per
    split, outer seed, model, input set and study design.
    """
    import optuna

    if any(type(n) is not int or n < 1 for n in (n_trials, epochs, patience, batch_size)):
        raise ValueError("Trial count, epochs, patience and batch_size must be positive integers.")
    if not 0 < interval_level < 1 or type(pit_bins) is not int or pit_bins < 2:
        raise ValueError("Require 0 < interval_level < 1 and an integer pit_bins >= 2.")
    seed = _seed(seed)
    seeds = list(member_seeds(seed, n_members))
    space = _search_space(model_name, search_space)
    names = active_objectives(objectives)
    directions = [OBJECTIVES[k] for k in names]
    settings = pareto._sampler_settings(sampler, n_startup_trials)
    tuning._print_search_space(model_name, space, use_cosine_similarity=False)
    print("Validation objectives:", dict(zip(names, directions)), "| sampler:", settings,
          "| PIT bins:", pit_bins, "| member seeds:", seeds, flush=True)

    tr, vl = load_split(split_dir, "train"), load_split(split_dir, "val")
    validate_disjoint_stations(tr, vl)
    observed = vl.loc[np.isfinite(vl["pm25"]), "pm25"]
    if observed.empty:
        raise ValueError("No observed validation targets.")
    if "r2" in names and observed.nunique() < 2:
        raise ValueError("R2 requires at least two nonconstant observed validation targets.")
    fixed = dict(n_members=len(seeds), seed=seed, epochs=epochs, patience=patience,
                 batch_size=batch_size, device=str(device))
    manifest = dict(
        model_name=model_name, feature_option=feature_option, member_seeds=seeds,
        split_sha256=tuning._split_hashes(split_dir), fixed_fit=fixed,
        interval_level=interval_level, pit_bins=pit_bins, search_space=space,
        objective="validation Gaussian mixture: " + ", ".join(names),
        objective_names=list(names), directions=directions, sampler=settings,
        versions=tuning._versions(), optuna_version=version("optuna"), code_sha256=_code_hashes(),
    )
    root = Path(run_dir).resolve()
    prep = _prepare(root, tr, manifest)
    train, val = prep.transform(tr, "train"), prep.transform(vl, "val")
    study = _open_study(root, manifest)
    trials = study.get_trials(deepcopy=False)
    completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in trials)
    if completed > n_trials:
        raise ValueError(f"{completed} trials already completed; requested only {n_trials}.")
    if trials:
        _save_history(study, root, manifest)
    objective = make_objective(prep, train, val, manifest)
    for _ in range(n_trials - completed):
        # A fresh sampler per trial uses the full SQLite history on both initial and resumed runs.
        number = len(study.get_trials(deepcopy=False))
        study.sampler = pareto._make_sampler(seed, number, settings)
        try:
            study.optimize(objective, n_trials=1, n_jobs=1)
        finally:
            _save_history(study, root, manifest)
        last = study.get_trials(deepcopy=False)[-1]
        print(f"Trial #{last.number}: validation {dict(zip(names, last.values))} | "
              f"Pareto trials: {len(study.best_trials)}", flush=True)
    return study
