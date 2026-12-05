"""Configurable validation-only Pareto search; never read test.csv.

R², Student-t NLL and mean Winkler are the default objectives. Raw PIT
deviation can also be minimized. Early stopping within each fit uses NLL.
SQLite is authoritative; study settings, CSV history and the full validation
front are exported per seed. The notebooks preserve their choice separately
from the default representative in best.json.
"""

from collections.abc import Mapping
from numbers import Integral
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import tuning as _single
from .nn_data import Preprocessor, load_split, validate_disjoint_stations

MODELS = _single.MODELS
SCORES = _single.SCORES
OBJECTIVE_NAMES = ("r2", "nll", "mean_winkler")
OBJECTIVES = {"r2": "maximize", "nll": "minimize", "mean_winkler": "minimize", "pitd": "minimize"}
DIRECTIONS = tuple(OBJECTIVES[k] for k in OBJECTIVE_NAMES)
SELECTION_RULE = "Minimum validation NLL on the Pareto front; ties by trial number."
_RULES = {
    "min_nll": ("nll", SELECTION_RULE),
    "max_r2": ("r2", "Maximum validation R²; ties by trial number."),
    "min_winkler": ("mean_winkler", "Minimum validation mean Winkler; ties by trial number."),
    "min_pitd": ("pitd", "Minimum validation PITD; ties by trial number."),
}


def active_objectives(objectives=OBJECTIVE_NAMES):
    """Validate objective names or a name-to-boolean mapping; return canonical order."""
    if isinstance(objectives, Mapping):
        if any(type(v) is not bool for v in objectives.values()):
            raise ValueError("Objective flags must be True or False.")
        labels = list(objectives)
        enabled = [k for k in labels if objectives[k]]
    else:
        labels = [objectives] if isinstance(objectives, str) else list(objectives)
        enabled = labels
    if not enabled or set(labels) - OBJECTIVES.keys() or len(labels) != len(set(labels)):
        raise ValueError(f"Enable at least one distinct objective from {tuple(OBJECTIVES)}.")
    return tuple(k for k in OBJECTIVES if k in enabled)


def _sampler_settings(sampler, startup):
    if not isinstance(sampler, str) or sampler.lower() not in ("tpe", "random"):
        raise ValueError("sampler must be 'tpe' or 'random'.")
    if isinstance(startup, bool) or not isinstance(startup, Integral) or startup < 0:
        raise ValueError("n_startup_trials must be a nonnegative integer.")
    settings = dict(seed_policy="(seed + trial_number) % 2**32")
    if sampler.lower() == "random":
        return dict(settings, name="RandomSampler")
    return dict(
        settings, name="TPESampler", multivariate=False, constant_liar=False, n_startup_trials=int(startup)
    )


SAMPLER_SETTINGS = _sampler_settings("tpe", 10)


def _code_hashes():
    # Include the reused tuner as well as this adapter in study provenance.
    return {**_single._code_hashes(), Path(__file__).name: _single._digest(__file__)}


def _make_sampler(seed, trial_number, settings):
    import optuna

    trial_seed = (seed + trial_number) % 2**32
    if settings["name"] == "RandomSampler":
        return optuna.samplers.RandomSampler(seed=trial_seed)
    return optuna.samplers.TPESampler(
        seed=trial_seed,
        multivariate=False,
        constant_liar=False,
        n_startup_trials=settings["n_startup_trials"],
    )


def make_objective(
    model_name,
    prep,
    train,
    val,
    fixed_fit,
    interval_level,
    search_space=None,
    objectives=OBJECTIVE_NAMES,
    pit_bins=10,
):
    names = active_objectives(objectives)
    kwargs = {"search_space": search_space} if search_space is not None else {}
    if pit_bins != 10:
        kwargs["pit_bins"] = pit_bins
    fit_and_score = _single.make_objective(model_name, prep, train, val, fixed_fit, interval_level, **kwargs)

    def objective(trial):
        fit_and_score(trial)
        values = tuple(trial.user_attrs[k] for k in names)
        if any(v is None or not math.isfinite(v) for v in values):
            raise FloatingPointError(f"Non-finite active validation objective: {dict(zip(names, values))}")
        return values

    return objective


def select_pareto(front, selection=None):
    """Choose by an enabled objective or equally weighted normalized distance to the ideal."""
    if not front:
        raise ValueError("No completed Pareto trial is available.")
    names = front[0]["objective_names"]
    selection = selection or ("min_nll" if "nll" in names else "balanced")
    if selection == "balanced":
        v = np.asarray([r["values"] for r in front])
        ideal = [v[:, i].max() if OBJECTIVES[k] == "maximize" else v[:, i].min() for i, k in enumerate(names)]
        span = np.ptp(v, axis=0)
        regret = np.divide(v - ideal, span, out=np.zeros(v.shape), where=span != 0)
        distance = np.linalg.norm(regret, axis=1)
        chosen = front[min(range(len(front)), key=lambda i: (distance[i], front[i]["best_trial"]))]
        rule = "Minimum range-normalized distance to the validation Pareto ideal; ties by trial number."
    else:
        if selection not in _RULES:
            raise ValueError(f"Choose one of {(*_RULES, 'balanced')}.")
        metric, rule = _RULES[selection]
        if metric not in names:
            raise ValueError(f"{selection} requires {metric} to be an active objective.")
        i, sign = names.index(metric), -1 if OBJECTIVES[metric] == "maximize" else 1
        chosen = min(front, key=lambda r: (sign * r["values"][i], r["best_trial"]))
    return dict(chosen, selection_rule=rule)


def _save_csv(path, frame):
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def _save_history(study, root, manifest):
    """Refresh all summaries after each trial, including failed trials."""
    names = manifest["objective_names"]
    front = sorted(study.best_trials, key=lambda t: t.number)
    front_numbers = {t.number for t in front}
    rows = []
    for trial in study.trials:
        attrs = trial.user_attrs
        values = trial.values or (None,) * len(names)
        rows.append(
            {
                "trial": trial.number,
                "state": trial.state.name,
                "is_pareto": trial.number in front_numbers,
                "best_epoch": attrs.get("best_epoch"),
                "n_obs": attrs.get("n_obs"),
                **{key: attrs.get(key) for key in SCORES},
                **{"train_" + key: attrs.get("train_" + key) for key in (*SCORES, "n_obs")},
                **{"objective_" + key: value for key, value in zip(names, values)},
                "interval_level": manifest["interval_level"],
                **trial.params,
                **attrs.get("model_kwargs", {}),
                # Widths in model_kwargs are actual sizes; params contain exponents.
                **{"param_" + key: value for key, value in trial.params.items()},
            }
        )
    columns = [
        "trial",
        "state",
        "is_pareto",
        "best_epoch",
        "n_obs",
        *SCORES,
        *("train_" + key for key in (*SCORES, "n_obs")),
        *("objective_" + key for key in names),
        "interval_level",
    ]
    table = pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)
    _save_csv(root / "trials.csv", table)
    _save_csv(root / "pareto_front.csv", table.loc[table["is_pareto"].astype(bool)].copy())

    context = dict(
        model_name=manifest["model_name"],
        feature_option=manifest["feature_option"],
        split_sha256=manifest["split_sha256"],
        preprocessor_sha256=_single._digest(root / "preprocessor.json"),
        manifest_sha256=_single._digest(root / "manifest.json"),
        interval_level=manifest["interval_level"],
        pit_bins=manifest["pit_bins"],
        objective_names=names,
        directions=manifest["directions"],
    )
    records = []
    for trial in front:
        attrs = trial.user_attrs
        records.append(
            dict(
                **context,
                best_trial=trial.number,
                values=list(trial.values),
                params=trial.params,
                best_epoch=attrs["best_epoch"],
                model_kwargs=attrs["model_kwargs"],
                fit_kwargs=attrs["fit_kwargs"],
                training_scores={key: attrs["train_" + key] for key in (*SCORES, "n_obs")},
                validation_scores={key: attrs[key] for key in (*SCORES, "n_obs")},
            )
        )
    _single._save_json(root / "pareto_front.json", dict(**context, trials=records))
    if records:
        _single._save_json(root / "best.json", select_pareto(records))
    else:
        (root / "best.json").unlink(missing_ok=True)


def load_pareto(run_dir, *, model_name, feature_option, split_dir):
    """Check provenance once per front, including train/val content and scaler hashes."""
    root = Path(run_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    exported = json.loads((root / "pareto_front.json").read_text(encoding="utf-8"))
    if (
        not _single._can_read_export(manifest["code_sha256"], _code_hashes())
        or manifest["versions"] != _single._versions()
    ):
        raise ValueError("Training code or core versions changed since tuning.")
    if (manifest["model_name"], manifest["feature_option"]) != (model_name, feature_option):
        raise ValueError("Settings belong to a different model or feature option.")
    if manifest["split_sha256"] != _single._split_hashes(split_dir):
        raise ValueError("Training or validation data changed since tuning.")
    if manifest["preprocessor_sha256"] != _single._digest(root / "preprocessor.json"):
        raise ValueError("Saved scaler does not match the study.")
    names = active_objectives(manifest["objective_names"])
    if list(names) != manifest["objective_names"] or [OBJECTIVES[k] for k in names] != manifest["directions"]:
        raise ValueError("Invalid objective order or directions in manifest.")
    shared = (
        "model_name",
        "feature_option",
        "interval_level",
        "objective_names",
        "directions",
        "split_sha256",
        "preprocessor_sha256",
    )
    digest = _single._digest(root / "manifest.json")
    for r in (exported, *exported["trials"]):
        if (
            r["manifest_sha256"] != digest
            or any(r[k] != manifest[k] for k in shared)
            or r.get("pit_bins", 10) != manifest.get("pit_bins", 10)
        ):
            raise ValueError("Pareto export does not match the study manifest.")
    for r in exported["trials"]:
        if r["values"] != [r["validation_scores"][k] for k in names] or not all(
            map(math.isfinite, r["values"])
        ):
            raise ValueError("Pareto values differ from the active validation scores.")
    return exported["trials"]


def load_best(run_dir, *, model_name, feature_option, split_dir, trial_number=None, selection=None):
    front = load_pareto(run_dir, model_name=model_name, feature_option=feature_option, split_dir=split_dir)
    default = select_pareto(front)
    if json.loads((Path(run_dir) / "best.json").read_text(encoding="utf-8")) != default:
        raise ValueError("best.json does not match the Pareto summary.")
    if trial_number is not None:
        if selection is not None:
            raise ValueError("Specify selection or trial_number, not both.")
        for r in front:
            if r["best_trial"] == trial_number:
                return dict(r, selection_rule="Explicitly selected Pareto trial.")
        raise ValueError(f"Trial {trial_number} is not in the saved Pareto front.")
    return default if selection is None else select_pareto(front, selection)


def save_selection(run_dir, *, selection=None, **context):
    """Record this notebook's choice without replacing the default best.json."""
    root = Path(run_dir)
    chosen = load_best(root, selection=selection, **context)
    _single._save_json(
        root / "validation_choice.json",
        dict(
            selection=selection,
            best_trial=chosen["best_trial"],
            manifest_sha256=chosen["manifest_sha256"],
            front_sha256=_single._digest(root / "pareto_front.json"),
        ),
    )
    return chosen


def load_selection(run_dir, *, selection=None, **context):
    """Use an explicit rule, a saved notebook choice, or the study default, in that order."""
    root = Path(run_dir)
    path = root / "validation_choice.json"
    saved = None
    if selection is None and path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["front_sha256"] != _single._digest(root / "pareto_front.json"):
            raise ValueError("The Pareto front changed. Select again on validation.")
        selection = saved["selection"]
    chosen = load_best(root, selection=selection, **context)
    if saved and any(saved[k] != chosen[k] for k in ("best_trial", "manifest_sha256")):
        raise ValueError("Saved validation choice differs from the current selection.")
    return chosen


def run_study(
    split_dir,
    run_dir,
    *,
    model_name,
    feature_option="at-bb-aod",
    n_trials=25,
    epochs=100,
    patience=10,
    batch_size=64,
    seed=88,
    interval_level=0.90,
    use_cosine_similarity=True,
    device="cpu",
    search_space=None,
    sampler="tpe",
    n_startup_trials=10,
    objectives=OBJECTIVE_NAMES,
    pit_bins=10,
):
    """Run/resume a single-worker study; n_trials is the desired completed total.

    search_space accepts the same model-specific overrides as tuning.run_study.
    TPE learns from all saved completed trials and uses a deterministic seed
    per trial. An uninterrupted run and a resumed run use the same seeding
    policy; this differs from keeping one long-lived sampler RNG. Failed or
    interrupted trials stay in history and do not count toward n_trials.
    No test file is loaded, and training metrics never determine Pareto rank.
    """
    import optuna

    if n_trials < 1 or batch_size < 1 or epochs < 1 or patience < 1 or not 0 < interval_level < 1:
        raise ValueError("Positive trial/training counts and 0 < interval_level < 1 are required")
    if model_name not in MODELS:
        raise ValueError(f"model_name must be one of {MODELS}")
    space = _single._resolve_search_space(model_name, search_space)
    names = active_objectives(objectives)
    directions = [OBJECTIVES[k] for k in names]
    settings = _sampler_settings(sampler, n_startup_trials)
    if isinstance(pit_bins, bool) or not isinstance(pit_bins, Integral) or pit_bins < 2:
        raise ValueError("pit_bins must be an integer >= 2.")
    pit_bins = int(pit_bins)
    _single._print_search_space(model_name, space, use_cosine_similarity)
    print(
        "Validation objectives:",
        dict(zip(names, directions)),
        "| sampler:",
        settings,
        "| PIT bins:",
        pit_bins,
    )
    root = Path(run_dir).resolve()
    tr, vl = load_split(split_dir, "train"), load_split(split_dir, "val")
    validate_disjoint_stations(tr, vl)
    if "pm25" not in vl:
        raise ValueError("Validation requires observed pm25, not pm25_filled.")
    observed = vl.loc[np.isfinite(vl["pm25"]), "pm25"]
    if observed.empty:
        raise ValueError("No observed validation targets.")
    if "r2" in names and observed.nunique() < 2:
        raise ValueError("R2 requires at least two nonconstant observed validation targets.")
    fixed_fit = dict(
        epochs=epochs,
        patience=patience,
        batch_size=batch_size,
        seed=seed,
        device=device,
        optimizer_name="Adam",
        weight_decay=0.0,
        use_cosine_similarity=bool(use_cosine_similarity and model_name.startswith("TwoStage")),
    )
    manifest = dict(
        model_name=model_name,
        feature_option=feature_option,
        split_sha256=_single._split_hashes(split_dir),
        fixed_fit=fixed_fit,
        interval_level=interval_level,
        objective="validation " + ", ".join(names),
        pit_bins=pit_bins,
        objective_names=list(names),
        directions=directions,
        sampler=settings,
        versions=_single._versions(),
        optuna_version=version("optuna"),
        code_sha256=_code_hashes(),
    )
    manifest["search_space"] = space
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    scaler_path = root / "preprocessor.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved.pop("preprocessor_sha256") != _single._digest(scaler_path) or saved != manifest:
            raise ValueError("Incompatible study or scaler. Use the original setup or a new directory.")
        prep = Preprocessor.load(scaler_path)
    else:
        if any(root.iterdir()):
            raise ValueError("No manifest in this nonempty directory. Choose an empty directory.")
        prep = Preprocessor.fit(tr, model_name, feature_option)
        tmp = scaler_path.with_suffix(".tmp")
        prep.save(tmp)
        tmp.replace(scaler_path)
        _single._save_json(manifest_path, dict(manifest, preprocessor_sha256=_single._digest(scaler_path)))
    train, val = prep.transform(tr, split="train"), prep.transform(vl, split="val")
    history_path = root / "study.sqlite3"
    db = "sqlite:///" + history_path.as_posix()
    name = f"{model_name}/{feature_option}/multi-objective"
    if history_path.exists():
        study = optuna.load_study(study_name=name, storage=db, sampler=_make_sampler(seed, 0, settings))
        if [d.name.lower() for d in study.directions] != directions or study.user_attrs.get(
            "manifest_sha256"
        ) != _single._digest(manifest_path):
            raise ValueError("SQLite study does not match this manifest or objective directions.")
    else:
        if any(
            (root / file).exists()
            for file in ("trials.csv", "best.json", "pareto_front.json", "pareto_front.csv")
        ):
            raise FileNotFoundError(
                "Saved summaries exist, but study.sqlite3 is missing. "
                "Restore the database to resume in this directory."
            )
        study = optuna.create_study(
            study_name=name, storage=db, directions=directions, sampler=_make_sampler(seed, 0, settings)
        )
        study.set_user_attr("manifest_sha256", _single._digest(manifest_path))
        study.set_user_attr("objective_names", list(names))
    objective = make_objective(
        model_name,
        prep,
        train,
        val,
        fixed_fit,
        interval_level,
        search_space=space if search_space is not None else None,
        objectives=names,
        pit_bins=pit_bins,
    )
    trials = study.get_trials(deepcopy=False)
    completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in trials)
    if completed > n_trials:
        raise ValueError(f"{completed} trials already completed; requested only {n_trials}.")
    if trials:
        _save_history(study, root, manifest)
    for _ in range(n_trials - completed):
        next_number = len(study.get_trials(deepcopy=False))
        study = optuna.load_study(
            study_name=name, storage=db, sampler=_make_sampler(seed, next_number, settings)
        )
        try:
            study.optimize(objective, n_trials=1, n_jobs=1, show_progress_bar=False)
        finally:
            _save_history(study, root, manifest)
    return study


if __name__ == "__main__":
    from .verification import check_model_contract

    check_model_contract("TwoStageDB")
