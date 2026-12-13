"""Local Optuna studies on saved station splits. No test file is read here."""
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path

import pandas as pd

from .metrics import score_predictions, score_training_predictions
from .nn_data import Preprocessor, load_split, validate_disjoint_stations
from .nn_models import build_model
from .nn_training import fit_model, predict_frame, seed_everything

MODELS = ("MLP", "CNN1D", "DB", "TwoStageMLP", "TwoStageCNN1D", "TwoStageDB")
SCORES = ("r2", "rmse", "mae", "nll", "mean_winkler", "pitd")


def _digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _split_hashes(split_dir):
    return {name: _digest(Path(split_dir) / name) for name in ("train.csv", "val.csv")}


def _code_hashes():
    modules = ("nn_models.py", "nn_data.py", "nn_training.py", "metrics.py", "tuning.py")
    return {f: _digest(Path(__file__).with_name(f)) for f in modules}


# Read selections from the two known EDL-only releases. The Gaussian branch
# does not change their EDL predictions. Resume still requires the exact manifest.
_V030 = {
    "nn_models.py": "6e9963f38e19023d2dc271cc21f2eb4df58999f4ad75c745093b8dee5fa270ad",
    "nn_training.py": "a707cf036a5d08103f512d880605946e30636c39b1b179cf423ed04c52c3274c",
    "tuning.py": "769de2d44158e9e101ea874a759ae2e04b906cd89f0ed28b707263c5a0a7baa1",
}
_V020 = {
    "metrics.py": "7c4e2919d77e34b611667aff79ed22ec9f49c8539753b9b215912b6a1b034ea6",
    "tuning.py": "08c30e8a88ff808e7b538ab27957e4c6cedba8a3db1814ea798c7b99fec3d364",
    "multi_obs_tuning.py": "9f80569aa6630cf053d57de6b4c357fa06d068845f5e1392a34f88abd5773e36",
}


def _can_read_export(saved, current):
    previous = {f: _V030.get(f, h) for f, h in current.items()}
    return saved in (current, previous, {f: _V020.get(f, h) for f, h in previous.items()})


def _versions():
    # Core dependencies for training/refitting: Optuna is only needed to search.
    return {p: version(p) for p in ("torch", "numpy", "scipy", "pandas", "scikit-learn")}


def _save_json(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


# Widths below are actual unit/channel counts, not exponents. Keep the original
# CNN search and provide a separate editable configuration for each backbone.
_WIDTHS = (16, 32, 64, 128)
_MEDIUM = (16, 32, 64)
_SMALL = (8, 16, 32)
_DROP = {"low": 0., "high": .3, "step": .1}
_TABULAR = dict(h1=_WIDTHS, h2=_MEDIUM, hout=_MEDIUM, drop_rate=_DROP)
_TEMPORAL = dict(h1=_WIDTHS, h2=_WIDTHS, hout=_WIDTHS, drop_rate=_DROP)
_DUAL = dict(hts1=_WIDTHS, hts2=_WIDTHS, hts3=_MEDIUM, hstt1=_MEDIUM,
             hstt2=_MEDIUM, drop_rate_ts=_DROP, drop_rate_stt=_DROP)
_HEAD = dict(hh1=_MEDIUM, hh2=_SMALL, hsk=_SMALL, hdrop_rate=_DROP,
             threshold=0., lambda_sim={"low": .02, "high": .05, "step": .01})
_MODEL_SPACES = {
    "MLP": _TABULAR, "CNN1D": _TEMPORAL, "DB": _DUAL,
    "TwoStageMLP": {**_TABULAR, **_HEAD}, "TwoStageCNN1D": {**_TEMPORAL, **_HEAD},
    "TwoStageDB": {**_DUAL, **_HEAD, "hout": _MEDIUM},
}
_WIDTH_NAMES = frozenset(("h1", "h2", "hout", "hts1", "hts2", "hts3",
                          "hstt1", "hstt2", "hh1", "hh2", "hsk"))


def default_search_space(model_name):
    """Return independent, notebook-editable defaults for this model."""
    if model_name not in _MODEL_SPACES:
        raise ValueError(f"Unknown model: {model_name!r}")
    space = dict(_MODEL_SPACES[model_name], lr={"low": 1e-4, "high": 1e-2, "log": True},
                 evidential_weight={"low": 1e-4, "high": 1e-1, "log": True})
    return {k: dict(v) if isinstance(v, dict) else list(v) if isinstance(v, tuple) else v
            for k, v in space.items()}


def _chains(model_name):
    return (("hts1", "hts2", "hts3"), ("hstt1", "hstt2")) if model_name.endswith("DB") else (
        ("h1", "h2", "hout"),)


def _width_options(space, chain):
    """Discard values that cannot admit a complete non-increasing chain."""
    options = {}
    minimum = 1
    for name in reversed(chain):
        candidates = [v for v in space[name] if v >= minimum]
        if not candidates:
            raise ValueError(f"No non-increasing widths possible for {chain}")
        options[name] = candidates
        minimum = candidates[0]
    return options


def _resolve_search_space(model_name, overrides=None):
    """Validate before creating a study; return a canonical JSON-compatible spec."""
    space = default_search_space(model_name)
    if overrides is not None:
        unknown = set(overrides) - set(space)
        if unknown:
            raise ValueError(f"Unsupported search parameters for {model_name}: {sorted(unknown)}")
        space.update(overrides)
    for name, spec in space.items():
        if name in _WIDTH_NAMES:
            widths = list(spec) if isinstance(spec, (list, tuple)) else [spec]
            if not widths or any(type(v) is not int or v <= 0 for v in widths):
                raise ValueError(f"{name} requires positive integer width(s)")
            space[name] = sorted(set(widths))
            continue
        if name == "threshold" and isinstance(spec, (list, tuple, dict)):
            raise ValueError("threshold must be a fixed nonnegative number")
        if isinstance(spec, dict):
            if not {"low", "high"} <= spec.keys() or spec.keys() - {"low", "high", "log", "step"}:
                raise ValueError(f"{name}: use low/high bounds and optional log or step")
            values = [spec["low"], spec["high"]]
        else:
            values = list(spec) if isinstance(spec, (list, tuple)) else [spec]
        if (not values or any(type(v) not in (float, int) or not math.isfinite(v) or v < 0
                              for v in values) or (name == "lr" and min(values) <= 0)
                or ("drop_rate" in name and max(values) >= 1)):
            raise ValueError(f"Invalid numeric search values for {name}")
        if isinstance(spec, dict):
            log, step = spec.get("log", False), spec.get("step")
            if (values[0] > values[1] or type(log) is not bool
                    or (log and (values[0] <= 0 or step is not None))
                    or (step is not None and (type(step) not in (int, float)
                                              or not math.isfinite(step) or step <= 0))):
                raise ValueError(f"Invalid range, log or step for {name}")
            space[name] = dict(spec)
        elif isinstance(spec, (list, tuple)):
            space[name] = sorted(set(values))
    for chain in _chains(model_name):
        _width_options(space, chain)
    return space


def _sample(trial, name, spec):
    if isinstance(spec, dict):
        return trial.suggest_float(name, **spec)
    if isinstance(spec, list):
        return trial.suggest_categorical(name, spec)
    return spec  # Scalar explicitly pins this value.


def suggest_parameters(trial, model_name, *, h1=None, h2=None, hout=None,
                       hts1=None, hts2=None, hts3=None, hstt1=None, hstt2=None,
                       drop_rate=None, drop_rate_ts=None, drop_rate_stt=None,
                       hh1=None, hh2=None, hsk=None, hdrop_rate=None, threshold=None, lr=None):
    """Return model kwargs (actual widths) and learning rate for one trial.

    None selects the model's defaults from default_search_space(). Pass a
    scalar to pin a value, a list/tuple for discrete choices, or a low/high
    dict (+ log or step) for float ranges. Backbone width chains must be
    non-increasing; the correction heads are independently configurable.
    threshold is fixed. Example: suggest_parameters(trial, "TwoStageMLP",
    hh1=[16, 32, 64], hh2=32, threshold=0.0).
    """
    overrides = {k: v for k, v in locals().items() if k not in ("trial", "model_name") and v is not None}
    space = _resolve_search_space(model_name, overrides)
    model = {}
    for chain in _chains(model_name):
        options = _width_options(space, chain)
        cap = math.inf
        for name in chain:
            allowed = [v for v in options[name] if v <= cap]
            # Dynamic categorical choices are not supported by Optuna. Use a
            # bounded integer index into the fixed, sorted domain instead.
            # Preserve the original exponent parameter for power-of-two grids.
            base = space[name]
            if all(v & (v - 1) == 0 for v in base) and all(b == 2*a for a, b in zip(base, base[1:])):
                cap = 2 ** trial.suggest_int(name + "_exp", allowed[0].bit_length() - 1,
                                             allowed[-1].bit_length() - 1)
            else:
                idx = trial.suggest_int(name + "_index", base.index(allowed[0]), base.index(allowed[-1]))
                cap = base[idx]
            model[name] = cap
            trial.set_user_attr(name, cap)
    for key, spec in space.items():
        if key not in model and key not in ("lr", "evidential_weight", "lambda_sim"):
            model[key] = _sample(trial, key, spec)
    return model, _sample(trial, "lr", space["lr"])


def _print_search_space(model_name, space, use_cosine_similarity):
    effective = dict(space)
    for chain in _chains(model_name):
        feasible = _width_options(space, chain)
        cap = math.inf
        for name in chain:
            effective[name] = [width for width in feasible[name] if width <= cap]
            cap = max(effective[name])
    if "lambda_sim" in effective and not use_cosine_similarity:
        effective["lambda_sim"] = 0.
    print(f"Final search space for {model_name} (backbone widths are non-increasing):")
    print(json.dumps(effective, indent=2, sort_keys=True), flush=True)


def make_objective(model_name, prep, train, val, fixed_fit, interval_level, search_space=None, pit_bins=10):
    """Close over data transformed once, with train-only scaling shared by all trials."""
    space = _resolve_search_space(model_name, search_space)
    architecture = {k: v for k, v in space.items() if k not in ("evidential_weight", "lambda_sim")}

    def objective(trial):
        params, lr = suggest_parameters(trial, model_name, **architecture)
        # Keep the training API's evidence_weight spelling; the Optuna parameter
        # follows the requested evidential_weight name.
        evidence_weight = _sample(trial, "evidential_weight", space["evidential_weight"])
        lambda_sim = (_sample(trial, "lambda_sim", space["lambda_sim"])
                      if model_name.startswith("TwoStage") and fixed_fit["use_cosine_similarity"]
                      else 0.0)
        fit_kwargs = dict(fixed_fit, lr=lr, evidence_weight=evidence_weight, lambda_sim=lambda_sim)
        seed_everything(fit_kwargs["seed"])  # Must precede parameter initialization.
        model = build_model(model_name, **prep.model_kwargs, **params)
        history = fit_model(model, train, val, **fit_kwargs)
        # fit_model restores the best validation epoch; no third fit or test scoring.
        predicted = predict_frame(model, val, batch_size=fit_kwargs["batch_size"],
                                  device=fit_kwargs["device"])
        scores = score_predictions(predicted, interval_level=interval_level, pit_bins=pit_bins)
        train_predicted = predict_frame(model, train, batch_size=fit_kwargs["batch_size"],
                                        device=fit_kwargs["device"])
        train_scores = score_training_predictions(train_predicted, interval_level=interval_level, pit_bins=pit_bins)
        if not all(math.isfinite(scores[k]) for k in ("rmse", "mae", "nll", "mean_winkler")):
            raise FloatingPointError("Non-finite validation score; inspect data and model.")
        if not all(math.isfinite(train_scores[k]) for k in ("rmse", "mae", "nll", "mean_winkler")):
            raise FloatingPointError("Non-finite training score; inspect data and model.")
        for key, val_score in scores.items():
            trial.set_user_attr(key, val_score if math.isfinite(val_score) else None)
        for key, train_score in train_scores.items():
            trial.set_user_attr("train_" + key, train_score if math.isfinite(train_score) else None)
        for key, value in {"model_kwargs": params, "fit_kwargs": fit_kwargs,
                           "best_epoch": history.best_epoch, "train_loss": history.train_loss,
                           "val_nll": history.val_nll}.items():
            trial.set_user_attr(key, value)
        return scores["nll"]
    return objective


def load_best(run_dir, *, model_name, feature_option, split_dir):
    """Read the best *settings* for a fresh fit; reject a mismatched split or scaler."""
    directory = Path(run_dir)
    best = json.loads((directory / "best.json").read_text(encoding="utf-8"))
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if best["manifest_sha256"] != _digest(manifest_path):
        raise ValueError("Study manifest does not match the exported best settings.")
    if not _can_read_export(manifest["code_sha256"], _code_hashes()) or manifest["versions"] != _versions():
        raise ValueError("Training code or core package versions changed since tuning. "
                         "Restore the original setup or tune in a new run directory.")
    if (best["model_name"], best["feature_option"]) != (model_name, feature_option):
        raise ValueError("Best settings belong to a different model or feature option.")
    if best["split_sha256"] != _split_hashes(split_dir):
        raise ValueError("train.csv or val.csv has changed since tuning. Use the original split.")
    if best["preprocessor_sha256"] != _digest(directory / "preprocessor.json"):
        raise ValueError("The saved preprocessor no longer matches this study.")
    return best


def run_study(split_dir, run_dir, *, model_name, feature_option="at-bb-aod",
              n_trials=25, epochs=100, patience=10, batch_size=64, seed=88,
              interval_level=0.90, use_cosine_similarity=True, device="cpu", search_space=None):
    """Run or resume a single-worker validation study; n_trials is the desired total.

    search_space optionally overrides this model's default_search_space() entries.
    SQLite is the trial history; increasing n_trials from 25 to 50 adds 25
    completed trials rather than restarting. Export best.json and trials.csv
    after every trial, including when training raises. Use a separate run
    directory for changed data, software or training/search policy.
    Evidence weight is searched for every model; source similarity weight is
    searched only for two-stage models when use_cosine_similarity=True.
    """
    import optuna  # Only needed for the tuning stage.

    if n_trials < 1 or batch_size < 1 or epochs < 1 or patience < 1 or not 0 < interval_level < 1:
        raise ValueError("Positive trial/training counts and 0 < interval_level < 1 are required")
    if model_name not in MODELS:
        raise ValueError(f"model_name must be one of {MODELS}")
    space = _resolve_search_space(model_name, search_space)
    _print_search_space(model_name, space, use_cosine_similarity)
    root = Path(run_dir).resolve()
    tr, vl = load_split(split_dir, "train"), load_split(split_dir, "val")
    validate_disjoint_stations(tr, vl)
    fixed_fit = dict(epochs=epochs, patience=patience, batch_size=batch_size, seed=seed,
                     device=device, optimizer_name="Adam", weight_decay=0.0,
                     use_cosine_similarity=bool(use_cosine_similarity and model_name.startswith("TwoStage")))
    manifest = dict(model_name=model_name, feature_option=feature_option,
                    split_sha256=_split_hashes(split_dir), fixed_fit=fixed_fit,
                    interval_level=interval_level, objective="validation Student-t NLL",
                    versions=_versions(), optuna_version=version("optuna"), code_sha256=_code_hashes())
    manifest["search_space"] = space
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    scaler_path = root / "preprocessor.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved.pop("preprocessor_sha256") != _digest(scaler_path) or saved != manifest:
            raise ValueError("Incompatible study or scaler. Use the original setup or a new directory.")
        prep = Preprocessor.load(scaler_path)  # Resume using the immutable train-fit scaler.
    else:
        if any(root.iterdir()):
            raise ValueError("No manifest in this nonempty directory. Choose an empty directory.")
        prep = Preprocessor.fit(tr, model_name, feature_option)
        tmp = scaler_path.with_suffix(".tmp")
        prep.save(tmp)
        tmp.replace(scaler_path)
        _save_json(manifest_path, dict(manifest, preprocessor_sha256=_digest(scaler_path)))
    train, val = prep.transform(tr, split="train"), prep.transform(vl, split="val")
    history_path = root / "study.sqlite3"
    db = "sqlite:///" + history_path.as_posix()
    name = f"{model_name}/{feature_option}"
    if history_path.exists():
        # The database, not the CSV summary, owns trial numbers and states.
        study = optuna.load_study(study_name=name, storage=db)
    else:
        if (root / "trials.csv").exists() or (root / "best.json").exists():
            raise FileNotFoundError("Saved trial summaries exist, but study.sqlite3 is missing. "
                                    "Restore the database to resume; do not restart in this directory.")
        study = optuna.create_study(study_name=name, storage=db, direction="minimize")
    objective = make_objective(model_name, prep, train, val, fixed_fit, interval_level,
                               **({"search_space": space} if search_space is not None else {}))

    def save_history(study):
        rows = []
        for t in study.trials:
            a = t.user_attrs
            rows.append({"trial": t.number, "state": t.state.name, "best_epoch": a.get("best_epoch"),
                         "n_obs": a.get("n_obs"), **{k: a.get(k) for k in SCORES},
                         **{"train_" + k: a.get("train_" + k) for k in (*SCORES, "n_obs")},
                         "interval_level": interval_level, **t.params, **a.get("model_kwargs", {})})
        tmp = (root / "trials.csv").with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(root / "trials.csv")
        if not any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
            return
        best = study.best_trial
        attrs = best.user_attrs
        _save_json(root / "best.json", dict(model_name=model_name, feature_option=feature_option,
                   split_sha256=manifest["split_sha256"], preprocessor_sha256=_digest(scaler_path),
                   manifest_sha256=_digest(manifest_path),
                   best_trial=best.number, best_epoch=attrs["best_epoch"], model_kwargs=attrs["model_kwargs"],
                   fit_kwargs=attrs["fit_kwargs"], interval_level=interval_level,
                   training_scores={k: attrs["train_" + k] for k in (*SCORES, "n_obs")},
                   validation_scores={k: attrs[k] for k in (*SCORES, "n_obs")}))

    trials = study.get_trials(deepcopy=False)
    completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in trials)
    if completed > n_trials:
        raise ValueError(f"{completed} trials already completed; requested only {n_trials}.")
    if trials:
        save_history(study)
    for _ in range(n_trials - completed):
        # Index each random stream by trial number so restarting does not replay the
        # first candidate. A stopped trial remains visible in SQLite; it has no scores.
        next_number = len(study.get_trials(deepcopy=False))
        sampler = optuna.samplers.RandomSampler(seed=(seed + next_number) % (2**32))
        study = optuna.load_study(study_name=name, storage=db, sampler=sampler)
        try:
            study.optimize(objective, n_trials=1, n_jobs=1, show_progress_bar=False)
        finally:
            save_history(study)

    return study


if __name__ == "__main__":
    from .verification import check_model_contract
    check_model_contract("TwoStageCNN1D")
