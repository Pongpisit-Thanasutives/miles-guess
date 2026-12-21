"""Paired comparisons with a fixed baseline configuration, never a new HPT study."""
import json
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from . import ensemble_metrics, metrics
from .checkpoints import load_comparison_fit
from .control_exp import load_control_settings
from .ensemble import predict_ensemble
from .final_eval import _digest, _selection_id
from .nn_data import Preprocessor, load_split, validate_disjoint_stations
from .nn_models import build_model
from .nn_training import fit_ensemble, fit_model, member_seeds, predict_frame, seed_everything
from .tuning import SCORES, _save_json, _split_hashes

FEATURES = ("baseline", "at-bb")
COMPONENTS = ("aleatoric", "epistemic", "total")
MEASURES = (*SCORES, "coverage", "mean_width", "mean_pred",
            *(f"mean_{name}_variance" for name in COMPONENTS))


def _conditions(weights, mode):
    if weights is None:
        return {"fixed": None}
    if mode == "ensemble":
        raise ValueError("Evidential weights apply only to EDL.")
    values = [weights] if isinstance(weights, Real) else list(weights)
    if not values or any(isinstance(w, bool) or not isinstance(w, Real) or
                         not np.isfinite(w) or w < 0 for w in values):
        raise ValueError("Supply one or more finite, nonnegative evidential weights.")
    if len(set(values)) != len(values):
        raise ValueError("Specify each evidential weight only once.")
    return {f"weight_{float(w)}": float(w) for w in sorted(values)}


def _freeze(directory, prep, train, val, config):
    """Use the original training functions and save one independent, reloadable fit."""
    options, architecture = config["fit_kwargs"], config["model_kwargs"]
    seed = options["seed"]
    fit = directory / "fit"
    fit.mkdir(parents=True)
    _save_json(directory / "condition.json", config)
    prep.save(directory / "preprocessor.json")
    record = dict(seed=seed, best_trial=config["source"]["best_trial"],
                  selection_sha256=_digest(directory / "condition.json"))
    if "n_members" in options:
        models, histories = fit_ensemble(prep, train, val, model_kwargs=architecture, **options)
        record["member_seeds"] = list(member_seeds(seed, len(models)))
        states = [model.state_dict() for model in models]
    else:
        seed_everything(seed)
        model = build_model(prep.model_name, **prep.model_kwargs, **architecture)
        histories = [fit_model(model, train, val, **options)]
        states = model.cpu().state_dict()
    torch.save(states, fit / "model.pt")
    prep.save(fit / "preprocessor.json")
    record.update(weights_sha256=_digest(fit / "model.pt"),
                  scaler_sha256=_digest(fit / "preprocessor.json"),
                  best_epochs=[h.best_epoch for h in histories],
                  best_val_nll=[h.best_val_nll for h in histories])
    _save_json(fit / "fit.json", record)
    _save_json(fit / "history.json", [vars(h) for h in histories])


def _evaluate(directory, frames, test_hash):
    """Score the same station-days, with imputed targets confined to training."""
    models, prep, config = load_comparison_fit(directory)
    source, options = config["source"], config["fit_kwargs"]
    ensemble = "n_members" in options
    scoring = ensemble_metrics if ensemble else metrics
    level, bins = source["interval_level"], source.get("pit_bins", 10)
    output = directory / "evaluation"
    output.mkdir()
    rows = []
    for role in ("train", "test"):
        split = prep.transform(frames[role], role)
        predict = predict_ensemble if ensemble else predict_frame
        pred = predict(models if ensemble else models[0], split, batch_size=options["batch_size"],
                       device=options["device"])
        if not ensemble:  # EDL's station export contains physical SDs.
            for name in COMPONENTS:
                pred[name + "_variance"] = pred[name + "_std"] ** 2
        pred["lower"], pred["upper"] = scoring.predictive_interval(pred, interval_level=level)
        score = scoring.score_training_predictions if role == "train" else scoring.score_predictions
        result = score(pred, interval_level=level, pit_bins=bins)
        valid = pred.loc[np.isfinite(pred[split.target_col])]
        result.update(coverage=valid[split.target_col].between(valid.lower, valid.upper).mean(),
                      mean_width=(valid.upper - valid.lower).mean(), mean_pred=valid.pred.mean())
        for name in COMPONENTS:
            result[f"mean_{name}_variance"] = valid[name + "_variance"].mean()
        pred.to_csv(output / f"{role}_predictions.csv", index=False)
        rows.append(dict(seed=options["seed"], split=role, condition=config["condition"],
                         source_feature=source["feature_option"], feature_option=prep.feature_option,
                         best_trial=source["best_trial"], evidence_weight=options.get("evidence_weight"),
                         interval_level=level, **result))
    _save_json(output / "evaluation.json", dict(config, test_csv_sha256=test_hash))
    return rows

def run_comparison(splits, runs, output_dir, *, model_name="DB", mode="single", selection=None,
                   evidential_weights=None, progress=True):
    """Transfer *settings* from each seed's baseline study, never weights or scalers.

    splits and runs map each seed to its split and baseline study directory.
    mode: 'single'/'multi' for EDL, 'ensemble' for Gaussian ensembles.
    With evidential_weights=None, retain each selected weight. Otherwise fit
    exactly the requested weights on both inputs. Use a new output directory.
    """
    if model_name not in ("MLP", "CNN1D", "DB"):
        raise ValueError("The baseline comparison requires a single-stage model.")
    conditions = _conditions(evidential_weights, mode)
    settings = load_control_settings(splits, runs, model_name=model_name, feature_option="baseline",
                                     mode=mode, selection=selection)
    designs = {(s["interval_level"], s.get("pit_bins", 10), s["fit_kwargs"].get("n_members"))
               for s in settings.values()}
    if len(designs) != 1:
        raise ValueError("Match interval levels, PIT bins and ensemble sizes across seeds.")
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Choose a new or empty comparison directory: {root}")

    # Check the unmodified source, including its exact split, *before* changing inputs.
    jobs = {}
    total = len(settings) * len(FEATURES) * len(conditions)
    with tqdm(total=total, desc="Freeze paired fits", unit="fit", disable=not progress) as bar:
        for seed, best in settings.items():
            run = Path(runs[seed])
            manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
            if (any(best[k] != manifest[k] for k in ("model_name", "feature_option",
                                                     "split_sha256", "preprocessor_sha256"))
                    or any(best["fit_kwargs"][k] != v for k, v in manifest["fixed_fit"].items())):
                raise ValueError("Source selection disagrees with the baseline study manifest.")
            source_id = _selection_id(run, best, seed)
            train, val = (load_split(splits[seed], role) for role in ("train", "val"))
            validate_disjoint_stations(train, val)
            jobs[seed] = []
            for feature in FEATURES:
                prep = Preprocessor.fit(train, model_name, feature)
                if feature == "baseline" and prep != Preprocessor.load(run / "preprocessor.json"):
                    raise ValueError("Training data do not reproduce the baseline scaler.")
                tr, vl = prep.transform(train, "train"), prep.transform(val, "val")
                for label, weight in conditions.items():
                    options = best["fit_kwargs"].copy()
                    if weight is not None:
                        options["evidence_weight"] = weight  # training API spelling
                    config = dict(mode=mode, condition=label, source=best, source_run=str(run.resolve()),
                                  source_selection_sha256=source_id, feature_option=feature,
                                  model_name=model_name, model_kwargs=best["model_kwargs"],
                                  fit_kwargs=options, inputs=list(prep.features))
                    directory = root / f"seed_{seed}" / label / feature
                    _freeze(directory, prep, tr, vl, config)
                    jobs[seed].append(directory)
                    bar.update()

    # Open test data only after all requested seeds, inputs and weights are frozen.
    rows = []
    with tqdm(total=total, desc="Evaluate", unit="fit", disable=not progress) as bar:
        for seed, directories in jobs.items():
            split = Path(splits[seed])
            if _split_hashes(split) != settings[seed]["split_sha256"]:
                raise ValueError("The training or validation split changed during fitting.")
            frames = {k: load_split(split, k) for k in ("train", "val", "test")}
            validate_disjoint_stations(*frames.values())
            test_hash = _digest(split / "test.csv")
            for directory in directories:
                rows.extend(_evaluate(directory, frames, test_hash))
                bar.update()
    scores = pd.DataFrame(rows)
    scores.to_csv(root / "scores_per_seed.csv", index=False)
    differences = paired_differences(scores)
    differences.to_csv(root / "paired_differences.csv", index=False)
    for table, keys, filename in [(scores, ["split", "condition", "feature_option"], "scores_summary"),
                                  (differences, ["split", "condition"], "paired_summary")]:
        summary = table.melt(id_vars=keys, value_vars=MEASURES, var_name="metric")
        summary.groupby([*keys, "metric"]).value.agg(
            mean="mean", sample_sd="std", n_seeds="count").to_csv(root / f"{filename}.csv")
    return scores, differences


def paired_differences(scores):
    """at-bb minus baseline, matched within split, seed, weight condition and trial."""
    keys = ["seed", "split", "condition", "best_trial", "n_obs", "interval_level"]
    pair = scores.set_index([*keys, "feature_option"], verify_integrity=True)
    baseline, sources = (pair.xs(name, level="feature_option").sort_index() for name in FEATURES)
    if not baseline.index.equals(sources.index) or not baseline.evidence_weight.equals(sources.evidence_weight):
        raise ValueError("The two sets of scores do not form matched pairs.")
    delta = sources[list(MEASURES)] - baseline[list(MEASURES)]
    return delta.assign(evidence_weight=baseline.evidence_weight).reset_index()

def check_tuning_parity(splits, studies_root, *, model_name="DB", mode="single", selection=None):
    """Audit two independently tuned studies per seed, without reading test data."""
    from .seeds import run_for_seed

    reference = {}
    rows = []
    for feature in FEATURES:
        runs = {s: run_for_seed(studies_root, model_name, feature, s) for s in splits}
        settings = load_control_settings(splits, runs, model_name=model_name,
                                         feature_option=feature, mode=mode, selection=selection)
        for seed, best in settings.items():
            path = runs[seed]
            manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            trials = pd.read_csv(path / "trials.csv", usecols=["trial", "state"])
            complete = trials.loc[trials.state == "COMPLETE", "trial"]
            if not complete.is_unique or best["best_trial"] not in set(complete):
                raise ValueError(f"Check completed trial records in {path}.")
            design = {k: v for k, v in manifest.items()
                      if k not in ("feature_option", "preprocessor_sha256")}
            design.update(completed_trials=len(complete), selection_rule=best.get("selection_rule"))
            previous = reference.setdefault(seed, design)
            different = [k for k in design.keys() | previous.keys() if design.get(k) != previous.get(k)]
            if different:
                raise ValueError(f"Seed {seed}: unequal tuning design: {sorted(different)}")
            rows.append(dict(seed=seed, feature_option=feature, completed_trials=len(complete),
                             best_trial=best["best_trial"], objective=design["objective"],
                             selection_rule=design["selection_rule"] or "Minimum validation NLL"))
    return pd.DataFrame(rows)


def plot_daily_comparison(output_dir, seeds, *, condition="fixed"):
    """Pool overlapping seed forecasts first; compare dates with observed PM2.5."""
    from matplotlib import pyplot as plt
    from .plots import daily_station_summary
    from .seed_predictions import aggregate_seed_predictions

    root = Path(output_dir)
    daily = {}
    for feature in FEATURES:
        by_seed = {}
        for seed in seeds:
            directory = root / f"seed_{seed}" / condition / feature / "evaluation"
            by_seed[seed] = pd.read_csv(directory / "test_predictions.csv", float_precision="round_trip",
                                        dtype={"stcode": str, "region5": str})
        pooled = aggregate_seed_predictions(by_seed)
        daily[feature] = daily_station_summary(pooled.dropna(subset=["pm25"]))
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True, layout="constrained")
    obs = daily["baseline"].observed
    # Mark isolated observations too: lines alone hide days surrounded by gaps.
    style = dict(marker=".", markersize=3)
    axes[0].plot(obs.index, obs, color="0.5", label="Observed", lw=1, **style)
    for (feature, day), color in zip(daily.items(), ("#24659b", "#b75211")):
        for ax, key in zip(axes, ("paired_pred", "aleatoric_rms_sd", "epistemic_rms_sd")):
            ax.plot(day.index, day[key], label=feature, color=color, lw=1.3, **style)
    for ax, label in zip(axes, ("Mean PM₂.₅", "Aleatoric SD", "Epistemic SD")):
        ax.set_ylabel(label + "\n(µg/m³)")
        ax.grid(alpha=.2)
    axes[0].legend(ncol=3)
    axes[-1].set_xlabel("Date")
    return fig

