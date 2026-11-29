"""Paired uncertainty experiments on saved, station-disjoint PM2.5 splits.

Noise levels are standard deviations in original target units; reduction
fractions refer to *removed stations*, not removed rows. A fixed seed pairs
model initialization and minibatch random streams across conditions. No test
target is used for fitting, model selection, or early stopping.
"""
from collections.abc import Mapping
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import score_predictions
from .nn_data import (Preprocessor, _draw_holdout_stations, _validate_frame, load_split,
                      validate_disjoint_stations)
from .nn_models import build_model
from .nn_training import fit_model, predict_frame, seed_everything
from .seeds import parse_seeds


def _levels(values, name, upper=None):
    levels = sorted(set(float(x) for x in values) | {0.})
    if any(not np.isfinite(x) or x < 0 or (upper is not None and x >= upper) for x in levels):
        raise ValueError(f"Invalid {name}: expected finite nonnegative levels"
                         + (f" below {upper}." if upper is not None else "."))
    return levels


def noisy_targets(train, noise_std, seed):
    """Add paired iid N(0, sigma²) noise to training labels in physical units."""
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and nonnegative.")
    # Identical station-day innovations for all sigma values, independent of row ordering.
    ordered = train.sort_values(["stcode", "date"]).copy()
    innovation = np.random.default_rng(seed).standard_normal(len(ordered))
    ordered["pm25_filled"] = ordered["pm25_filled"] + noise_std * innovation
    return ordered.reindex(train.index)


def nested_training_stations(train, reduction_fractions, seed):
    """Map requested removal fractions to nested retained station-ID sets.

    Use the existing largest-remainder stratified draw on the original roster.
    Singleton regions and at least one station per region stay in training.
    When largest-remainder quotas change non-monotonically, keep prior removals
    and trim only new ones to reach the feasible total returned by the draw.
    """
    stations = train[["stcode", "region5"]].drop_duplicates().sort_values("stcode")
    if stations["stcode"].duplicated().any():
        raise ValueError("A station cannot belong to multiple regions.")
    region = stations.set_index("stcode")["region5"]
    counts = region.value_counts()
    eligible_count = int(counts[counts > 1].sum())
    all_ids = set(region.index)
    removed, result = set(), {}
    for fraction in _levels(reduction_fractions, "reduction_fractions", 1):
        target = round(fraction * len(all_ids))
        if fraction and not eligible_count:
            raise ValueError("No region contains two training stations; a stratified reduction is impossible.")
        if target:
            proposed = _draw_holdout_stations(stations, min(target / eligible_count,
                                                        np.nextafter(1., 0.)), seed)
            combined = removed | proposed
            # Usually proposed already contains all previous removals. In the
            # exceptional quota reversal, trim from the least underrepresented
            # eligible region, never reintroducing a previously removed station.
            quotas = region.loc[sorted(proposed)].value_counts()
            while len(combined) > len(proposed):
                movable = combined - removed
                actual = region.loc[sorted(combined)].value_counts()
                code = max(sorted(movable), key=lambda k: actual[region[k]] - quotas.get(region[k], 0))
                combined.remove(code)
            removed = combined
        result[fraction] = all_ids - removed
    return result


def _region_data(train, val, test, region):
    region = str(region)
    subsets = (train.loc[train.region5 != region].copy(), val.loc[val.region5 != region].copy(),
               test.loc[test.region5 == region].copy())
    if any(frame.empty for frame in subsets):
        raise ValueError(f"Holding out {region!r} needs nonempty remaining training and validation "
                         "sets and a test set with stations in that region.")
    if not all(np.isfinite(frame.pm25).any() for frame in subsets[1:]):
        raise ValueError("The remaining validation and regional test sets need observed pm25 labels.")
    return subsets


def _impute_training(train, observations, imputer, seed):
    """Refit a supplied imputation procedure using only retained training stations."""
    if imputer is None:
        return train
    keys = ["stcode", "date"]
    obs = observations.set_index(keys)["pm25"]
    rows = pd.MultiIndex.from_frame(train[keys])
    if not rows.isin(obs.index).all():
        raise ValueError("Raw training observations must cover every retained training station-day.")
    raw = train.drop(columns=["pm25_filled", "pm25_fill_n_neighbors"], errors="ignore").copy()
    raw["pm25"] = obs.reindex(rows).to_numpy()
    seed_everything(seed)  # Also pair callbacks using the standard Python/NumPy/Torch RNGs.
    filled = _validate_frame(imputer(raw.copy())).set_index(keys)
    if "pm25_filled" not in filled or len(filled) != len(rows) or not rows.isin(filled.index).all():
        raise ValueError("The imputer must return pm25_filled for exactly the retained station-days.")
    labels = filled.pm25_filled.reindex(rows).to_numpy(dtype=float)
    observed = raw.pm25.notna().to_numpy()
    if not np.isfinite(labels).all() or not np.allclose(labels[observed], raw.pm25.to_numpy()[observed]):
        raise ValueError("Imputation must produce finite targets and preserve observed training labels.")
    return train.assign(pm25_filled=labels)


def _save_stations(directory, train, val, test):
    table = pd.concat([f[["stcode", "region5"]].drop_duplicates().assign(split=role)
                       for role, f in (("train", train), ("val", val), ("test", test))])
    table.sort_values(["split", "region5", "stcode"]).to_csv(directory / "stations.csv", index=False)


def _fit(directory, train, val, test, model_name, feature_option, model_kwargs, fit_kwargs, seed):
    directory.mkdir(parents=True)
    prep = Preprocessor.fit(train, model_name, feature_option)
    prep.save(directory / "preprocessor.json")
    seed_everything(seed)
    model = build_model(model_name, **prep.model_kwargs, **model_kwargs)
    history = fit_model(model, prep.transform(train, "train"), prep.transform(val, "val"),
                        **fit_kwargs, seed=seed)
    pred = predict_frame(model, prep.transform(test, "test"), device=fit_kwargs.get("device", "cpu"),
                         batch_size=fit_kwargs.get("batch_size", 64))
    for component in ("aleatoric", "epistemic"):
        pred[component + "_variance"] = pred[component + "_std"] ** 2
    pred.to_csv(directory / "predictions.csv", index=False)
    _save_stations(directory, train, val, test)
    (directory / "fit_history.json").write_text(json.dumps(vars(history), indent=2), encoding="utf-8")
    return pred, history.best_epoch


def run_controls(split_dir, output_dir, *, heldout_region, model_name="MLP", feature_option="at-bb-aod",
                 seeds=(88,), noise_levels=(0., 2., 5.), reduction_fractions=(0., .25, .5, .75),
                 model_kwargs=None, fit_kwargs=None, interval_level=.90,
                 train_observations=None, train_imputer=None):
    """Run A/B/C; return one summary row per seed/condition and save predictions.

    split_dir is a saved split directory or a {seed: directory} mapping.
    Choose architecture/fit settings in advance, independently of the held-out
    region; fit_kwargs defaults to 100 epochs with validation-NLL early stopping.
    Set seeds here, not in fit_kwargs. output_dir must be new or empty.

    By default use supplied training pm25_filled labels. If their imputation
    borrowed removed stations, B/C are conditional on those precomputed labels.
    For leakage-controlled re-imputation pass raw train_observations (columns
    date/stcode/region5/pm25, as a DataFrame or mapping by seed) and a function
    train_imputer(raw_train) that fits only on the retained data passed to it.
    Callbacks with private random generators must seed those generators themselves.
    """
    seeds = parse_seeds(seeds)
    noise_levels = _levels(noise_levels, "noise_levels")
    reduction_fractions = _levels(reduction_fractions, "reduction_fractions", 1)
    if heldout_region is None or not 0 < interval_level < 1:
        raise ValueError("Specify heldout_region and interval_level in (0, 1).")
    if (train_observations is None) != (train_imputer is None):
        raise ValueError("Supply train_observations and train_imputer together.")
    fit = {"epochs": 100, **(fit_kwargs or {})}
    if "seed" in fit:
        raise ValueError("Use seeds= to pair training seeds across conditions.")
    arch = dict(model_kwargs or {})
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Choose a new or empty controls output directory: {out}")
    settings = dict(model_name=model_name, feature_option=feature_option, seeds=list(seeds),
                    noise_levels=noise_levels, reduction_fractions=reduction_fractions,
                    heldout_region=str(heldout_region), fit_kwargs=fit, model_kwargs=arch,
                    interval_level=interval_level,
                    imputation="supplied pm25_filled" if train_imputer is None else "refit on retained training rows")
    (out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    records = []
    for seed in seeds:
        source = Path(split_dir[seed] if isinstance(split_dir, Mapping) else split_dir)
        train, val, test = (load_split(source, s) for s in ("train", "val", "test"))
        validate_disjoint_stations(train, val, test)
        outside_train, outside_val, regional_test = _region_data(train, val, test, heldout_region)
        station_sets = nested_training_stations(train, reduction_fractions, seed)
        obs = train_observations[seed] if isinstance(train_observations, Mapping) else train_observations
        if obs is not None:
            obs = _validate_frame(obs)
        full_train = _impute_training(train, obs, train_imputer, seed)
        seed_dir = out / f"seed_{seed}"
        seed_dir.mkdir()
        hashes = {}
        for role in ("train", "val", "test"):
            with (source / f"{role}.csv").open("rb") as stream:
                hashes[role] = file_digest(stream, "sha256").hexdigest()
        (seed_dir / "split_sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")

        def fit_condition(tag, training, validation=val, evaluation=test):
            pred, epoch = _fit(seed_dir / tag, training, validation, evaluation,
                               model_name, feature_option, arch, fit, seed)
            return pred, dict(best_epoch=epoch, n_train_stations=training.stcode.nunique(),
                              n_train_rows=len(training), directory=str((seed_dir / tag).relative_to(out)))

        def record(exp, condition, pred, details, **levels):
            # Equal weight per station-day prediction (including unobserved
            # targets); predictive skill scores use finite observed test labels only.
            records.append(dict(experiment=exp, condition=condition, seed=seed, **levels, **details,
                                n_test_rows=len(pred), n_test_stations=pred.stcode.nunique(),
                                mean_aleatoric_variance=pred.aleatoric_variance.mean(),
                                mean_epistemic_variance=pred.epistemic_variance.mean(),
                                **score_predictions(pred, interval_level=interval_level)))

        baseline, original = fit_condition("baseline", full_train)
        for j, sigma in enumerate(noise_levels):
            pred, details = ((baseline, original) if sigma == 0 else
                             fit_condition(f"noise_{j}", noisy_targets(full_train, sigma, seed)))
            record("A", "noise", pred, details, noise_std=sigma)

        # Small regions can force different requested fractions to the same
        # realizable roster. Reuse the fit and report the actual training size.
        previous_ids, last_result = None, None
        for j, (fraction, ids) in enumerate(station_sets.items()):
            if ids != previous_ids:
                if len(ids) == original["n_train_stations"]:
                    last_result = baseline, original
                else:
                    kept = _impute_training(train.loc[train.stcode.isin(ids)], obs, train_imputer, seed)
                    last_result = fit_condition(f"reduction_{j}", kept)
            pred, details = last_result
            record("B", "reduction", pred, details, requested_reduction=fraction,
                   retained_fraction=len(ids) / original["n_train_stations"])
            previous_ids = ids

        reference = baseline.loc[baseline.region5 == str(heldout_region)]
        reference_dir = seed_dir / "region_reference"
        reference_dir.mkdir()
        reference.to_csv(reference_dir / "predictions.csv", index=False)
        _save_stations(reference_dir, full_train, val, regional_test)
        reference_details = dict(original, directory=str(reference_dir.relative_to(out)))
        removals = dict(n_removed_train_stations=train.stcode.nunique()-outside_train.stcode.nunique(),
                        n_removed_val_stations=val.stcode.nunique()-outside_val.stcode.nunique())
        region_info = dict(region=str(heldout_region), **removals,
                           train_contrast=bool(removals["n_removed_train_stations"]),
                           any_contrast=any(removals.values()))
        record("C", "full training", reference, reference_details, **region_info)
        outside_train = _impute_training(outside_train, obs, train_imputer, seed)
        pred, details = fit_condition("region_holdout", outside_train, outside_val, regional_test)
        record("C", "region excluded", pred, details, **region_info)
        pd.DataFrame(records).to_csv(out / "summary.csv", index=False)
    return pd.DataFrame(records)


def plot_control(summary, experiment):
    """Plot mean pointwise variances against the intervention, paired by seed."""
    import matplotlib.pyplot as plt
    x_name, xlabel = {
        "A": ("noise_std", "Injected training noise SD (µg/m³)"),
        "B": ("n_train_stations", "Retained training stations"),
        "C": ("condition", "Training and validation coverage"),
    }[experiment]
    data = summary.loc[summary.experiment == experiment]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for ax, k in zip(axes, ("aleatoric", "epistemic")):
        for seed, group in data.groupby("seed"):
            points = group.drop_duplicates(x_name)
            if experiment != "C":
                points = points.sort_values(x_name)
            else:
                points = points.set_index(x_name).loc[["full training", "region excluded"]].reset_index()
            ax.plot(points[x_name], points[f"mean_{k}_variance"], marker="o", label=f"Seed {seed}")
        ax.set(xlabel=xlabel, ylabel="Mean pointwise variance (µg/m³)²", title=k.capitalize())
        ax.grid(alpha=.25)
    axes[0].legend()
    return fig
