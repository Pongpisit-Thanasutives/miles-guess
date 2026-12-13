"""Station-day predictive mixtures for final evaluation plots across seeds."""

from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import predictive_pit


def aggregate_seed_predictions(by_seed, *, min_seeds=1):
    """Use the union (default) or require coverage by min_seeds distinct seeds.

    Pool means and variances by the law of total variance. For PIT, average
    component CDFs at the same observation. The resulting distribution is
    generally not Student-t and has no single NIG parameter vector.
    """
    if type(min_seeds) is not int or not 1 <= min_seeds <= len(by_seed):
        raise ValueError("min_seeds must lie between 1 and the number of supplied seeds.")
    keys = ["stcode", "date"]
    sources, parts = None, []
    for seed, frame in by_seed.items():
        src = sorted(c for c in frame if c.startswith("s_corrected_"))
        if sources is not None and src != sources:
            raise ValueError("Inconsistent corrected source columns across seeds.")
        sources = src
        part = frame[[*keys, "region5", "pm25", "pred", *src]].copy()
        part["date"] = pd.to_datetime(part.date, errors="raise").dt.normalize()
        if part.empty or part[[*keys, "region5"]].isna().any().any() or part.duplicated(keys).any():
            raise ValueError(f"Seed {seed}: expected one identified forecast per station-day.")
        sd = frame[["aleatoric_std", "epistemic_std"]].to_numpy(dtype=float)
        if not np.isfinite(sd).all() or (sd < 0).any() or not np.isfinite(part.pred).all():
            raise ValueError(f"Seed {seed}: invalid prediction or component SD.")
        part["aleatoric_variance"], part["within_epistemic_variance"] = (sd**2).T
        obs = np.isfinite(part.pm25)
        part["pm25"] = part.pm25.where(obs)
        part["pit"] = np.nan
        if obs.any():
            # A run may itself be a mixture of Gaussian members.
            if "member_0_mean" in frame:
                from .ensemble_metrics import predictive_pit as mixture_pit
                part.loc[obs, "pit"] = mixture_pit(frame)
            else:
                part.loc[obs, "pit"] = predictive_pit(frame)
        parts.append(part)
    rows = pd.concat(parts, ignore_index=True)
    grouped = rows.groupby(keys, sort=True)
    if rows.groupby("stcode").region5.nunique().gt(1).any() or grouped.pm25.nunique(dropna=False).gt(1).any():
        raise ValueError("Seeds disagree about region, observation or observation missingness.")
    out = grouped[["pred", "pm25", "pit", "aleatoric_variance", "within_epistemic_variance", *sources]].mean()
    out["n_seeds"], out["region5"] = grouped.size(), grouped.region5.first()
    out["between_seed_variance"] = grouped.pred.var(ddof=0)  # Population variance of the finite mixture.
    out["epistemic_variance"] = out.within_epistemic_variance + out.between_seed_variance
    out["total_variance"] = out.aleatoric_variance + out.epistemic_variance
    for k in ("aleatoric", "epistemic", "total"):
        out[k + "_std"] = np.sqrt(out[k + "_variance"])
    if sources:
        total = out[sources].to_numpy().sum(axis=1)
        np.testing.assert_allclose(out.pred, total, rtol=2e-6, atol=1e-6)
        out["pred"] = total
    out["gamma"] = out.pred  # Point mean used by the discard curve.
    out = out.loc[out.n_seeds >= min_seeds].reset_index()
    if out.empty:
        raise ValueError(f"No station-day is covered by at least {min_seeds} seeds.")
    return out


def save_test_visualizations(evaluations, output_dir, *, min_seeds=1, title=None, pit_bins=10):
    """Read each seed's saved predictions and write one set of four diagnostics."""
    from .plots import (
        daily_station_summary,
        plot_daily,
        plot_discard,
        plot_observed_predicted,
        plot_pit_values,
    )

    out = Path(output_dir)
    by_seed = {
        s: pd.read_csv(
            Path(p) / "test_predictions.csv",
            float_precision="round_trip",
            dtype={"stcode": str, "region5": str},
        )
        for s, p in evaluations.items()
    }
    merged = aggregate_seed_predictions(by_seed, min_seeds=min_seeds)
    pit = merged.pit.dropna()
    if pit.empty:
        raise ValueError("No observed targets at the selected seed coverage.")
    out.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out / "test_predictions_aggregated.csv", index=False)
    daily_station_summary(merged).to_csv(out / "test_daily.csv")
    plots = {
        "pit": plot_pit_values(pit, bins=pit_bins),
        "discard": plot_discard(merged),
        "daily": plot_daily(merged),
        "scatter": plot_observed_predicted(merged),
    }
    for name, fig in plots.items():
        if title:
            fig.suptitle(title)
        fig.savefig(out / f"test_{name}.png", dpi=180)
    return merged, plots
