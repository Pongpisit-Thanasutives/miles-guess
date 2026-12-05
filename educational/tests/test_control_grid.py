"""Seed-specific fitted settings, exact experiment grids and matched regional contrasts."""

import numpy as np
import pandas as pd
import pytest

from pm25_edl import control_exp as controls
from schema_fixture import write_fixture


def test_seed_first_noise_grid_and_region_removals(tmp_path, monkeypatch):
    splits = write_fixture(tmp_path / "splits")
    seeds = [5, 11, 17, 20, 33]
    settings = {
        s: dict(
            model_name="MLP",
            feature_option="at-bb-aod",
            model_kwargs={"h1": s + 5},
            fit_kwargs={"seed": s, "lr": s / 10000},
            interval_level=0.9,
            best_trial=s,
        )
        for s in seeds
    }
    calls = []

    def fit(directory, train, val, test, model, features, model_kwargs, fit_kwargs, seed):
        assert model_kwargs["h1"] == seed + 5 and fit_kwargs["lr"] == seed / 10000
        calls.append(
            dict(
                seed=seed,
                tr=set(train.region5),
                ids=set(train.stcode),
                vl=set(val.region5),
                te=set(test.region5),
            )
        )
        directory.mkdir(parents=True)
        pred = test[["date", "stcode", "region5", "pm25"]].copy()
        pred = pred.assign(
            gamma=seed,
            pred=seed,
            nu=1.0,
            alpha=2.0,
            beta=seed,
            aleatoric_variance=seed,
            epistemic_variance=seed,
        )
        return pred, 1

    monkeypatch.setattr(controls, "_fit", fit)
    opts = dict(settings_by_seed=settings, seeds=seeds, progress=False)
    a = controls.run_control("A", splits, tmp_path / "A", noise_levels=[1, 2, 3], **opts)
    assert [c["seed"] for c in calls] == [s for s in seeds for _ in range(3)]
    across = pd.read_csv(tmp_path / "A" / "summary_across_seeds.csv")
    assert across.n_seeds.tolist() == [5] * 3
    np.testing.assert_allclose(across.mean_aleatoric_variance_mean, np.mean(seeds))
    np.testing.assert_allclose(across.mean_epistemic_variance_std, np.std(seeds, ddof=1))
    assert a.seed.tolist() == a.best_trial.tolist()
    calls.clear()
    b = controls.run_control("B", splits, tmp_path / "B", reduction_fractions=[0, 0.25, 0.5], **opts)
    assert [c["seed"] for c in calls] == [s for s in seeds for _ in range(3)]
    for i in range(0, len(calls), 3):
        assert calls[i + 1]["ids"] <= calls[i]["ids"]
        assert calls[i + 2]["ids"] <= calls[i + 1]["ids"]
    assert b.directory.nunique() == 3 * len(seeds)
    assert b.n_obs.nunique() == 1
    calls.clear()
    c = controls.run_control("C", splits, tmp_path / "C", heldout_regions=["region0", "region1"], **opts)
    assert len(calls) == 3 * len(seeds) and len(c) == 4 * len(seeds)
    for i in range(0, len(calls), 3):
        for j, region in enumerate(["region0", "region1"], start=1):
            fit = calls[i + j]
            assert region not in fit["tr"] | fit["vl"] and fit["te"] == {region}
    assert (c.groupby(["region", "seed"]).n_obs.nunique() == 1).all()
    with pytest.raises(FileExistsError):
        controls.run_control("A", splits, tmp_path / "A", **opts)
