"""Integration tests for validation-only Gaussian ensemble Pareto studies."""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.stats import norm

pytest.importorskip("torch")
optuna = pytest.importorskip("optuna")

from pm25_edl import ensemble_multi_eval as final, ensemble_multi_obs_tuning as multi
from pm25_edl import ensemble_tuning, multi_obs_tuning
from pm25_edl.ensemble import predict_ensemble
from pm25_edl.nn_data import Preprocessor, load_split
from pm25_edl.nn_training import fit_ensemble, member_seeds
from schema_fixture import station_fixture


@pytest.fixture
def splits(tmp_path):
    directory = tmp_path / "splits"
    directory.mkdir()
    station_fixture("train").to_csv(directory / "train.csv", index=False)
    station_fixture("val").assign(pm25_filled=-999.).to_csv(directory / "val.csv", index=False)
    return directory  # No test file until all members have been frozen.


def test_mixture_objectives_and_frozen_pareto_choice(splits, tmp_path, capsys):
    run = tmp_path / "multi"
    config = dict(model_name="TwoStageMLP", feature_option="at-bb")
    study = multi.run_study(splits, run, **config, seed=22, n_members=2, n_trials=1,
                            epochs=1, interval_level=.8, pit_bins=7)
    logged = capsys.readouterr().out
    assert "Final search space" in logged and "evidential_weight" not in logged and "lambda_sim" not in logged
    assert isinstance(study.sampler, optuna.samplers.TPESampler)
    assert [d.name for d in study.directions] == ["MAXIMIZE", "MINIMIZE", "MINIMIZE"]
    ctx = dict(split_dir=splits, **config)
    best = multi.save_selection(run, selection="balanced", **ctx)
    assert best == multi.load_selection(run, **ctx)
    assert best["member_seeds"] == list(member_seeds(22, 2))
    assert best["best_epochs"] == [1, 1]
    assert best["training_scores"]["n_obs"] == 21 and best["validation_scores"]["n_obs"] == 13

    # Independently reconstruct the mixture PDF and central interval on observed rows.
    prep = Preprocessor.load(run / "preprocessor.json")
    train, val = (prep.transform(load_split(splits, role), role) for role in ("train", "val"))
    members, _ = fit_ensemble(prep, train, val, model_kwargs=best["model_kwargs"], **best["fit_kwargs"])
    pred = predict_ensemble(members, val).dropna(subset=["pm25"])
    y = pred.pm25.to_numpy()
    mu = pred[["member_0_mean", "member_1_mean"]].to_numpy()
    sd = np.sqrt(pred[["member_0_variance", "member_1_variance"]].to_numpy())
    r2 = 1 - np.sum((y - mu.mean(axis=1))**2) / np.sum((y - y.mean())**2)
    nll = -np.log(norm.pdf(y[:, None], mu, sd).mean(axis=1)).mean()

    def quantile(p):
        return np.array([brentq(lambda x: norm.cdf(x, m, s).mean() - p,
                                min(m - 8*s), max(m + 8*s)) for m, s in zip(mu, sd)])

    lower, upper = quantile(.1), quantile(.9)
    winkler = np.mean(upper - lower + 10 * (np.maximum(lower - y, 0) + np.maximum(y - upper, 0)))
    np.testing.assert_allclose(study.trials[0].values, [r2, nll, winkler], rtol=1e-5)
    assert best["validation_scores"]["coverage"] == pytest.approx(((lower <= y) & (y <= upper)).mean())

    record = final.freeze_fit(splits, run, best, seed=22)
    assert record["member_seeds"] == best["member_seeds"]
    assert record == final.freeze_fit(splits, run, best, seed=22, refit=False)
    station_fixture("test").to_csv(splits / "test.csv", index=False)
    scores = final.evaluate_fit(splits, run, best, seed=22)
    assert scores["test"]["n_obs"] == 13
    dest = final.result_directory(run, best)
    assert dest == run / "pareto_trials" / "trial_0"
    frame = pd.read_csv(dest / "evaluation/test_predictions.csv", float_precision="round_trip")
    np.testing.assert_array_equal(frame.filter(like="s_corrected_").sum(axis=1), frame.pred)
    (dest / "fit/model.pt").write_bytes(b"changed")
    with pytest.raises(ValueError):
        final.evaluate_fit(splits, run, best, seed=22)


def test_custom_objectives_resume_and_exports(splits, tmp_path):
    run = tmp_path / "multi"
    val = station_fixture("val")
    val["pm25"] = val.pm25.where(val.pm25.isna(), 12.)
    val.to_csv(splits / "val.csv", index=False)
    config = dict(model_name="MLP", feature_option="baseline")
    options = dict(**config, epochs=1, n_members=2, sampler="random", pit_bins=4,
                   objectives={"r2": False, "pitd": True, "mean_winkler": True})
    with pytest.raises(ValueError):
        multi.run_study(splits, run, **config, epochs=1, n_trials=1)  # R² undefined.
    before = multi.run_study(splits, run, **options, n_trials=1).trials[0]
    study = multi.run_study(splits, run, **options, n_trials=2)
    assert isinstance(study.sampler, optuna.samplers.RandomSampler)
    assert study.trials[0].datetime_start == before.datetime_start
    assert len(study.trials) == 2 and study.trials[0].user_attrs == before.user_attrs
    assert [d.name for d in study.directions] == ["MINIMIZE", "MINIMIZE"]
    table = pd.read_csv(run / "trials.csv")
    assert list(table.filter(regex="^objective_")) == ["objective_mean_winkler", "objective_pitd"]
    assert table.r2.isna().all() and table.train_n_obs.eq(21).all()
    for trial in study.trials:
        assert trial.values == [trial.user_attrs[k] for k in ("mean_winkler", "pitd")]
    ids = {t.number for t in study.best_trials}
    assert set(table.loc[table.is_pareto, "trial"]) == set(pd.read_csv(run / "pareto_front.csv").trial) == ids
    ctx = dict(split_dir=splits, **config)
    front = multi.load_pareto(run, **ctx)
    assert {r["best_trial"] for r in front} == ids
    assert multi.load_best(run, **ctx) == multi.select_pareto(front, "balanced")
    chosen = multi.save_selection(run, selection="min_pitd", **ctx)
    assert chosen["validation_scores"]["pitd"] == pytest.approx(table.pitd.min())
    with pytest.raises(ValueError):
        multi.load_best(run, selection="min_nll", **ctx)
    with pytest.raises(ValueError):
        multi.run_study(splits, run, **dict(options, n_members=3), n_trials=3)
    path = run / "pareto_front.json"
    with path.open("a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(ValueError):
        multi.load_selection(run, **ctx)


@pytest.mark.parametrize("existing", [ensemble_tuning, multi_obs_tuning])
def test_never_overwrite_single_ensemble_or_edl_studies(splits, tmp_path, existing):
    run = tmp_path / "study"
    options = dict(model_name="MLP", n_trials=1, epochs=1)
    existing.run_study(splits, run, **options)
    snapshot = {p: p.read_bytes() for p in run.glob("*.json")}
    with pytest.raises(ValueError):
        multi.run_study(splits, run, **options, n_members=2)
    assert snapshot == {p: p.read_bytes() for p in run.glob("*.json")}


def test_tpe_resume_uses_history_and_rejects_changed_settings(splits, tmp_path):
    """Restart just as TPE switches from random startup to informed sampling."""
    options = dict(model_name="DB", feature_option="at-bb", n_members=2, epochs=1,
                   n_startup_trials=1, objectives=["nll", "pitd"], seed=13)
    run = tmp_path / "resumed"
    multi.run_study(splits, run, n_trials=1, **options)
    resumed = multi.run_study(splits, run, n_trials=3, **options)
    uninterrupted = multi.run_study(splits, tmp_path / "continuous", n_trials=3, **options)
    assert [t.params for t in resumed.trials] == [t.params for t in uninterrupted.trials]
    np.testing.assert_allclose([t.values for t in resumed.trials], [t.values for t in uninterrupted.trials])
    for change in (dict(objectives=["nll"]), dict(n_startup_trials=2), dict(sampler="random")):
        with pytest.raises(ValueError, match="Incompatible"):
            multi.run_study(splits, run, n_trials=4, **dict(options, **change))
    resumed.set_user_attr("manifest_sha256", "unrelated study")
    with pytest.raises(ValueError, match="SQLite"):
        multi.run_study(splits, run, n_trials=4, **options)
