"""Gaussian members: independent fitting, observed validation and source accounting."""
import numpy as np
import pytest
from scipy.stats import norm

torch = pytest.importorskip("torch")
from pm25_edl.nn_data import Preprocessor
from pm25_edl.nn_models import MODELS, GaussianOutput, build_gaussian_model
from pm25_edl.nn_training import (
    fit_ensemble,
    gaussian_nll,
    member_seeds,
    predict_member,
)
from schema_fixture import station_fixture


def test_gaussian_loss_is_full_nll_and_variance_stays_positive():
    y = torch.tensor([1., 3.], dtype=torch.float64)
    mean = torch.tensor([0., 2.], dtype=y.dtype, requires_grad=True)
    variance = torch.tensor([4., .1], dtype=y.dtype, requires_grad=True)
    actual = gaussian_nll(y, mean, variance)
    np.testing.assert_allclose(actual.detach(), -norm.logpdf(y, [0., 2.], np.sqrt([4., .1])))
    actual.mean().backward()
    assert torch.isfinite(mean.grad).all() and torch.isfinite(variance.grad).all()
    with pytest.raises(ValueError, match="shape"):
        gaussian_nll(y, mean[:, None], variance)
    model = build_gaussian_model("MLP", n_features=1)
    with torch.no_grad():
        model.gaussian_head.bias[-1] = -1.e4
        out = model(torch.zeros(1, 1))
    assert out.variance.item() == pytest.approx(1e-6)


@pytest.mark.parametrize("name", MODELS)
def test_best_member_validation_nll_matches_observed_physical_density(name):
    tr = station_fixture("train")
    prep = Preprocessor.fit(tr, name, "at-bb-aod")
    train = prep.transform(tr, "train")
    val = prep.transform(station_fixture("val").assign(pm25_filled=-99999.), "val")
    models, histories = fit_ensemble(prep, train, val, n_members=2, epochs=2, batch_size=8)
    assert len(models) == len(histories) == 2
    for model, history in zip(models, histories):
        assert not hasattr(model, "nig_head")
        frame = predict_member(model, val, batch_size=8)
        assert frame[["date", "stcode", "pm25"]].equals(val.frame[["date", "stcode", "pm25"]])
        assert (frame.variance > 0).all() and frame.gamma.equals(frame.pred)
        obs = frame.dropna(subset=["pm25"])
        reference = -norm.logpdf(obs.pm25, obs.pred, np.sqrt(obs.variance)).mean()
        assert history.best_val_nll == min(history.val_nll)
        assert history.best_val_nll == pytest.approx(reference, rel=3e-6)
        with torch.no_grad():
            for batch in val.batches(batch_size=8):
                out = model(*batch.inputs)
                assert isinstance(out, GaussianOutput) and out.gamma.shape == batch.y.shape
                np.testing.assert_allclose(frame.variance.to_numpy()[batch.row_ids.numpy()],
                                           out.variance.numpy() * prep.target_scale**2, rtol=1e-6)
        sources = frame.filter(regex="^s_corrected_")
        if model.two_stage:
            assert sources.shape[1] == 3 and (sources >= 0).all().all()
            np.testing.assert_array_equal(sources.sum(axis=1), frame.pred)
        else:
            assert sources.shape[1] == 0


def test_independent_seeded_members_use_all_rows_without_resampling(monkeypatch):
    tr = station_fixture("train")
    prep = Preprocessor.fit(tr, "MLP", "baseline")
    train = prep.transform(tr, "train")
    batches = train.batches
    orders = []

    def track_batches(**kwargs):
        order = []
        for batch in batches(**kwargs):
            order.extend(batch.row_ids.tolist())
            yield batch
        orders.append(tuple(order))

    monkeypatch.setattr(train, "batches", track_batches)
    models, _ = fit_ensemble(prep, train, epochs=1, batch_size=4)
    assert len(models) == len(set(orders)) == len(set(member_seeds(88))) == 5
    assert all(sorted(order) == list(range(len(tr))) for order in orders)
    assert set(member_seeds(88)).isdisjoint(member_seeds(89))
    weights = [next(model.parameters()) for model in models]
    assert len({w.data_ptr() for w in weights}) == 5
    assert all(not torch.equal(w, weights[0]) for w in weights[1:])
    again, _ = fit_ensemble(prep, train, epochs=1, batch_size=4, n_members=1)
    torch.testing.assert_close(again[0].state_dict(), models[0].state_dict())
    assert orders[-1] == orders[0]
    for invalid in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="n_members"):
            member_seeds(88, invalid)
