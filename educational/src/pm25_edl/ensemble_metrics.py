"""Moments and predictive scores for equally weighted Gaussian ensembles.

All inputs here are in physical PM2.5 units. The predictive distribution is a
mixture, generally not Gaussian. Keep its components to score it and invert its
CDF directly, rather than approximating it by a single moment-matched normal.
"""
import numpy as np
import pandas as pd
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri

from .metrics import _coverage, _observed, pit_deviation


def mixture_moments(means, variances):
    """Return mean, aleatoric, epistemic and total variance for arrays [M, ...].

    Condition on a uniformly selected member at a fixed input. The law of
    total variance gives E[Var(Y | member)] + Var(E[Y | member]). These are
    the moments of this finite mixture, so divide by M, not M-1. With M=1
    there is zero measurable disagreement, not proof of zero model uncertainty.
    """
    mu, var = np.asarray(means, dtype=float), np.asarray(variances, dtype=float)
    if mu.shape != var.shape or not mu.ndim or not mu.size:
        raise ValueError("Means and variances must have the same nonempty shape [M, ...].")
    if not (np.isfinite(mu).all() and np.isfinite(var).all() and (var >= 0).all()):
        raise ValueError("Expected finite means and finite nonnegative variances.")
    mean = mu.mean(axis=0)
    aleatoric = var.mean(axis=0)
    # Center before squaring to avoid subtracting large, nearly equal moments.
    epistemic = np.mean((mu - mean)**2, axis=0)
    return mean, aleatoric, epistemic, aleatoric + epistemic


def combine_members(frames):
    """Pool physical member predictions, requiring the same station-days in order."""
    frames = list(frames)
    if not frames:
        raise ValueError("Supply at least one ensemble member.")
    first = frames[0]
    ids = ["date", "stcode", "region5"]
    for m, frame in enumerate(frames):
        missing = set(ids + ["pred", "variance"]) - set(frame)
        if missing:
            raise ValueError(f"Member {m}: missing {sorted(missing)}.")
        if "gamma" in frame and not np.allclose(frame.gamma, frame.pred, rtol=2e-6, atol=1e-6):
            raise ValueError(f"Member {m}: gamma and pred must agree.")
    labels = [k for k in ("pm25", "pm25_filled") if k in first]
    out = first[ids + labels].reset_index(drop=True).copy()
    if out.empty or out[ids].isna().any().any() or out.duplicated(["stcode", "date"]).any():
        raise ValueError("Expected one identified prediction per station-day.")
    sources = ["s_corrected_cmaq_pm25_" + k for k in ("bb", "anthro", "othr")]
    if not any(k in first for k in sources):
        sources = []
    for m, frame in enumerate(frames):
        if ([k for k in ("pm25", "pm25_filled") if k in frame] != labels
                or not out.equals(frame[ids + labels].reset_index(drop=True))):
            raise ValueError(f"Member {m}: station-day, region or target alignment differs.")
        if {k for k in frame if k.startswith("s_corrected_")} != set(sources):
            raise ValueError(f"Member {m}: inconsistent corrected sources.")
        if sources:
            values = frame[sources].to_numpy(dtype=float)
            if not (np.isfinite(values).all() and (values >= 0).all()
                    and np.allclose(values.sum(axis=1), frame.pred, rtol=2e-6, atol=1e-6)):
                raise ValueError(f"Member {m}: corrected sources must be nonnegative and sum to pred.")

    means = np.stack([f.pred.to_numpy(dtype=float) for f in frames])
    variances = np.stack([f.variance.to_numpy(dtype=float) for f in frames])
    mean, al, ep, total = mixture_moments(means, variances)
    if (variances <= 0).any():
        raise ValueError("Gaussian member variances must be strictly positive.")
    if sources:
        # Sum the exported means of the three sources in their original order.
        # This equals the mean of member totals up to floating-point rounding.
        corrected = np.mean([f[sources].to_numpy(dtype=float) for f in frames], axis=0)
        out[sources] = corrected
        mean = corrected.sum(axis=1)
    out["pred"] = out["gamma"] = mean
    for name, v in (("aleatoric", al), ("epistemic", ep), ("total", total)):
        out[name + "_variance"] = v
        out[name + "_std"] = np.sqrt(v)
    components = {}
    for m, (mu, var) in enumerate(zip(means, variances)):
        components[f"member_{m}_mean"] = mu
        components[f"member_{m}_variance"] = var
    return pd.concat([out, pd.DataFrame(components)], axis=1)


def _components(frame):
    """Read means and SDs in [M, rows] order, including after CSV round trips."""
    columns = [k for k in frame if k.startswith("member_")]
    n = len(columns) // 2
    means = [f"member_{i}_mean" for i in range(n)]
    variances = [f"member_{i}_variance" for i in range(n)]
    if not n or sorted(columns) != sorted(means + variances):
        raise ValueError("Expected paired member_0_mean, member_0_variance, ... columns.")
    mu = frame[means].to_numpy(dtype=float).T
    var = frame[variances].to_numpy(dtype=float).T
    if not (np.isfinite(mu).all() and np.isfinite(var).all() and (var > 0).all()):
        raise ValueError("Expected finite Gaussian means and positive finite variances.")
    return mu, np.sqrt(var)


def _lower_quantile(mu, sd, p):
    # The mixture p-quantile lies between the smallest and largest member
    # p-quantiles. Bisect all rows in parallel, bounding error by bracket/2**44.
    bounds = mu + ndtri(p) * sd
    lo, hi = bounds.min(axis=0), bounds.max(axis=0)
    if np.array_equal(lo, hi):
        return lo
    # A probability exactly at a member-weight boundary (e.g. 1/5) can
    # coincide with a flat-looking gap between well separated components.
    # There the rounded CDF loses both tails. Compare their log masses instead.
    k = round(p * len(mu))
    boundary = k > 0 and abs(p * len(mu) - k) <= 4 * np.spacing(float(k))
    for _ in range(44):
        mid = (lo + hi) / 2
        z = (mid - mu) / sd
        below = ndtr(z).mean(axis=0) < p
        if boundary:
            gap = (z >= 0).sum(axis=0) == k
            if gap.any():
                g = z[:, gap]
                log_tail = log_ndtr(-np.abs(g))
                incoming = logsumexp(np.where(g < 0, log_tail, -np.inf), axis=0)
                outgoing = logsumexp(np.where(g >= 0, log_tail, -np.inf), axis=0)
                below[gap] = incoming < outgoing
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return (lo + hi) / 2


def _interval(mu, sd, tail):
    # Reflect the mixture to evaluate both tails without subtracting from one.
    return _lower_quantile(mu, sd, tail/2), -_lower_quantile(-mu, sd, tail/2)


def predictive_interval(frame, *, interval_level=0.90):
    """Central mixture interval for every station-day, including unlabelled inputs."""
    return _interval(*_components(frame), _coverage(interval_level))


def predictive_pit(frame):
    """Arithmetic mean of member CDFs at each finite observed PM2.5 value."""
    obs, y = _observed(frame)
    mu, sd = _components(obs)
    return ndtr((y - mu) / sd).mean(axis=0)


def score_predictions(frame, *, interval_level=0.90, pit_bins=10):
    """Observed-only scores, including mixture NLL and empirical interval coverage."""
    obs, y = _observed(frame)
    mu, sd = _components(obs)
    z = (y - mu) / sd
    # Log of the average density, NOT the average of individual NLLs.
    log_pdf = -0.5 * (np.log(2*np.pi) + z**2) - np.log(sd)
    nll = np.log(len(mu)) - logsumexp(log_pdf, axis=0)
    pit = ndtr(z).mean(axis=0)
    residual = y - mu.mean(axis=0)
    sse, sst = np.dot(residual, residual), np.sum((y - y.mean())**2)
    tail = _coverage(interval_level)
    lo, hi = _interval(mu, sd, tail)
    width = hi - lo
    # The central interval need not be symmetric about the mixture mean.
    winkler = width + (2/tail) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return {
        "n_obs": len(y),
        "r2": float(1 - sse / sst) if sst > 0 else float("nan"),
        "rmse": float(np.sqrt(sse / len(y))),
        "mae": float(np.abs(residual).mean()),
        "nll": float(nll.mean()),
        "mean_winkler": float(winkler.mean()),
        "pitd": pit_deviation(pit, bins=pit_bins),
        "coverage": float(((lo <= y) & (y <= hi)).mean()),
        "mean_width": float(width.mean()),
    }


def score_training_predictions(frame, *, interval_level=0.90, pit_bins=10):
    """Train-only counterpart; finite pm25_filled may include training imputations."""
    if "pm25_filled" not in frame:
        raise ValueError("Training scoring requires 'pm25_filled'.")
    training = frame.drop(columns=["pm25"], errors="ignore").rename(columns={"pm25_filled": "pm25"})
    return score_predictions(training, interval_level=interval_level, pit_bins=pit_bins)
