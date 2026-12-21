"""Stream monthly CMAQ, WRF and land-use rasters through a frozen PM2.5 fit.

Each pixel is one station. Calendar days, never neighboring pixels, form its
sequence. Maps retain the source raster's row/column order and spatial extent.
"""
import calendar
from datetime import date, timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import torch
from tqdm.auto import tqdm

from .nn_data import STATIC, WRF
from .nn_models import MODELS


_MAPS = ("pred", "aleatoric_variance", "epistemic_variance", "total_variance")
_LAND = ("population", "elevation", "builtup", "minor_road_length", "major_road_length",
         "rice", "forest")
_WEATHER = ("wrf_rh", "wrf_wspd", "wrf_temp", "wrf_pbl")
_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()


def _monthly_inputs(root, day, shape, *, optional=False):
    year = str(day.year)
    name = f"{_MONTHS[day.month - 1]}_{year}.npy"
    paths = [root / kind / year / name for kind in ("cmaq", "wrf")]
    if optional and not any(p.exists() for p in paths):
        warnings.warn(f"No preceding grids for {name}; starting a new time series.",
                      RuntimeWarning, stacklevel=3)
        return None
    arrays = []
    for path, channels in zip(paths, (3, 4)):
        arr = np.load(path, mmap_mode="r")
        expected = (calendar.monthrange(day.year, day.month)[1], channels, *shape)
        if arr.shape != expected:
            raise ValueError(f"{path}: expected {expected} (day, channel, row, column), got {arr.shape}.")
        arrays.append(arr)
    return arrays


def _static_tile(land, rows, cols, mean, scale):
    # The two road layers precede rice and forest on disk, but follow them in STATIC.
    tile = land[:, rows, cols]
    x = np.empty((tile.shape[1] * tile.shape[2], len(STATIC)), np.float32)
    for j, key in enumerate(STATIC):
        x[:, j] = tile[_LAND.index(key)].reshape(-1)
    elevation = x[:, STATIC.index("elevation")]
    elevation[np.isnan(elevation)] = 0  # Original mapping convention, elevation only.
    x -= mean[-len(STATIC):]
    x /= scale[-len(STATIC):]
    return x


def _dynamic_tile(inputs, days, rows, cols, mean, scale):
    cmaq, wrf = inputs
    n = len(mean) - len(STATIC)
    # Read only total CMAQ for baseline. No allocation for unused source layers.
    tile = np.asarray(cmaq[days, :n-len(WRF), rows, cols], dtype=np.float32)
    t, c, h, w = tile.shape
    x = np.empty((h*w, t, n), dtype=np.float32)
    raw = tile.reshape(t, c, -1).transpose(1, 2, 0)
    if c == 1:
        x[..., 0] = raw[0]
    else:
        total, no_bb, no_anthro = raw
        x[..., 0] = total - no_bb
        x[..., 1] = total - no_anthro
        x[..., 2] = no_anthro - x[..., 0]
    for j, key in enumerate(WRF, start=c):
        x[..., j] = wrf[days, _WEATHER.index(key), rows, cols].reshape(t, -1).T
    x -= mean[:n]
    x /= scale[:n]
    return x


def _segments(valid):
    """Group pixels with identical valid date ranges; a missing row breaks a run."""
    if valid.all():
        yield 0, valid.shape[1], slice(None)
        return
    edges = np.diff(valid.astype(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
    pixels, starts = np.nonzero(edges == 1)
    _, stops = np.nonzero(edges == -1)
    for lo, hi in np.unique(np.column_stack([starts, stops]), axis=0):
        yield lo, hi, pixels[(starts == lo) & (stops == hi)]


def _moments(models, x, static, device):
    """Tensor counterpart of predict_frame/combine_members; no station DataFrames."""
    model = models[0]
    dynamic = torch.as_tensor(x, device=device)
    fixed = torch.as_tensor(static, device=device)
    if model.dual:
        args = (dynamic, fixed)
    else:
        features = torch.cat([dynamic, fixed[:, None, :].expand(-1, x.shape[1], -1)], dim=-1)
        args = (features if model.seq else features.flatten(0, 1),)

    # pred_physical is already inverse-transformed. Only variances need scale².
    scale2 = model.target_scale.square()
    if model.gaussian:
        means = []
        variance_sum = 0
        for member in models:
            out = member(*args)
            means.append(out.pred_physical)
            variance_sum = variance_sum + out.variance
        # Uniform finite mixture: divisor M, not M - 1. M=1 has zero disagreement.
        ep, pred = torch.var_mean(torch.stack(means), dim=0, correction=0)
        al = variance_sum * (scale2 / len(models))
    else:
        out = model(*args)
        pred = out.pred_physical
        al = out.beta * scale2 / (out.alpha - 1)
        ep = al / out.nu
    result = torch.stack((pred, al, ep, al + ep)).reshape(4, *x.shape[:2]).cpu().numpy()
    if not np.isfinite(result).all() or (result[1:] < 0).any():
        raise FloatingPointError("Invalid physical prediction or predictive variance.")
    return result


def _write_month(folder, models, prep, land, inputs, previous, lookback, batch_size,
                 days_per_chunk, device, progress):
    """Write one month tile by tile. Return before renaming to release Windows mappings."""
    n_days, _, height, width = inputs[0].shape
    outputs = [np.lib.format.open_memmap(folder / f"{k}.npy", mode="w+", dtype=np.float32,
                                         shape=(n_days, height, width)) for k in _MAPS]
    mean = np.asarray(prep.feature_mean, dtype=np.float32)
    scale = np.asarray(prep.feature_scale, dtype=np.float32)
    row_step = max(1, batch_size // width)
    for row in tqdm(range(0, height, row_step), desc=folder.name, unit="tile", disable=not progress):
        rows = slice(row, min(row + row_step, height))
        for col in range(0, width, batch_size):
            cols = slice(col, min(col + batch_size, width))
            shape = (rows.stop - row, cols.stop - col)
            static = _static_tile(land, rows, cols, mean, scale)
            fixed_ok = np.isfinite(static).all(axis=1, keepdims=True)
            if not fixed_ok.any():
                # No usable land cells: avoid reading the monthly weather and CMAQ rasters.
                for dest in outputs:
                    dest[:, rows, cols] = np.nan
                continue
            history = None
            if previous is not None:
                history = _dynamic_tile(previous, slice(-lookback, None), rows, cols, mean, scale)
            for start in range(0, n_days, days_per_chunk):
                days = slice(start, min(start + days_per_chunk, n_days))
                x = _dynamic_tile(inputs, days, rows, cols, mean, scale)
                prefix = 0 if history is None else history.shape[1]
                if prefix:
                    x = np.concatenate((history, x), axis=1)
                # Reuse only the temporal receptive field; never emit context twice.
                history = x[:, -lookback:] if lookback else None
                valid = fixed_ok & np.isfinite(x).all(axis=-1)
                values = np.full((4, len(x), days.stop-start), np.nan, dtype=np.float32)
                for lo, hi, pixels in _segments(valid):
                    if hi <= prefix:
                        continue
                    y = _moments(models, x[pixels, lo:hi], static[pixels], device)
                    values[:, pixels, max(0, lo-prefix):hi-prefix] = y[:, :, max(0, prefix-lo):]
                for dest, channel in zip(outputs, values):
                    dest[days, rows, cols] = channel.T.reshape(-1, *shape)
    for dest in outputs:
        dest.flush()


@torch.inference_mode()
def map_months(models, prep, *, grid_root, land_use, months, output_dir, batch_size=2048,
               days_per_chunk=7, device="cpu", progress=True, provenance=None):
    """Map one EDL fit or a list of Gaussian members using a fitted Preprocessor.

    Supply a sequence of models and month strings, e.g. ['2021-01', '2021-02'].
    Input files: grid_root/{cmaq,wrf}/YYYY/mmm_YYYY.npy plus land_use (7, H, W).
    Files must cover full calendar months on the same grid. Each batch holds at
    most batch_size pixels and days_per_chunk new days, plus causal history.
    For CNN/DB the previous month's tail is read automatically if available.

    Returns {month: {field: path}}. Each float32 array has shape (days, H, W).
    pred is in µg/m³; *_variance is in (µg/m³)². Take square roots of the
    required slices for SDs. Non-finite predictors (except NaN elevation) yield
    NaN on affected days; the next valid day starts a new segment as in training.
    """
    models, months = list(models), list(months)
    if not models or len(models) > 1 and not models[0].gaussian:
        raise ValueError("Supply one EDL model or one or more Gaussian members.")
    if prep.feature_option not in ("baseline", "at-bb"):
        raise ValueError("Grids supply baseline or at-bb only; no AOD channel.")
    if not months or len(set(months)) != len(months):
        raise ValueError("Specify unique months in YYYY-MM format.")
    if any(type(v) is not int or v <= 0 for v in (batch_size, days_per_chunk)):
        raise ValueError("batch_size and days_per_chunk must be positive integers.")
    for model in models:
        if (not isinstance(model, MODELS[prep.model_name]) or model.gaussian != models[0].gaussian
                or model.target_scale.item() != np.float32(prep.target_scale)
                or model.target_mean.item() != np.float32(prep.target_mean)):
            raise ValueError("Use matching models and the frozen training preprocessor.")
        model.to(device).eval()
    lookback = 0
    if models[0].seq:
        backbone = models[0].backbone
        temporal = backbone.temporal if prep.is_db else backbone
        lookback = sum(conv.kernel_size[0] - 1 for conv in temporal.convs)

    land = np.load(land_use, mmap_mode="r")
    if land.ndim != 3 or land.shape[0] != len(STATIC) or min(land.shape[1:]) < 1:
        raise ValueError("Expected land-use array (7, height, width).")
    root, output = Path(grid_root), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {}
    for month in months:
        first = date.fromisoformat(month + "-01")
        dest = output / month
        if dest.exists():
            raise FileExistsError(f"Refusing to overwrite {dest}. Choose a new output directory.")
        inputs = _monthly_inputs(root, first, land.shape[1:])
        previous = (_monthly_inputs(root, first - timedelta(days=1), land.shape[1:], optional=True)
                    if lookback else None)
        metadata = dict(month=month, shape=[len(inputs[0]), *land.shape[1:]], dtype="float32",
                        axes=["day", "row", "column"], grid_root=str(root), land_use=str(land_use),
                        model=prep.model_name, feature_option=prep.feature_option, features=prep.features,
                        method="ensemble" if models[0].gaussian else "edl", n_members=len(models),
                        prior_days=lookback if previous is not None else 0, provenance=provenance,
                        units={k: "µg/m³" if k == "pred" else "(µg/m³)²" for k in _MAPS})
        manifest = json.dumps(metadata, indent=2, allow_nan=False)
        # A partial month must not look like a finished result after interruption.
        with TemporaryDirectory(dir=output) as tmp:
            folder = Path(tmp) / month
            folder.mkdir()
            _write_month(folder, models, prep, land, inputs, previous, lookback, batch_size,
                         days_per_chunk, device, progress)
            (folder / "metadata.json").write_text(manifest, encoding="utf-8")
            folder.rename(dest)
        paths[month] = {k: dest / f"{k}.npy" for k in _MAPS}
    return paths
