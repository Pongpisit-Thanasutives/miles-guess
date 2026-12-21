"""Check raster predictions against the independent station evaluation pipeline."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from pm25_edl.ensemble import predict_ensemble
from pm25_edl.mapping import map_months
from pm25_edl.nn_data import Preprocessor
from pm25_edl.nn_models import build_model
from pm25_edl.nn_training import predict_frame
from schema_fixture import station_fixture


def _grids(root):
    """Two adjacent months across a year boundary. Keep independent source fields."""
    rng = np.random.default_rng(42)
    bb, anthro, other = rng.integers(0, 4, (3, 62, 2, 3)) + np.array([5, 7, 4])[:, None, None, None]
    cmaq = np.stack([bb + anthro + other, anthro + other, bb + other], axis=1)
    wrf = rng.normal(size=(62, 4, 2, 3)) + np.array([65, 4, 25, 12])[None, :, None, None]
    land = rng.uniform(2, 14, (7, 2, 3))
    land[1, 0, 0] = np.nan   # missing elevation -> zero
    land[4, 1, 2] = np.nan   # missing road data -> exclude this pixel
    wrf[29, 1, 1, 0] = np.nan  # split just before the month boundary
    wrf[36, 0, 0, 2] = np.nan  # split within a chunk
    np.save(root / "lu.npy", land)
    for kind, field in (("cmaq", cmaq), ("wrf", wrf)):
        for year, month, days in (("2020", "dec", slice(0, 31)), ("2021", "jan", slice(31, 62))):
            path = root / kind / year
            path.mkdir(parents=True)
            np.save(path / f"{month}_{year}.npy", field[days])

    # Reconstruct the equivalent station-day table without any map utilities.
    data = []
    dates = pd.date_range("2020-12-01", periods=62)
    for i, j in np.ndindex(2, 3):
        pop, ele, built, minor, major, rice, forest = land[:, i, j]
        rh, speed, temp, pbl = wrf[:, :, i, j].T
        data.append(pd.DataFrame(dict(
            stcode=f"{i}-{j}", date=dates, region5="A", i=i, j=j,
            cmaq_pm25=cmaq[:, 0, i, j], cmaq_pm25_bb=bb[:, i, j],
            cmaq_pm25_anthro=anthro[:, i, j], cmaq_pm25_othr=other[:, i, j],
            wrf_rh=rh, wrf_wspd=speed, wrf_temp=temp, wrf_pbl=pbl,
            population=pop, elevation=np.nan_to_num(ele), builtup=built, rice=rice,
            forest=forest, minor_road_length=minor, major_road_length=major,
        )))
    return pd.concat(data, ignore_index=True).dropna().reset_index(drop=True)


@pytest.mark.parametrize("name,option,members", [
    ("DB", "baseline", 0), ("DB", "at-bb", 0), ("DB", "at-bb", 3),
    ("CNN1D", "baseline", 1), ("MLP", "at-bb", 0),
])
def test_grid_matches_station_pipeline(tmp_path, name, option, members):
    table = _grids(tmp_path)
    prep = Preprocessor.fit(station_fixture("train"), name, option)
    torch.manual_seed(931)
    models = [build_model(name, gaussian=bool(members), **prep.model_kwargs)
              for _ in range(members or 1)]
    paths = map_months(models, prep, grid_root=tmp_path, land_use=tmp_path / "lu.npy",
                       output_dir=tmp_path / "out", months=["2021-01"], batch_size=2,
                       days_per_chunk=5, progress=False, provenance={"seed": 931})["2021-01"]
    meta = json.loads((paths["pred"].parent / "metadata.json").read_text())
    assert meta["prior_days"] == (0 if name == "MLP" else 12)
    assert meta["provenance"] == {"seed": 931}
    split = prep.transform(table, "predict")
    pred = predict_ensemble(models, split) if members else predict_frame(models[0], split)
    jan = table[table.date.dt.month == 1]
    for key, path in paths.items():
        values = pred.pred if key == "pred" else pred[key.replace("_variance", "_std")]**2
        expected = np.full((31, 2, 3), np.nan)
        expected[jan.date.dt.day-1, jan.i, jan.j] = values.loc[jan.index]
        actual = np.load(path)
        assert actual.dtype == np.float32
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)


def test_cold_start_and_grid_checks(tmp_path):
    _grids(tmp_path)
    prep = Preprocessor.fit(station_fixture("train"), "DB", "baseline")
    model = build_model("DB", **prep.model_kwargs)
    options = dict(grid_root=tmp_path, land_use=tmp_path / "lu.npy", output_dir=tmp_path / "out",
                   months=["2020-12"], days_per_chunk=31, progress=False)
    with pytest.warns(RuntimeWarning, match="preceding grids"):
        paths = map_months([model], prep, **options)
    assert json.loads((paths["2020-12"]["pred"].parent / "metadata.json").read_text())["prior_days"] == 0
    with pytest.raises(FileExistsError):
        map_months([model], prep, **options)
    np.save(tmp_path / "wrf/2021/jan_2021.npy", np.zeros((30, 4, 2, 3)))
    options["months"] = ["2021-01"]
    with pytest.raises(ValueError, match="day, channel"):
        map_months([model], prep, **options)
    assert not (tmp_path / "out/2021-01").exists()
