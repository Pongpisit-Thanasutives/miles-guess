"""The split CLI and both notebook stages must resolve the same experiment."""
import json

import pandas as pd
import pytest

pytest.importorskip("torch")
from pm25_edl.nn_data import load_split, validate_disjoint_stations
from pm25_edl.seeds import parse_seeds, run_for_seed, split_for_seed
from pm25_edl.split_cli import main
from schema_fixture import station_fixture


def test_seed_values_and_run_paths(tmp_path):
    assert parse_seeds("88, 89, 90") == parse_seeds([88, 89, 90]) == (88, 89, 90)
    assert parse_seeds(42) == (42,)
    for invalid in ("", "88,88", "1.1", "-1", [True], [2**32]):
        with pytest.raises(ValueError):
            parse_seeds(invalid)
    assert run_for_seed(tmp_path, "MLP", "baseline", 88) == tmp_path / "MLP/baseline"
    assert run_for_seed(tmp_path, "MLP", "baseline", 89) == tmp_path / "seed_89/MLP/baseline"


def test_seeded_split_cli_reproducible_and_separate(tmp_path):
    # Construct raw observations with enough distinct stations for each region.
    base = station_fixture("train").rename(columns={"pm25_filled": "pm25"})
    raw = pd.concat([base.assign(stcode=base.stcode + str(i)) for i in range(8)])
    csv = tmp_path / "raw.csv"
    raw.to_csv(csv, index=False)
    for target in ("splits", "repeat"):
        main(["create", str(csv), str(tmp_path / target), "--seeds", "88,89"])
    stations = {}
    for seed in (88, 89):
        split = split_for_seed(tmp_path / "splits", seed)
        assert split == tmp_path / "splits" / f"seed_{seed}"
        report = json.loads((split / "split_seed.json").read_text())
        assert report["seed"] == seed
        frames = []
        for role in ("train", "val", "test"):
            assert (split / f"{role}.csv").read_bytes() == (
                tmp_path / "repeat" / f"seed_{seed}" / f"{role}.csv").read_bytes()
            frames.append(load_split(split, role))
        validate_disjoint_stations(*frames)
        stations[seed] = set(frames[-1].stcode)
    assert stations[88] != stations[89]
    with pytest.raises(FileExistsError):
        main(["create", str(csv), str(tmp_path / "splits"), "--seeds", "87,88"])
    assert not (tmp_path / "splits/seed_87").exists()


def test_fixed_vs_seeded_split_resolution(tmp_path):
    # HPT only requires train and validation; no test.csv needed.
    for filename in ("train.csv", "val.csv"):
        (tmp_path / filename).touch()
    assert split_for_seed(tmp_path, 88) == split_for_seed(tmp_path, 89) == tmp_path
    (tmp_path / "seed_42").mkdir()
    with pytest.raises(ValueError, match="Both"):
        split_for_seed(tmp_path, 89)
    assert split_for_seed(tmp_path, 89, mode="fixed") == tmp_path
    with pytest.raises(FileNotFoundError, match="seed_89"):
        split_for_seed(tmp_path, 89, mode="seeded")
