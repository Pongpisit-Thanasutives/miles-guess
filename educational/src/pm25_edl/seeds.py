"""Resolve experiment seeds and saved split/study paths across all notebook stages."""
import json
from numbers import Integral
from pathlib import Path


def _seed(value):
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdecimal():
        value = int(value.strip())
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < 2**32:
        raise ValueError("Seeds must be integers between 0 and 2**32 - 1.")
    return int(value)


def parse_seeds(value):
    """Accept a single integer, a sequence of integers, or e.g. '88,89,90'."""
    if isinstance(value, str):
        value = value.split(",")
    elif isinstance(value, Integral):
        value = [value]
    seeds = tuple(_seed(item) for item in value)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Specify at least one seed and no duplicates.")
    return seeds


def split_for_seed(base, seed, *, mode="auto"):
    """Locate a fixed split or one created with pm25-split create --seeds.

    auto accepts *one* layout, without falling back if a requested seed is
    missing. Check only train/validation paths, so HPT need never access test.
    """
    base, seed = Path(base), _seed(seed)
    if mode not in {"auto", "fixed", "seeded"}:
        raise ValueError("Split mode must be auto, fixed or seeded.")
    if mode == "auto":
        fixed = any((base / name).exists() for name in ("train.csv", "val.csv"))
        seeded = any(p.is_dir() and p.name[5:].isdecimal() for p in base.glob("seed_*"))
        if fixed and seeded:
            raise ValueError("Both split layouts exist. Choose mode='fixed' or 'seeded'.")
        mode = "seeded" if seeded else "fixed"
    split = base if mode == "fixed" else base / f"seed_{seed}"
    if not all((split / name).is_file() for name in ("train.csv", "val.csv")):
        raise FileNotFoundError(f"Missing train.csv or val.csv in {split} (mode={mode}).")
    manifest = split / "split_seed.json"
    if mode == "seeded" and manifest.is_file():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved["seed"] != seed:
            raise ValueError(f"Stored split seed does not match requested seed {seed}: {split}")
    return split


def run_for_seed(base, model_name, feature_option, seed):
    """Keep the reference seed 88 layout; all other study roots are isolated."""
    seed = _seed(seed)
    root = Path(base)
    if seed != 88:
        root = root / f"seed_{seed}"
    return root / model_name / feature_option
