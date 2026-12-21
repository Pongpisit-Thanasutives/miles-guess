"""Read frozen station models once for comparisons and gridded inference."""
import json
from pathlib import Path

import torch

from . import ensemble, final_eval
from .control_exp import load_control_settings
from .nn_data import Preprocessor
from .nn_models import build_gaussian_model, build_model
from .nn_training import member_seeds


def _restore(fit, record, config):
    """Verify the model contract and return CPU models in evaluation mode."""
    prep = Preprocessor.load(fit / "preprocessor.json")
    if (prep.model_name, prep.feature_option) != (config["model_name"], config["feature_option"]):
        raise ValueError("Frozen scaler belongs to a different model or feature set.")
    options = config["fit_kwargs"]
    gaussian = "n_members" in options
    states = torch.load(fit / "model.pt", map_location="cpu", weights_only=True)
    if gaussian:
        seeds = list(member_seeds(options["seed"], options["n_members"]))
        if len(states) != len(seeds) or record["member_seeds"] != seeds:
            raise ValueError("Member count or seeds disagree with the selected ensemble.")
    else:
        states = [states]
    build = build_gaussian_model if gaussian else build_model
    models = []
    for state in states:
        model = build(prep.model_name, **prep.model_kwargs, **config["model_kwargs"])
        # state_dict includes the physical target transformation as buffers.
        for key in ("target_mean", "target_scale"):
            if not torch.equal(state[key], getattr(model, key)):
                raise ValueError("Model and preprocessor disagree on the target transformation.")
        model.load_state_dict(state)
        models.append(model.eval())
    provenance = dict(config, weights_sha256=record["weights_sha256"],
                      scaler_sha256=record["scaler_sha256"])
    return models, prep, provenance


def load_comparison_fit(directory):
    """Load one self-contained feature comparison, without opening any station data."""
    root = Path(directory)
    config_path = root / "condition.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    fit = root / "fit"
    record = final_eval._checked_record(root, fit, config["fit_kwargs"]["seed"],
                                        final_eval._digest(config_path))
    return _restore(fit, record, config)


def load_final_fit(split_dir, run_dir, *, model_name, feature_option, seed,
                   mode="single", selection=None):
    """Map an existing final-evaluation fit; no training, trial changes or test reads.

    mode is 'single' or 'multi' for EDL, or 'ensemble'. For 'multi' use
    the same validation selection as the final-evaluation notebook.
    """
    run = Path(run_dir)
    best = load_control_settings({seed: split_dir}, {seed: run}, model_name=model_name,
                                 feature_option=feature_option, mode=mode, selection=selection)[seed]
    workflow = ensemble if mode == "ensemble" else final_eval
    record = workflow.freeze_fit(split_dir, run, best, seed=seed, refit=False)
    fit = final_eval.result_directory(run, best) / "fit"
    return _restore(fit, record, dict(best, mode=mode))
