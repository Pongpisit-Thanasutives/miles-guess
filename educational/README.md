# PM2.5 regression: EDL and deep ensembles

Train six PyTorch models on **your daily PM2.5 station data**, tune on unseen validation stations, and evaluate a frozen model or ensemble on unseen test stations. This `educational/` directory adapts the supplied deterministic backbones and evidential output pattern. Install it independently as `pm25-edl-edu` to use the `pm25_edl` API, or install it with the main MILES-GUESS package. Both routes use the same source files. No station observations or fitted research models were supplied. The notebooks read your CSVs. Small schema fixtures are used only for software checks.

**Start here:** [file-by-file guide](FILES.md) · [model, scores and scientific interpretation](METHODS.md) · [test evidence and limits](VALIDATION.md).

## Install on Python 3.11 (CPU)

Extract the MILES-GUESS archive and open a Conda terminal inside **`educational/`**, containing this README, `pyproject.toml` and `src/pm25_edl/`. The educational source archive can also be extracted and used on its own. Create a fresh environment:

```shell
conda create --no-default-packages --override-channels -c conda-forge -n pm25-edl python=3.11 pip -y
conda activate pm25-edl
```

Run **one** command for your platform. The pinned versions include PyTorch 2.14.1, NumPy 2.4.6, Optuna 5.0.0, Matplotlib 3.11.2 and JupyterLab 4.6.6. A CPU build of PyTorch is explicitly selected on Windows and Linux; macOS uses its native wheel.

| Platform | Editable install |
|---|---|
| macOS 14+ (native Apple Silicon, not Intel/Rosetta) | `python -m pip install -r requirements/optuna-cpu/macos-py311.txt -e ".[optuna,notebooks]"` |
| Windows x86-64 | `python -m pip install -r requirements/optuna-cpu/windows-py311.txt -e ".[optuna,notebooks]"` |
| Linux x86-64, compatible glibc | `python -m pip install -r requirements/optuna-cpu/linux-py311.txt -e ".[optuna,notebooks]"` |

Run `python -m pip check`, then `python -m jupyter lab` from this directory. Open [notebooks/edl/](notebooks/edl/) for evidential regression or [notebooks/ensemble/](notebooks/ensemble/) for a Gaussian deep ensemble. Select this environment's kernel; in a notebook, `import sys; print(sys.executable)` shows which interpreter you are using. No ECHO, Weights & Biases or remote account is used.

For an existing compatible CPU PyTorch environment, run `python -m pip install -e ".[optuna]"` here for the educational library and Optuna, or use `.[optuna,notebooks]` to include Jupyter tools. Plain `python -m pip install -e .` installs the educational runtime without Optuna or notebook extras. These commands install only the `pm25_edl` implementation; they do not install `mlguess`. The pinned profiles above include the full CPU notebook stack.

The combined installation remains available from the **main project directory** with `python -m pip install -e ".[educational]"`. It provides both `mlguess` and `pm25_edl`; use the main README's platform commands for that route.

## Choose or switch installation routes

Use one distribution per environment because `miles-guess` and `pm25-edl-edu`
both provide `pm25_edl` and the `pm25-split` command. A fresh environment needs
no uninstallation. To switch an existing environment from the main package
to educational-only, run `python -m pip uninstall miles-guess` before the
educational install above. To switch back, run `python -m pip uninstall pm25-edl-edu` before installing
the main package. An existing standalone
installation can be updated directly with this directory's installer.

Copy your old `data/` and `runs/` into this directory, or keep them where they
are and set `PM25_DATA_DIR` and `PM25_RUN_DIR` to their absolute paths.
Models use the same `pm25_edl` imports; existing study provenance checks still
apply. Keep existing studies. You can evaluate compatible EDL 0.2.0 and 0.3.0
exports when the split files, scaler and core dependencies match. To extend an
old study, use its original code and environment. Start a new run directory
when changing training code, settings or data. The notebooks locate this directory whether launched here,
from the main project or from a notebook folder.

## Stage 1 — prepare or reuse saved data

**If you already have your three files**, put `train.csv`, `val.csv`, and `test.csv` in `data/splits/` relative to this directory, or set `PM25_DATA_DIR` to their directory. Do not repartition or re-impute trusted pre-split CSVs. Audit them once:

```shell
pm25-split audit data/splits
```

The audit prints row and station counts, observed-target counts, dates, file hashes and the raw CMAQ source-sum discrepancy (among comparable rows). It flags differences outside absolute tolerance 0.0001 plus relative tolerance 0.00001 without changing inputs. Check mismatches before comparing feature options. The splits must have disjoint station IDs. This checks numeric values and station membership; it cannot certify that an externally imputed or preprocessed file was created without leakage.

**If starting from raw observations**, split stations by region first and save exactly the three files. Validation size is a fraction of stations remaining after reserving test stations. Single-station regions remain in training in stratified draws. Use `--test-region NAME` for a geographical test holdout. To reproduce your original imputation, pass your importable function; it receives only the training frame:

```shell
pm25-split create raw_station_days.csv data/splits --seed 51 --test-size 0.2 --val-size 0.2 --train-imputer fill_missing_val:fill_missing_values
```

The referenced imputer was not attached; no replacement method is assumed. Omit the argument if training observations are complete. When missing training labels cannot be filled, the operation stops. Validation/test labels are never filled. Use a new output directory rather than overwriting a saved split.

| Input group | Columns |
|---|---|
| Identifiers | `date` (one calendar day), `stcode` (string; leading zeros retained), `region5` |
| CMAQ / AOD | `cmaq_pm25`, `cmaq_pm25_bb`, `cmaq_pm25_anthro`, `cmaq_pm25_othr`, `aod` |
| WRF (always used) | `wrf_pbl`, `wrf_temp`, `wrf_wspd`, `wrf_rh` |
| Static (always used) | `population`, `elevation`, `builtup`, `rice`, `forest`, `minor_road_length`, `major_road_length` |
| Training only | `pm25_filled` is the label; `pm25_fill_n_neighbors` is ignored if present |
| Validation / test only | `pm25` contains observations or NaN. Predictions are saved for every input row; scores use only finite observed values. |

Inputs used by a model must be finite; duplicate station-day keys are errors. Train target statistics use the actual supplied filled training labels. Feature/target scalers are fitted on training data only. To prevent leakage, verify that upstream predictor construction (including “static” variables and any imputed predictors) used only information available at prediction time.

## Stages 2 and 3 — deep ensembles

All six backbones support both tuning strategies. Keep the model, feature option, splits, outer seeds and study root consistent throughout. Each two-stage model requires `at-bb` or `at-bb-aod`. No additional installation is needed.

**Multi-objective alternative:** start with [Pareto tuning](notebooks/ensemble/hpt_multi.ipynb), then [evaluate the saved choice](notebooks/ensemble/final_eval_multi.ipynb). By default each trial maximizes validation R² and minimizes Gaussian-mixture NLL and mean Winkler score. Toggle `OBJECTIVES` to disable metrics or include PITD. Choose TPE with `N_STARTUP_TRIALS` or the Random sampler. Each member still trains and stops independently on Gaussian NLL.

Choose `PARETO_SELECTION` on validation data: `max_r2`, `min_nll`, `min_winkler`, `min_pitd` (enabled metrics only) or `balanced`. The default minimizes NLL when active, otherwise it uses `balanced`. The study writes the full front, trial table and validation choice under `runs_ensemble/multi_objective/` or `PM25_ENSEMBLE_MULTI_RUN_DIR`. Raise `N_TRIALS` to resume to a larger total. Each selected trial has its own fit and evaluation directory. Use the original notebooks below for NLL-only studies.

1. [Hyperparameter tuning](notebooks/ensemble/hpt.ipynb): set `MODEL`, `SEEDS`, `N_MEMBERS` (default 5) and the search space. Each trial fits a **full ensemble** on the same training rows and minimizes validation mixture NLL. At 25 trials and 5 members, this means 125 member fits per outer seed. Raise `N_TRIALS` to resume. Save studies under `runs_ensemble/` or `PM25_ENSEMBLE_RUN_DIR`.
2. [Final evaluation](notebooks/ensemble/final_eval.ipynb): restore the selected settings, fit and freeze the members for every requested seed, then load the test set. Use `REFIT=False` to reuse saved weights. Each evaluation CSV includes individual member means and variances, corrected sources when applicable, predictive intervals, and the aleatoric, epistemic and total variances and SDs. The notebook pools overlapping station-days for one set of plots.
3. [Optional controls](notebooks/ensemble/control_exp.ipynb): after tuning, run noise injection, nested station reduction or region exclusion separately. Each condition uses that seed's selected settings. Change `PM25_ENSEMBLE_CONTROL_DIR` for a new set of outputs.

For the [derivation and interpretation](METHODS.md#deep-ensembles), the distinction between members and outer seeds matters: one ensemble of five members needs **one** outer seed. Repeating it over five outer seeds fits 25 networks per condition, not five.

## Stages 2 and 3 — evidential regression

1. **Choose the model and feature option in advance.** Start with [CNN1D tuning](notebooks/edl/hpt/cnn1d_hpt.ipynb). The first settings cell defaults to `at-bb-aod`, matching your reference. Use the same settings in its [final evaluation notebook](notebooks/edl/final_eval/cnn1d_usage.ipynb). [FILES.md](FILES.md) links all six pairs. You may also set `PM25_FEATURE_OPTION`, `PM25_DATA_DIR`, and `PM25_RUN_DIR` (default `runs/` relative to this directory) before starting Jupyter.
2. **Run the tuning notebook.** It uses `train.csv` and `val.csv` only. It saves an Optuna SQLite study, a CSV with all six training and validation scores for each completed trial, the selected settings and scaler under the seed's study directory (for seed 88, `runs/<ModelName>/<feature-option>/`) relative to this directory. The supplied notebook actually used a **single saved spatial holdout**, not five folds. This edition preserves that design. The default is 25 random trials, up to 100 epochs, patience 10, seed 88. The search also samples `evidential_weight` logarithmically from 0.0001 to 0.1. Only two-stage models with `USE_COSINE_SIMILARITY=True` sample `lambda_sim` from 0.02 to 0.05 in steps of 0.01; set the flag False to disable that penalty. It is always off for single-stage models. For a dry run reduce `PM25_N_TRIALS` and `PM25_MAX_EPOCHS`; use a separate run directory from your research study.
3. **Run the matching final evaluation notebook in a fresh kernel.** It loads the saved choice (no Optuna search), fits with training data and validation early stopping, saves weights/preprocessing, reloads the frozen model, and then opens `test.csv`. Set `REFIT=False` to reload an existing fit. Training predictions and scores against `pm25_filled` are saved as `train_predictions.csv` and `train_scores.csv` in the run's `evaluation/` directory, alongside test predictions and observed-only test metrics. For multiple seeds, a separate `seed_summaries/` folder contains one set of four diagnostic figures (PIT, discard, daily network averages and prediction versus observation) and the aggregated station-day predictions. With one seed the figures sit beside its test predictions. Training scores are calculated at the restored model in evaluation mode. Test scores and plots are for reporting: do not use them to choose the architecture, feature set or tuning budget.

**Continue a saved study:** keep the same data, code and run directory, increase `N_TRIALS` (or `PM25_N_TRIALS`) from 25 to 50, and rerun the HPT notebook. The existing `study.sqlite3` is reused; only the missing 25 completed trials are added. `trials.csv` is a score export, not a substitute for the database. Older studies from before this changed search space require a new run directory and remain intact.

| CMAQ feature option | Single stage | Two stage |
|---|---|---|
| `baseline` | Total CMAQ only, plus WRF/static | Not defined for corrections to *individual* source priors |
| `at-bb` | Three individual CMAQ sources, plus WRF/static | Same; each head corrects its own source |
| `at-bb-aod` | `at-bb` + AOD | Same |

Keep the same station split when comparing architectures or feature sets. For instance, compare all six on `at-bb` or all six on `at-bb-aod`; use the three single-stage `baseline` runs as true total-only references. A fair comparison among feature options may also require restricting all to identical dates/stations with available predictors.

## Run the same experiment across seeds

Choose the same seed list in the HPT and final evaluation notebooks (for example, `PM25_SEEDS=88,89,90` in the environment). There are two distinct designs:

* **Fixed stations:** point `PM25_DATA_DIR` at one existing split and use `PM25_SPLIT_MODE=fixed`. This repeats tuning and fitting on the *same* stations; seed variation describes optimization variability.
* **Repeated station splits:** from raw observations, create one disjoint train/validation/test split per seed. Set `PM25_DATA_DIR` to the parent and `PM25_SPLIT_MODE=seeded`. Scores now vary with station assignment as well as tuning and fitting. Do not treat the resulting seed scores as independent test observations.

```shell
pm25-split create raw_station_days.csv data/repeated --seeds 88,89,90 --train-imputer fill_missing_val:fill_missing_values
```

Use your own imputer where training observations are missing. Supply the same feature option, split location, run root and seed list at each stage. Tuning fits a scaler on that seed's training split only. Each seed has its own study and fitted model; final evaluation reports per-seed scores and their variation. The seed-88 study keeps the original path; other seeds use `runs/seed_<N>/<ModelName>/<feature-option>/`.

## Customize the search from a notebook

Inspect the defaults for the model you selected, then override only the settings you want:

```python
from pm25_edl.tuning import default_search_space, run_study

print(default_search_space("TwoStageMLP"))
space = {"hh1": [16, 32, 64], "hh2": 32, "threshold": 0.0}
study = run_study("data/splits", "runs_custom/TwoStageMLP/at-bb",
                  model_name="TwoStageMLP", feature_option="at-bb",
                  search_space=space, seed=88)
```

Lists specify candidates, scalar widths pin that parameter, and `threshold` always stays fixed. Use `search_space` with either the single-objective tuner or `pm25_edl.multi_obs_tuning.run_study`; place them in separate directories. For the latter, inspect the validation Pareto front and use its own `load_best` to choose a member before evaluating on test data.

## Multi-objective tuning and evaluation

| Stage | Example for CNN1D | What it saves |
|---|---|---|
| Tune on train/validation only | [CNN1D multi-objective HPT](notebooks/edl/hpt_multi/cnn1d_multi_hpt.ipynb) | One SQLite study per seed, full trial table, Pareto front, default representative and your validation choice |
| Refit/load, then evaluate | [CNN1D multi-objective final evaluation](notebooks/edl/final_eval_multi/cnn1d_multi_usage.ipynb) | Per-seed train/test predictions and scores; one set of figures after aligning station-days across seeds |

Both folders contain a notebook for each of the six models. In HPT, edit `SEARCH_SPACE`, `SAMPLER` (`"tpe"` by default or `"random"`), `N_STARTUP_TRIALS` (TPE only), `OBJECTIVES`, `PIT_BINS` and `PARETO_SELECTION`. Both tuners print their effective model-specific search space before Optuna runs. For example:

```python
OBJECTIVES = {"r2": False, "nll": True, "mean_winkler": True, "pitd": True}
SAMPLER = "tpe"
N_STARTUP_TRIALS = 10
PARETO_SELECTION = "balanced"
```

By default, maximize validation R² and minimize NLL and mean Winkler. PITD is available to minimize. Choose any nonempty subset; all six metrics are still recorded. Use `min_nll`, `max_r2`, `min_winkler`, `min_pitd` (requires that objective) or `balanced`. Balanced weights the range-normalized active objectives equally. Set the rule before inspecting test results. Tuning saves it in `validation_choice.json`; leaving it as `None` in evaluation and controls reuses that choice. If no choice exists, the default is minimum NLL when enabled, otherwise balanced. Changes to sampler, active objectives, TPE startup, search space or PIT binning require a new study directory. To extend an otherwise identical study, increase `N_TRIALS`. Default multi-objective runs use `runs/multi_objective/` (`PM25_MULTI_RUN_DIR`).

In both evaluation workflows, `MIN_SEED_COVERAGE=1` keeps all test station-days, using available seeds equally for each. Set it to 2 to show only repeated test predictions or to the number of seeds for complete overlap. The exported `n_seeds` records coverage for every point. Per-seed metrics remain separate. The daily ribbons show pointwise variation for a typical station, not a confidence interval for the daily network mean.

## Run the uncertainty controls

Open [single-objective controls](notebooks/edl/control_exp/uncertainty_controls_single.ipynb) or [multi-objective controls](notebooks/edl/control_exp/uncertainty_controls_multi.ipynb) after tuning. Both load each seed's own saved settings. Run setup and then A, B or C independently. Each experiment has a progress bar, saves predictions/rosters and reports the mean and sample SD across seeds for each condition. A runs all requested training-noise SDs per seed. B runs all requested station-removal fractions per seed and reports the realized retained fraction. Include zero explicitly if you want a clean reference in A or B; five seeds and three distinct noise levels give 15 fits. C takes a list of regions and compares each excluded-region fit with one full-training reference per seed on identical regional test rows. Change the controls output path to rerun a completed experiment. A fixed-hyperparameter holdout is not evidence the region was unseen during tuning; for that claim, tune without the region as well. See [METHODS.md](METHODS.md) for the sampling, imputation and uncertainty interpretation.

## Compare baseline with at-bb

Use the same train/validation/test station assignments and the same outer seeds for both inputs. DB is the default; MLP and CNN1D also support both inputs. The two-stage models require source information, so they cannot run this comparison.

| Question | Notebook and settings |
|---|---|
| What changes when the input changes but the baseline settings stay fixed? | Run baseline HPT per seed, then [fixed EDL](notebooks/edl/feature_comp/fixed_hyperparameters.ipynb) or [fixed ensemble](notebooks/ensemble/feature_comp/fixed_hyperparameters.ipynb). For EDL choose `MODE="single"` or `"multi"`. The ensemble uses the saved member count and seeds. |
| Does the result depend on EDL regularization? | [Evidential weight sensitivity](notebooks/edl/feature_comp/evidential_weight_sensitivity.ipynb): set `EVIDENTIAL_WEIGHTS` to one or more prespecified nonnegative values, e.g. `[0, 0.001, 0.01]`. Zero disables the penalty. The same list applies to both inputs and every seed. |
| What can each feature set achieve when tuned separately? | Run the original HPT and final evaluation pair twice, once per feature set. Enable `CHECK_SEPARATE` in the fixed notebook to compare completed trial counts, search spaces, sampler, objectives, validation selection rule and other study settings. Changes in this comparison reflect both features and selected hyperparameters. |

The original loader verifies the **baseline** study against its own hashes and train/validation files. Only settings transfer. Each fit uses new weights and a train-only scaler in the required feature order. For DB the temporal input changes from five to seven channels; the seven static features remain fixed. Early stopping may restore different epochs. This design favors the baseline's tuning context; do not select a penalty or a seed from the test results.

Outputs go to `feature_comparisons/<mode>/<model>/<experiment>/` (override the base with `PM25_COMPARISON_DIR`). Use a fresh output directory for a new run. In each `seed_<n>/<condition>/<feature>/`, `condition.json` records the original study selection under `source` and the actual feature option, inputs and settings at top level. The fit, scaler, validation history and station-day predictions are saved beside it. Inspect `paired_differences.csv` for **at-bb minus baseline**, and `paired_summary.csv` for the mean, sample SD and number of seeds. The score and uncertainty summaries use observed test rows only; the CSVs retain predictions even when an observation is missing.

## Map a frozen model

Open [daily prediction and uncertainty mapping](notebooks/mapping/predict_maps.ipynb). Choose `SOURCE` (`fixed`, `evidential_weight` or `final_eval`), `MODE` (`single`, `multi` or `ensemble`), seed and months. Set `GRID_ROOT` to the parent of `cmaq/` and `wrf/`, and `LAND_USE` to the seven-channel `lu_data.npy`. For DB/CNN1D supply the previous month's files for 12 days of causal context, including across years. When both previous files are absent the notebook warns and starts a new sequence. A grid with missing required inputs yields NaN at those pixel-days, except that missing elevation becomes zero as in the original notebook.

The mapper keeps the source grid order and writes four daily float32 arrays per month and feature set under `maps/`. The prediction is in µg/m³; the aleatoric, epistemic and total **variances** are in (µg/m³)². The preview uses standard deviations. These are pointwise uncertainties, not the uncertainty of an area average. For the original 1,935 × 1,440 grid, allow about 1.29 GiB per 31-day month per feature set. Reduce pixel batch size or days per chunk for less memory use. No LightGBM or new packages are required.

## Verify the installation

For the educational-only installation, run from this directory:

```shell
python -m pm25_edl.verification
python -m pip install -e ".[optuna,test]"
python -m pytest -q tests
```

For end-to-end checks with explicitly generated schema fixtures and a small training budget, see [VALIDATION.md](VALIDATION.md). Research notebooks do not silently create or substitute data.
