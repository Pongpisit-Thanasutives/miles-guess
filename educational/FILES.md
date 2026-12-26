# File-by-file summary

Start with the [installation and workflow](README.md). Use the shared ensemble notebooks below or choose an EDL model’s HPT and final evaluation pair.

## Feature comparisons and mapping

| File | Purpose |
|---|---|
| [Fixed EDL](notebooks/edl/feature_comp/fixed_hyperparameters.ipynb) · [Fixed ensemble](notebooks/ensemble/feature_comp/fixed_hyperparameters.ipynb) | Refit both feature sets with each seed's validated baseline settings and inspect paired results. |
| [EDL sensitivity](notebooks/edl/feature_comp/evidential_weight_sensitivity.ipynb) | Compare matched evidence penalties, predictions, scores and all variance components. |
| [Mapping](notebooks/mapping/predict_maps.ipynb) | Select a frozen fit, process daily rasters and compare maps on shared scales. |
| [feature_comp.py](src/pm25_edl/feature_comp.py) | Paired fitting, observed-only evaluation, contrasts, daily comparisons and optional independent study audit. |
| [checkpoints.py](src/pm25_edl/checkpoints.py) | Verify and load comparison or original final-evaluation models and scalers. |
| [mapping.py](src/pm25_edl/mapping.py) | Tile monthly rasters, construct causal inputs and write physical-unit predictions and variances. |
| [test_feature_comp.py](tests/test_feature_comp.py) · [test_mapping.py](tests/test_mapping.py) | Verify source integrity, training and evaluation contracts, and grid agreement with station predictions. |

## Deep ensembles

| File | Purpose |
|---|---|
| [hpt.ipynb](notebooks/ensemble/hpt.ipynb) | Select the backbone, member count, seeds and search budget. Rank by validation mixture NLL. |
| [hpt_multi.ipynb](notebooks/ensemble/hpt_multi.ipynb) | Configure validation objectives, explore the Pareto front and save a choice per seed. |
| [final_eval_multi.ipynb](notebooks/ensemble/final_eval_multi.ipynb) | Refit or reload each selected Pareto trial, report scores and plot pooled forecasts. |
| [final_eval.ipynb](notebooks/ensemble/final_eval.ipynb) | Freeze and reload members, export scores and plot pooled predictions. |
| [control_exp.ipynb](notebooks/ensemble/control_exp.ipynb) | Run A/B/C independently, including the coverage and width comparison in B. |
| [nn_models.py](src/pm25_edl/nn_models.py) · [nn_training.py](src/pm25_edl/nn_training.py) | Shared backbones, Gaussian heads, independent fits, reproducible member seeds and physical-unit prediction. |
| [ensemble.py](src/pm25_edl/ensemble.py) | Aggregate predictions and manage checked ensemble checkpoints and final evaluation. |
| [ensemble_metrics.py](src/pm25_edl/ensemble_metrics.py) | Total variance, finite mixture density, PIT and prediction intervals. |
| [ensemble_tuning.py](src/pm25_edl/ensemble_tuning.py) | Resumable ensemble trials, search space and exports. |
| [ensemble_multi_obs_tuning.py](src/pm25_edl/ensemble_multi_obs_tuning.py) | Resumable ensemble Pareto search and verified validation selections. |
| [ensemble_multi_eval.py](src/pm25_edl/ensemble_multi_eval.py) | Per-trial ensemble checkpoint loading and evaluation. |
| [test_ensemble_multi_obs_tuning.py](tests/test_ensemble_multi_obs_tuning.py) | Check mixture scores, resumption, trial selection and study isolation. |
| [control_exp.py](src/pm25_edl/control_exp.py) · [seed_predictions.py](src/pm25_edl/seed_predictions.py) | Reuse control designs and pooled plotting with mixture scores. |
| [validation-ensemble.json](validation-ensemble.json) | Execution environment, budgets, tests, and notebook run record. |
| [Ensemble tests](tests/) | `test_ensemble_*.py` checks Gaussian training, moments, mixture scores, HPT, reload and controls. |

## Shared pipeline and EDL

| File | Purpose or key change |
|---|---|
| [src/pm25_edl/nn_models.py](src/pm25_edl/nn_models.py) | Replaces deterministic scalar outputs with NIG heads; preserves six backbones and exact two-stage physical source accounting. |
| [src/pm25_edl/nn_data.py](src/pm25_edl/nn_data.py) | Station splits, train-only preprocessing, contiguous daily segments, length batches, original row positions and portable scaler JSON. |
| [src/pm25_edl/nn_training.py](src/pm25_edl/nn_training.py) | Shared masked EDL training, optional two-stage cosine penalty, validation-NLL early stopping, train/val role checks and physical-unit exports. |
| [src/pm25_edl/tuning.py](src/pm25_edl/tuning.py) | Local Optuna search including evidence/source-penalty weights, train/validation scores, best settings and resumable SQLite with provenance checks. |
| [src/pm25_edl/metrics.py](src/pm25_edl/metrics.py) | Physical Student-t NLL, interval score, PIT and raw PIT deviation, point scores, prediction intervals and discard curve, with separate training/observed-target scoring APIs. |
| [src/pm25_edl/plots.py](src/pm25_edl/plots.py) | PIT, discard curve, daily network summaries, observed/predicted scatter and the original station plot. |
| [src/pm25_edl/multi_obs_tuning.py](src/pm25_edl/multi_obs_tuning.py) | TPE/Random samplers, objective toggles, full Pareto front and saved validation choice. |
| [src/pm25_edl/seeds.py](src/pm25_edl/seeds.py) | Seed lists and matching split/study paths. |
| [src/pm25_edl/final_eval.py](src/pm25_edl/final_eval.py) | Refit or reload the selected configuration and export final scores for each seed. |
| [src/pm25_edl/control_exp.py](src/pm25_edl/control_exp.py) | Paired noise, nested station reduction and regional holdout experiments. |
| [notebooks/edl/control_exp/uncertainty_controls_single.ipynb](notebooks/edl/control_exp/uncertainty_controls_single.ipynb) | Run A, B and C in separate cells using each seed's saved NLL study. |
| [notebooks/edl/control_exp/uncertainty_controls_multi.ipynb](notebooks/edl/control_exp/uncertainty_controls_multi.ipynb) | Same interventions with per-seed Pareto choices, progress, and across-seed statistics. |
| [src/pm25_edl/seed_predictions.py](src/pm25_edl/seed_predictions.py) | Mix Student-t CDFs and decompose variance for matching test station-days, then draw four figures. |
| [src/pm25_edl/split_cli.py](src/pm25_edl/split_cli.py) | Stage 1 CLI for raw splitting with a train-only imputer, or read-only auditing of existing splits. |
| [src/pm25_edl/verification.py](src/pm25_edl/verification.py) | Small explicit 21/20-column fixtures and end-of-notebook contracts for all six models. |
| [src/pm25_edl/__init__.py](src/pm25_edl/__init__.py) | Stable educational import namespace and shared component version for both installers. |
| [notebooks/edl/hpt/mlp_hpt.ipynb](notebooks/edl/hpt/mlp_hpt.ipynb) | Tune the MLP using saved training/validation stations; record all six training and validation metrics per completed trial. |
| [notebooks/edl/final_eval/mlp_usage.ipynb](notebooks/edl/final_eval/mlp_usage.ipynb) | Fit/reload the selected MLP; export separate training/test scores and predictions plus test uncertainty figures. |
| [notebooks/edl/hpt/cnn1d_hpt.ipynb](notebooks/edl/hpt/cnn1d_hpt.ipynb) | Tune the causal CNN1D using saved training/validation stations; record all six training and validation metrics per completed trial. |
| [notebooks/edl/final_eval/cnn1d_usage.ipynb](notebooks/edl/final_eval/cnn1d_usage.ipynb) | Fit/reload the selected causal CNN1D; export separate training/test scores and predictions plus test uncertainty figures. |
| [notebooks/edl/hpt/db_hpt.ipynb](notebooks/edl/hpt/db_hpt.ipynb) | Tune the dual-branch model using saved training/validation stations; record all six training and validation metrics per completed trial. |
| [notebooks/edl/final_eval/db_usage.ipynb](notebooks/edl/final_eval/db_usage.ipynb) | Fit/reload the selected dual-branch model; export separate training/test scores and predictions plus test uncertainty figures. |
| [notebooks/edl/hpt/two_stage_mlp_hpt.ipynb](notebooks/edl/hpt/two_stage_mlp_hpt.ipynb) | Tune the two-stage MLP using saved training/validation stations; record all six training and validation metrics per completed trial. |
| [notebooks/edl/final_eval/two_stage_mlp_usage.ipynb](notebooks/edl/final_eval/two_stage_mlp_usage.ipynb) | Fit/reload the selected two-stage MLP; export separate training/test scores and predictions plus test uncertainty figures and check all three corrected sources. |
| [notebooks/edl/hpt/two_stage_cnn1d_hpt.ipynb](notebooks/edl/hpt/two_stage_cnn1d_hpt.ipynb) | Tune the two-stage CNN1D using saved training/validation stations; record all six training and validation metrics per completed trial. |
| [notebooks/edl/final_eval/two_stage_cnn1d_usage.ipynb](notebooks/edl/final_eval/two_stage_cnn1d_usage.ipynb) | Fit/reload the selected two-stage CNN1D; export separate training/test scores and predictions plus test uncertainty figures and check all three corrected sources. |
| [notebooks/edl/hpt/two_stage_db_hpt.ipynb](notebooks/edl/hpt/two_stage_db_hpt.ipynb) | Tune the two-stage dual-branch model using saved training/validation stations; record all six training and validation metrics per completed trial. |
| [notebooks/edl/final_eval/two_stage_db_usage.ipynb](notebooks/edl/final_eval/two_stage_db_usage.ipynb) | Fit/reload the selected two-stage dual-branch model; export separate training/test scores and predictions plus test uncertainty figures and check all three corrected sources. |
| [tests/test_scientific_contracts.py](tests/test_scientific_contracts.py) | Independent numerical and integration checks; includes split/target leakage, causal segment behavior, scoring, HPT persistence and source accounting. |
| [tests/test_search_spaces.py](tests/test_search_spaces.py) | Checks model-specific defaults, bounds, fixed settings and provenance in both tuners. |
| [tests/test_seed_workflow.py](tests/test_seed_workflow.py) | Checks seed parsing, split creation and resolution of seed-specific runs. |
| [tests/test_control_exp.py](tests/test_control_exp.py) | Checks noise, sampling, holdout comparability and retained-station imputation. |
| [tests/test_final_eval_plots.py](tests/test_final_eval_plots.py) | Checks time aggregation, uncertainty bands and the observed/predicted fit. |
| [tests/schema_fixture.py](tests/schema_fixture.py) | Small explicit mock split files used only for tests. |
| [tests/run_notebooks.py](tests/run_notebooks.py) | Run the 29 original notebooks end-to-end in isolated QA data paths with bounded budgets. |
| [pyproject.toml](pyproject.toml) | Independent pm25-edl-edu installer; installs pm25_edl and pm25-split with optional optuna, notebooks and test extras. |
| [MANIFEST.in](MANIFEST.in) | Includes educational source, notebooks, guides, tests and local CPU profiles in the source archive. |
| [LICENSE](LICENSE) | Copy of the parent project's license included with the independent distribution. |
| Main project's `pyproject.toml` (optional alternative) | Combined miles-guess installation still supplies both mlguess and pm25_edl through its educational extra. |
| [requirements/optuna-cpu/macos-py311.txt](requirements/optuna-cpu/macos-py311.txt) | Local pinned CPU notebook profile for native macOS 14+ Apple Silicon. |
| [requirements/optuna-cpu/windows-py311.txt](requirements/optuna-cpu/windows-py311.txt) | Local pinned CPU notebook profile for Windows x86-64. |
| [requirements/optuna-cpu/linux-py311.txt](requirements/optuna-cpu/linux-py311.txt) | Local pinned CPU notebook profile for Linux x86-64. |
| [README.md](README.md) | Install, audit data, select features and run each stage. |
| [METHODS.md](METHODS.md) | Mathematics, departures from the deterministic reference, plotting interpretation, publication caveats and citations. |
| [VALIDATION.md](VALIDATION.md) | Current and historical verification, main-release report link and commands to repeat the tests. |
| [validation-controls-and-seeds.json](validation-controls-and-seeds.json) | Tests and notebook runs for the controls, model-specific searches, seed handling and final plots. |
| [validation-standalone-installer.json](validation-standalone-installer.json) | Independent editable/source/wheel installation and notebook smoke checks. |
| [validation-hpt-update.json](validation-hpt-update.json) | Historical loss-control, search-space, training-score, resume and notebook test evidence. |
| [validation.json](validation.json) | Machine-readable notebook/fixture checks and SHA-256 fingerprints of the four supplied reference files. |
| [FILES.md](FILES.md) | This file-by-file summary. |

## Multi-objective notebook pairs

| Model | Tuning and validation Pareto choice | Frozen-model evaluation |
|---|---|---|
| CNN1D | [cnn1d_multi_hpt.ipynb](notebooks/edl/hpt_multi/cnn1d_multi_hpt.ipynb) | [cnn1d_multi_usage.ipynb](notebooks/edl/final_eval_multi/cnn1d_multi_usage.ipynb) |
| DB | [db_multi_hpt.ipynb](notebooks/edl/hpt_multi/db_multi_hpt.ipynb) | [db_multi_usage.ipynb](notebooks/edl/final_eval_multi/db_multi_usage.ipynb) |
| MLP | [mlp_multi_hpt.ipynb](notebooks/edl/hpt_multi/mlp_multi_hpt.ipynb) | [mlp_multi_usage.ipynb](notebooks/edl/final_eval_multi/mlp_multi_usage.ipynb) |
| TwoStageCNN1D | [two_stage_cnn1d_multi_hpt.ipynb](notebooks/edl/hpt_multi/two_stage_cnn1d_multi_hpt.ipynb) | [two_stage_cnn1d_multi_usage.ipynb](notebooks/edl/final_eval_multi/two_stage_cnn1d_multi_usage.ipynb) |
| TwoStageDB | [two_stage_db_multi_hpt.ipynb](notebooks/edl/hpt_multi/two_stage_db_multi_hpt.ipynb) | [two_stage_db_multi_usage.ipynb](notebooks/edl/final_eval_multi/two_stage_db_multi_usage.ipynb) |
| TwoStageMLP | [two_stage_mlp_multi_hpt.ipynb](notebooks/edl/hpt_multi/two_stage_mlp_multi_hpt.ipynb) | [two_stage_mlp_multi_usage.ipynb](notebooks/edl/final_eval_multi/two_stage_mlp_multi_usage.ipynb) |

| Verification file | Checks |
|---|---|
| [tests/test_pareto_workflow.py](tests/test_pareto_workflow.py) | Objective toggles, sampler settings, logging, PITD, saved selections and frozen fits. |
| [tests/test_seed_mixture.py](tests/test_seed_mixture.py) | Closed-form predictive moments/CDFs, partial overlap, station identifiers and source sums. |
| [tests/test_control_grid.py](tests/test_control_grid.py) | Seed-first experiment grids, distinct settings, regional removal, and across-seed results. |
| [validation-pareto-workflows.json](validation-pareto-workflows.json) | Execution record for this release. |
