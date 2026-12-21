# What was verified

## Feature comparisons and prediction maps (0.5.0, 2026-12-21)

**136 tests passed** on Linux x86-64, Python 3.11.18, PyTorch 2.14.1+cpu,
NumPy 2.4.6 and Optuna 5.0.0. The editable install and package dependency
check passed. The four new notebooks executed in IPython with temporary
fixtures, and all 33 notebooks passed format validation. The 29 existing
notebooks are unchanged from 0.4.0. The original notebook runner below
exercises those 29; the new automated workflow tests are part of pytest.

- Fixed comparisons used two outer seeds, DB and a baseline study per seed.
  Tests checked agreement with original baseline fits, fresh at-bb input
  scaling, identical trial settings, observed-only scoring, unmodified
  study files and rejection of changed splits or corrupted checkpoints.
  A separate audit rejected unequal completed trial budgets.
- Sensitivity checks included a single manual weight, four matched weights
  with a saved Pareto choice, and an automated zero-penalty case.
- The mapping notebook ran from fixed EDL, manual-weight EDL and independently
  tuned ensemble fits. Grid tests compared pixel results against the station
  pipeline, including a December–January boundary, gaps, masked pixels,
  five-day chunks, original-unit scaling and ensemble disagreement.
- These tests validate implementation on small fixtures. Native Windows,
  macOS and GPU runs, the full Thailand rasters, and predictive performance
  on real monitoring data were not tested in this release.

## Gaussian deep ensembles (0.4.0 / py311.16, 2026-12-13)

**125 distinct educational tests passed** (105 EDL/shared and 20 ensemble).
The initial suite passed 124 tests. After hardening mixture quantiles for
widely separated Gaussian components, the ensemble suite passed all 20 tests,
including the new regression test. Tests cover all six backbones, identical
training rows, independent initializations and optimizers, finite-label masking,
physical variance scaling, exact two-stage source totals and the divisor M.
Checks against independent density and numerical quantile calculations cover
one-member, asymmetric and separated mixtures. A held-out test file was
created only after the study and refit for the end-to-end checkpoint test.
A checkpoint mismatch was rejected. Frozen single- and multi-objective
EDL two-stage CNN1D runs generated with 0.3.0 yielded identical test
prediction CSVs after loading in this release on the same CPU.

All **29 notebooks** ran in separate in-process IPython kernels on a temporary
station-schema fixture. The three ensemble notebooks used MLP, two outer seeds
and five members, a one-trial, one-epoch budget, and two regional holdouts.
The test fixture had 21 rows and 13 finite observed targets. Figures rendered
inline. The existing 26 EDL notebooks were moved unchanged. See
[the execution record](validation-ensemble.json) for budgets, versions,
cell counts and figures.

Environment: Python 3.11.18, CPU PyTorch 2.14.1, NumPy 2.4.6, Optuna 5.0.0,
Linux x86-64. The standalone editable install passed pip check. These are
software tests, not research estimates of calibration, coverage or accuracy.
The user's station data, native macOS/Windows, GPU training, interactive
GUI backends and Jupyter network transport were not tested for this release.

## Multi-objective workflows and matched seed plots (0.3.0 / py311.15, 2026-12-04)

**105 educational tests passed.** All **26 educational notebooks** executed with two seeds in Python 3.11.18 on Linux CPU (PyTorch 2.14.1+cpu, NumPy 2.4.6, Optuna 5.0.0, Matplotlib 3.11.2). The 156 executed code cells produced 78 inline figures. The 435 passing main-package tests and six skips are recorded in the integrated validation report.

The notebook smoke run used explicit synthetic station-data fixtures only, one epoch per fit, one trial per seed for single-objective tuning and two for multi-objective tuning. It tested the saved balanced choice across stages. Independent recomputation from the 24 seed/model/workflow exports checked the predictive mean, three source sums where applicable, component and total mixture variances, and the mean predictive CDF on observed station-days. The 12 groups each had 21 unique test station-days and 13 observations; they produced 48 final diagnostic images. Both controls notebooks ran A, B and two regional holdouts with matched original test rows. Unit tests additionally check partial station overlap, alternative objective sets and Pareto rules, constant-target masking, seed-specific parameters, and a five-seed/three-level control grid. Both single- and multi-objective frozen fits created with 0.2.0 were reloaded successfully.

These fixture checks verify the workflow and arithmetic, not predictive skill on study data or native execution on macOS, Windows or a GPU. See [the machine-readable record](validation-pareto-workflows.json) and the platform-specific installation commands in [README.md](README.md).

## Controls, multi-seed workflows and final evaluation (0.2.0 / py311.14, 2026-11-28)

All **82 educational tests** passed on Python 3.11.18, PyTorch 2.14.1 CPU,
NumPy 2.4.6 and Optuna 5.0.0. All **13 notebooks** ran on a small, explicit
schema fixture with seeds 88 and 89, one trial per study and one epoch per fit.
Saved test scores were independently recomputed from the exported predictions
for all 12 model/seed pairs. Checks covered exact two-stage source sums,
daily summaries, scatter plots, nested station rosters and matched regional
test observations. A second workflow created different train/validation/test
splits from raw station observations for the two seeds and reproduced the
final evaluation scores from frozen weights.

These runs check software behavior on Linux CPU; they do not establish
predictive skill or monotonic uncertainty responses on research data.
Native macOS, Windows and GPUs were not exercised. See the
[machine-readable test record](validation-controls-and-seeds.json).

## Standalone installer: 0.1.1 / main release py311.13 (2026-11-15)

A fresh standalone installation passed **43 educational tests** and `pip check`
on Linux CPU / Python 3.11.18 with the supplied pinned profile. `mlguess` was
not installed. The independent source archive installed successfully and
its TwoStageDB HPT/usage pair ran all 14 code cells, produced 4 inline and
3 saved figures, and passed training/test score and source-sum checks.
The check used one tuning trial and at most two epochs on the small schema
fixture, not research observations. The `pm25-split` command and an existing
py311.12 study also worked from the standalone installation.

All runtime and notebook files are unchanged from py311.12. The main-package
installer remains available; use one installation route per environment.
See [validation-standalone-installer.json](validation-standalone-installer.json)
for current evidence. Native macOS/Windows/GPU execution and external
Jupyter kernel transport were not tested.

## Loss-weight and score update: main release py311.12 (2026-11-15)

All **43 educational tests** and the combined **478-test suite** passed on
Python 3.11.18 / PyTorch 2.14.1 CPU / NumPy 2.4.6 / Optuna 5.0.0; the combined
suite skipped 6 optional-dependency, socket or GPU checks. All **12 notebooks**
ran with one tuning trial and at most two epochs per model on the small
schema fixture: 84 code cells, 24 inline figures and 18 saved test figures.
Training and test exports were checked separately against their correct
labels, including exact two-stage source sums after CSV round-trip parsing.

New tests verify exact loss-weight search ranges, optional/exclusive cosine
loss, filled-target training scores, per-trial history exports and compatible
study resumption. Actual model training was checked for 1 to 2 trials; the
25 to 50 persistence check uses a lightweight objective to verify unchanged
trial records and the scaler. No real-data skill or native Windows/macOS/GPU
execution is claimed. See [validation-hpt-update.json](validation-hpt-update.json)
for evidence and limits. The main bundle also includes a consolidated report in its root `VALIDATION.md`.

## Earlier verification

**Historical checks (2026-11-10): pm25-edl-edu 0.1.0 before integration.** These results describe the earlier educational algorithms; checks for subsequent releases are recorded above and in the local JSON reports. The tests use an explicitly constructed station-schema fixture, not PM2.5 measurements. They verify software behavior, not forecast skill, calibration, accuracy of source apportionment or reproduction of a published result.

| Check | Outcome |
|---|---|
| Environment | Linux x86-64 CPU; CPython 3.11.17, PyTorch 2.14.1+cpu, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, pandas 2.3.3, Matplotlib 3.11.2, Optuna 5.0.0. A fresh editable Linux install from the supplied profile passed pip check, all six model contracts and the station-split audit. All three platform profiles resolved for Python 3.11 with binary wheels; no native macOS or Windows execution was performed. |
| Automated tests | 35 tests passed. Checks cover finite masked losses and gradients, station ordering/gaps, train-only scaling, split isolation, causal outputs, absolute source accounting, Student-t probabilities/scores and the model/feature combinations. |
| Backbone fidelity | Corresponding shared backbones/head compared with matched weights from the uploaded deterministic reference. MLP, CNN1D and correction-head outputs/gradients matched; largest DB differences were 4.47×10⁻⁸ for outputs and 2.98×10⁻⁷ for input gradients (pointwise Linear vs 1×1 convolution). |
| Evidence head | With identical projection parameters, the single-stage head matched the MILES-GUESS LinearNormalGamma reference to 1.20×10⁻⁷. Extreme-logit checks kept ν, β positive and α > 1. The three evidence outputs for a two-stage model accompany the exact source-sum location. |
| Likelihood and masking | Training and physical-unit prediction NLL were checked against independent Student-t implementations. Imputed-label distractors, missing observed labels, all-missing station targets and unequal-length segments were exercised. Undefined R² is left undefined. |
| Notebook execution | All six HPT and six usage notebooks ran end-to-end: 84 code cells, 24 inline figures, including 18 nonblank saved test diagnostic PNGs. One trial and two epochs per model for this smoke test. The researchers' default trial/epoch budgets were neither changed nor run for this test. |
| Rows and source sums | For every model all 21 fixture test rows were exported, and only the 13 with observed targets were scored. Each two-stage CSV passed exact source accounting on a round-trip decimal parse; max absolute difference **0**. |
| Persistence | A local Optuna study resumed without modifying its scaler. A changed manifest was rejected. Reloading the frozen TwoStageDB fit without retraining gave byte-identical weights, test predictions and metrics. |
| Limits | Each notebook executed in a fresh, separate IPython in-process kernel because this host disallows Jupyter socket binding. Browser/kernel transport, interactive GUI backends and GPU execution were not tested. No real station CSVs or training imputer accompanied the four references. |

## Re-run on your machine

After either installation route in the README, run these commands from the directory containing this file:

```shell
python -m pip install pytest
python -m pytest -q tests
python -m pm25_edl.verification
python -m pm25_edl.split_cli --self-test
python tests/run_notebooks.py
```

The notebook runner needs the standalone `optuna,notebooks` extras or the main `educational` extra. Use `--work /path/to/empty/qa_directory` to retain its mock splits, executed notebooks and run artifacts. The runner refuses to use a nonempty output directory. For hosts without Jupyter socket access add `--in-process`. The notebooks check schema fixtures or the corresponding outputs of the trained models. The ordinary notebooks do not read the QA dataset unless you explicitly point them at it.

[validation-ensemble.json](validation-ensemble.json) records the 0.4.0 checks; [validation.json](validation.json) documents the initial edition; there are no fixture weights, sample predictions or artificial performance scores packaged as research outputs.
