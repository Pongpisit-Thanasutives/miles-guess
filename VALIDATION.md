# Validation report

Date: **2026-12-21**. Local revision: **2025.1.0+py311.17**.
Upstream base: `69775bef5d65b50e53692d860092e0295b4e7d23`.

## Integrated educational 0.5.0 (py311.17)

The combined editable installation with the `educational` extra passed
`pip check` on Linux x86-64 with Python 3.11.18, PyTorch 2.14.1+cpu and
NumPy 2.4.6. Both `mlguess` and `pm25_edl` imported from this project
without a standalone educational installation. The embedded educational
directory matches all 87 files in the standalone 0.5.0 archive.

The [educational validation report](educational/VALIDATION.md) covers the
136 educational tests, the four new notebooks and the limits of the small
grid fixtures. The full source ZIP also includes the integrated pytest
results in `validation/py311.17-tests.log`. Earlier records below are
historical. Native macOS, Windows, CUDA and full-size raster jobs were not
run for this update.

## Educational Gaussian ensembles (py311.16)

The educational package passed 125 distinct tests. All 29 educational notebooks executed on a temporary fixture, including five-member ensemble tuning, evaluation and controls. This release changes the educational workflow. The main model code is unchanged; earlier main-package test counts below are historical. See [educational validation](educational/VALIDATION.md) for details and limits.

## Educational Pareto workflows and matched multi-seed results (py311.15)

All 105 educational tests passed. All 26 educational notebooks executed on a schema fixture with two seeds, including single- and multi-objective tuning, evaluation for every model and both controls notebooks. All 435 available main-package tests passed; six skipped (two optional dependencies, one socket-dependent check and three CUDA-only checks). The tests ran on Linux CPU / Python 3.11.18. See [the educational validation report](educational/VALIDATION.md) and its [execution record](educational/validation-pareto-workflows.json) for independent statistical checks, versions and limits.

## Educational controls and multi-seed evaluation (py311.14)

**435 main-package tests** passed; six checks were skipped because of unavailable
optional dependencies (2), socket access (1) or GPUs (3). All **82 educational
tests** and all **13 educational notebooks** passed on Python 3.11 / Linux CPU.
The notebooks exercised tuning and evaluation on two seeds with a small schema
fixture. This verifies the workflow, not the behavior of uncertainty estimates
on research data. See the [educational validation report](educational/VALIDATION.md)
and [test record](educational/validation-controls-and-seeds.json).

## Standalone educational installer (py311.13)

The optional installer in `educational/` builds `pm25-edl-edu` 0.1.1 with
Optuna and notebook extras. A fresh Python **3.11.18** Linux CPU environment
using its local pinned profile passed **43 educational tests** and `pip check`.
Neither `miles-guess` nor ECHO, W&B or TensorFlow was installed; importing
`mlguess` was unavailable, while `pm25_edl` and `pm25-split` worked.

Installation from the detached educational source archive also passed.
Its TwoStageDB tuning and usage notebooks executed all **14 code cells**,
producing **4 inline figures** and **3 saved figures**. The smoke budget was
one tuning trial and at most two epochs per fit on the explicit schema
fixture. Saved training/test scores, observed-label masking, exact corrected
source sums and variance decomposition were checked. Both installation
locations loaded an existing py311.12 study without changing its history.

The standalone wheel provides only `pm25_edl`; the main wheel still provides
both namespaces. Each installed wheel passed all six model contract checks. The
main source archive includes the independent installer and local CPU
profiles while excluding nested build artifacts. All **9 educational
runtime modules**, **12 notebooks** and **87 main Python files** remain
byte-identical to py311.12, preserving the study code fingerprints.

Native macOS, Windows and GPU execution were not performed. The notebook
checks used fresh in-process kernels on Linux because this host restricts
socket access. Full earlier runtime/notebook evidence below remains
historical; this update changes packaging and documentation only. See
[educational/validation-standalone-installer.json](educational/validation-standalone-installer.json).

## Educational tuning and score update (py311.12)

On Linux CPU with CPython **3.11.18**, PyTorch **2.14.1+cpu**, NumPy **2.4.6**
and Optuna **5.0.0**, the combined suite passed **478 tests**, with **6 skipped**
for optional Keras/bridgescaler dependencies, blocked CPU Gloo sockets and
unavailable GPUs. All **43 educational tests** passed. The pinned editable
installation passed `pip check`.

Checks cover the supported feature/model combinations, exact Optuna weight
ranges, single-stage/disabled cosine behavior, filled-target training scores
and unchanged observed-only validation/test scoring. A real training study
resumed from one to two trials. A SQLite study with a lightweight objective
resumed from 25 to 50 while preserving the first 25 trials and scaler;
repeating the same total did no work. Failure-history exports and protection
against missing databases were exercised. Pre-update fixed-weight studies
remain incompatible under the existing provenance checks and need a fresh
run directory.

All **12 notebooks** executed on explicitly labeled schema-matched mock data:
**84 code cells**, **24 inline figures**, **18 nonblank saved test plots**.
Each model used one tuning trial and at most two epochs per fit. Each saved
training score used **21 filled labels**; test scoring used only the **13
observed labels** among **21 exported test rows**. Saved scores matched
recomputation. Corrected source contributions summed exactly to each
two-stage total after round-trip CSV parsing, and variance decomposition
checks passed.

Byte comparisons confirm that all **87 pre-existing main Python files** and
the educational plotting, splitting and verification modules are unchanged.
All notebooks retain their original structure and plotting cells. NIG and
Student-t equations and the backbone configurations were preserved.

These are software integration tests, not research results. Native macOS,
Windows and GPU runs were not performed. Notebook tests used separate
in-process IPython kernels because this host restricts socket access.
Machine-readable evidence: [educational/validation-hpt-update.json](educational/validation-hpt-update.json).
The sections below are historical reports for earlier releases.

## Integrated educational edition (py311.11)

The main `miles-guess` distribution now installs both `mlguess` and `pm25_edl`.
The educational code, notebooks, guides and tests live in `educational/`.
There is no nested package installer or second distribution. The
`.[educational]` extra installs the CPU-ready PyTorch dependencies, Optuna and
notebook tools, while the existing core and other extras remain available.

On Linux x86-64, CPython **3.11.18**, PyTorch **2.14.1+cpu**, NumPy **2.4.6** and
Optuna **5.0.0**, the combined test run passed **470 tests**, with **6 skipped**
for unavailable optional Keras/bridgescaler dependencies, prohibited Gloo
socket creation and unavailable GPUs. Other optional Keras test modules are
not collected without Keras. Editable installation and dependency checks
passed. The built wheel and a wheel rebuilt from the source archive provide
both namespaces and the working `pm25-split` command, without a separate
`pm25-edl-edu` distribution. A migration from the old educational editable
install (uninstall old, install combined) was exercised successfully.

Byte comparisons show that all **87** pre-existing main Python files and all
**9** educational implementation files remain unchanged. This retains the
educational model/training code fingerprints used by saved studies. Each
educational notebook changed only its path-discovery cell; the scientific
cells and data contracts are preserved. The root test runner includes the
educational tests, with a skip when the optional PyTorch dependency is absent.

Binary-only resolution of `.[educational]` against the provided CPU profiles
matched all **123** macOS and **122** Windows pinned dependencies. These verify
package availability, not native execution. The macOS target remains native
Apple Silicon with macOS 14 or later; Intel/Rosetta is not included.

All **12 educational notebooks** ran on explicitly labeled schema-matched
mock data in fresh in-process IPython kernels: **84 code cells**, **24 inline
figures**, and **18** nonblank saved diagnostic PNGs. Each model exported
all **21** test rows and scored only the **13** with observations; all three
two-stage CSV exports retained exact source sums on round-trip parsing.
Real station data were not provided; these are integration checks, not
research performance. The host disallows Jupyter socket binding, so external
kernel transport was not validated.

See `validation/educational-integration.json` for this release’s verification.
The earlier sections and `educational/validation.json` retain their historical
test evidence and do not substitute for a current run.

## Optional Optuna extra (py311.10)

On Linux x86-64 with CPython 3.11.17, a clean editable base installation did
not install Optuna, PyTorch, ECHO or Weights & Biases. Installing `.[optuna]` in
that environment installed Optuna 5.0.0 without changing any existing versions
or installing those other optional tools. Separately, the complete editable
`.[torch,optuna]` install with the supplied Linux CPU dependency list passed
`pip check`. Two actual learning-rate trials trained the Cabauw evidential DNN
on CPU and were evaluated on disjoint validation observations. Matplotlib
rendered the time-series and optimization-history PNGs; ordinary and Optuna
plots also rendered in a separate in-process IPython inline check.

The standalone example uses the regression notebook’s bundled Cabauw CSV,
year split, scaling and evidential DNN. The smoke budget of four batches per
trial is illustrative. The held-out test years are excluded from tuning.

A new binary-only dependency resolution against the updated distribution
reproduced all 122 Windows x86-64 and 123 macOS 14+ arm64 third-party pins, with
target-compatible wheels. These are package availability checks; native
Windows/macOS execution, GUI windows and transport to a Jupyter frontend were
not tested here. See `validation/optuna-py311.json` for results. The scientific
models, data, original training configurations and notebooks did not change;
the historical full-suite results below refer to py311.9.

## PM2.5 station regression extension (py311.9)

The complete test suite on Linux, Python 3.11.17, CPU PyTorch 2.14.1 and NumPy
2.4.6 passed: **565 passed, 4 skipped**. Three skips require GPUs; the fourth
requires a distributed socket forbidden in this environment. Native Windows,
macOS, and GPU execution were not exercised here.

All five architectures were trained in both point and evidential modes.
Comparing point-mode models with the supplied reference implementations at
matched nonconstant weights gave a maximum absolute output difference of
4.18 × 10⁻⁷ or less; input gradients agreed within tolerance. Checks covered
causal ordering, per-station grouping, missing labels and dates, source sums,
affine variance conversion, checkpoint restoration and unlabeled inference.

All **41 code cells in the five new notebooks** executed in order and produced
**13 figures** using a clearly identified 240-row station-schema test fixture.
Each run retained 55 held-out prediction rows (51 with measured fixture targets),
and reloading the weights and preprocessor reproduced the predictions from
unlabeled inputs. The notebooks were validated using nbformat and executed in
fresh IPython sessions: this host does not permit a Jupyter kernel to bind a
local socket. The user's PM2.5 station CSV was not supplied; fixture scores and
figures are not distributed as scientific results.

The new wheel was installed separately and all five architectures imported and
produced predictions from the wheel. See `validation/pm25-*` for the test
results, notebook execution record, reference comparisons and preservation
check. The earlier authors' notebooks, datasets and YAML configurations remain
unchanged; `AUTHORS_NOTEBOOK_UPDATES.md` documents their earlier revisions.

## Paper-notation update (py311.8)

Eleven active notebooks now use the paper's mathematical symbols, equation
references, and code-to-symbol keys. All notebook documents pass format
validation, and 250 mathematical expressions in changed Markdown pass delimiter
and brace checks. All 83 code cells in the six main tutorials, including their
saved outputs and execution metadata, are identical to py311.7. Runtime library
Python files, datasets, configurations, and legacy snapshots are byte-identical.
The two notebook copies used by the documentation match their updated sources.

The only research code edits replace SHAP output-label strings in two cells.
Those labels now describe the predicted location and component variances.
All four expressions were parsed and rendered with Matplotlib. Ten stored SHAP
figures carrying obsolete labels were cleared, along with their execution
counts; no new attribution results are claimed. Other saved research outputs
are preserved. The external Captum workflow and its checkpoints were not run.

**59 existing notebook tests passed.** Two test lookup helpers now ignore only
the tagged Markdown notation guides when resolving historical cell positions;
the scientific assertions and fixtures are unchanged. No training was rerun
for these exposition edits. Detailed source/output comparisons and validation
records are in `validation/notation-*`; the numerical runtime and platform
validation from prior revisions retains its documented scope.

## Figure 10-style Student-t update (py311.7)

The PyTorch regression notebook adds three Student-t CDF panels: aleatoric
reference, epistemic reference, and total predictive PIT. Independent numerical
integration over the Normal/inverse-gamma hierarchy and closed-form Student-t
values validate the component calculations. Tests also cover physical-unit
affine transformations, total-PIT preservation, a vanishing epistemic component,
and representable scales for very small positive variances. A deterministic
predictive-quantile fixture shows that uniform total PIT does not imply uniform
component-reference CDF histograms.

**63 focused tests passed**, including nine new component-CDF cases. The full
PyTorch regression notebook executed **25 code cells and 5 figures**, retaining
the original Cabauw data and one-pass training settings. All pre-existing
notebook cell sources, complete-test metrics, and saved per-observation means,
variances, and intervals match the previous delivery. The new figure uses all
10,592 held-out observations, nine equal-width relative-frequency bins, and a
shared vertical axis. The rendered output was inspected for labels, scale,
legend placement, and clipping. PNG/SVG figures, timestamped CDF values, bin
counts, and execution/test records are under `validation/figure10-*`.

Only the total panel is a predictive PIT for observed targets. The component
panels are explicitly labelled reference diagnostics. The published Figure 10
CDF has not been conclusively traced; this update specifies Student-t marginals
from the NIG hierarchy, consistent with the paper's predictive Equation (15).
The previously documented full-suite and native-platform scope is unchanged.

## Figure 11-style update (py311.6)

Figure 11 was inspected directly in the supplied paper (PDF page 16), and its
aggregation was compared with the authors' original plotting code. New plots
group every test observation by 10-minute time of day, displaying mean truth,
mean predictions, and square root of mean aleatoric/epistemic variances.
The additive `mlguess.diurnal` helper leaves existing scientific implementations
unchanged. Analytical tests distinguish the authors' statistic from mean SD
and from the variance of a temporal mixture, and cover multiple targets,
timestamp alignment, empty bins, units, and invalid inputs.

Execution, numerical and visual-validation records are under
`validation/figure11-*`. Figures and bin-count tables are exported in PNG, SVG,
and CSV formats. The current tutorials genuinely predict friction velocity;
no sensible/latent-heat model or results were invented to fill three panels.

**99 focused tests passed**, including 45 analytical/plotting cases for the new
helper. The three affected notebooks executed **46 code cells and 15 figures**.
Their existing test metrics match the previous delivery; the 37 pre-existing
core Python files, two datasets, all 13 configuration files, and every existing
notebook cell source are unchanged. Only a new section is appended to each of
the three regression notebooks. The custom CSV branches also execute and skip
the diurnal view when clock timestamps are unavailable or the task is
classification. Full-suite and hardware validation retain their earlier scope.

The original short Keras run produces very large epistemic SD. Its new linear
figure preserves that complete range. A separately labelled symlog companion
uses the same values, with a linear region below 0.1 m/s, so the remaining curves
can also be read. Neither view clips, smooths, or changes the predictions.

## Time-axis update (py311.5)

The current update uses actual timestamps for temporal prediction/uncertainty
panels and meaningful predicted-value axes where timestamps are unavailable.
Calendar windows and disconnected interval bars preserve irregular spacing and
avoid implying measurements across gaps. Training epochs/batches and existing
calibration, physical-variable and class axes remain appropriate.

The three affected author-data notebooks were re-executed: **43 code cells
and 11 figures**. The guarded DNA notebook also executed its 11 cells without
external model downloads. **54 focused tests passed**, covering timestamp/value
alignment, date validation, timezone handling, and the preserved original
notebook settings. Both custom CSV branches passed. All six author-regression
metric tables match the previous delivery. Records are in
`validation/time-axis-*`, including `time-axis-focused-tests.log`.
The 37 core library Python files, both datasets, and all 13 configuration files
are byte-identical to py311.4. Naive source timestamps are not assigned an
invented timezone; explicit timezone-aware inputs are handled separately.
External paper-figure and SHAP plotting helpers are checked with isolated
plotting fixtures; the full external experiments remain unexecuted.

## Previous complete validation (py311.4)

Executed on **Linux x86-64, Python 3.11.17, PyTorch 2.14.1+cpu,
NumPy 2.4.6, Keras 3.15.1 with its Torch backend**. The complete test suite
passed **453 tests, with 4 skips**: three require CUDA and one requires Gloo
socket creation prohibited by this host. Logs and JUnit results are
`validation/authors-full-suite.log` and `.xml`. Upstream Keras/NumPy array
conversion deprecation warnings are recorded, not suppressed.

New tests compare notebook settings with the authors' originals, exercise
Gaussian-mixture densities and quantiles, compare the custom guide's actual
split indices against the original notebook, verify dataset hashes, and test
BERT-facing interfaces with explicitly mocked models. The original core tests
continue to pass. All 37 core library Python files are byte-identical to the
previous corrected delivery; only the local version marker changes. Source
comparison is recorded in `validation/authors-core-preservation.json`.

The prior function-level audit remains in `validation/function-audit.csv` and
`validation/function-audit-summary.json`: 355 named functions plus three lambdas
reviewed, with 352 named function bodies exercised. Its coverage measurements
belong to py311.3; this revision did not recompute coverage or claim newly tested
hardware/backend branches. The core implementations were preserved.

## Original author-data executions (py311.4)

Both bundled datasets are byte-identical to upstream. The seven relevant YAML
model dictionaries also match upstream. All original notebook training-budget
overrides are retained. No architecture was reduced to make CPU execution easier.

| Notebook | Execution on original observations | Code cells / figures |
| --- | --- | --- |
| `regression_example_torch.ipynb` | Cabauw; 55,007 train / 6,598 validation / 10,592 test. Original five 1057-unit layers, one pass per model. | 23 / 3 |
| `classifier_example_torch.ipynb` | Explicitly selected authors' bundled precipitation sample; 7,225 / 908 / 4,031. Original four 212-unit layers, 100 epochs, cap of 10 batches. | 20 / 4 |
| `regression_example.ipynb` | Cabauw; 57,431 / 7,578 / 7,188. Original Keras model configurations and 1/1/5-epoch overrides, ensemble and MC settings. | 10 / 6 |
| `classifier_example.ipynb` | Authors' bundled precipitation sample and original split. Preserved the 6024-unit, four-layer deterministic classifier, balanced training/weights, and original evidential model; 1/5 epochs. | 5 / 3 |
| `evidential_learning_your_data.ipynb` | Default changed to the authors' Cabauw data, original Torch model, preprocessing, year split and one-pass budget. | 10 / 2 |

At py311.4, these five notebooks contained **68 executed code cells and 18 figures**, with
saved outputs and no error outputs. The figures were visually inspected.
Keras documentation copies match their corresponding restored notebooks; the
Keras and PyTorch examples are distinct, not aliases.

The PyTorch precipitation notebook still defaults to the authors' full mPING
path in YAML. Execution here explicitly used `MILES_PTYPE_DATA` to select their
bundled real sample. That substitution is recorded and is not a full-dataset
reproduction claim. The original Keras classifier already selects that sample.
Both workflows retain the authors' filters, held-out dates, features and class
ordering. Exact paths, hashes, settings and split counts are in
`validation/authors-data-provenance.json` and `validation/authors-torch-notebooks.json`.

Test outcomes did not select training settings or tune the new plots. Poor
short-budget performance, minority-class errors, and imperfect calibration
remain visible. Physical-unit metrics, Student-t predictive intervals, actual
Gaussian-mixture evaluation, and per-member scalers are verified. The separate
custom-data guide illustrates validation-only checkpoint selection, saving and
reload; it does not change the originals' training selection rules.

Notebook records:

- `validation/authors-torch-notebooks.json` and `.log`
- `validation/authors-keras-notebooks-summary.json` and `authors-keras-notebooks.log`
- `validation/authors-custom-guide.json` and `.log`
- `validation/authors-notebook-review.json` (independent source/fidelity review)
- `validation/authors_notebook_figures/` (standalone PNGs)
- `validation/authors_tutorial_results/` and `authors_keras_metrics/` (CSV results)

The custom guide's CSV regression/classification branches were also executed
using temporary generated **test fixtures**. These validate input handling,
multiple targets, singleton batches, and save/reload. They are not the default
example data or reported authors' results. Group/time partition tests include
repeated timestamps; an additional test verifies the default Cabauw split
exactly against the authors' archived code.

## DNA and unavailable external resources

The original DNA notebook contains one illustrative sequence and BERT model
heads, not an experimental dataset, training procedure or held-out split. Those
original settings are restored. An optional section now evaluates a supplied
trained checkpoint on a real labeled test CSV with metrics and plots.

Its **11 guarded code cells** execute successfully without the external model
assets. **13 mock-interface tests** exercise numerical heads, inference state,
loss calls, target scaling, checkpoint handling and both evaluation/plot paths.
Pretrained BERT inference/training and actual DNA test-set metrics were **not**
executed: cached weights, trained checkpoints and real labeled test data were
not supplied. No dataset or scores are invented. See
`validation/authors-dna-notebook.json` and `.log`.

All notebooks were run in-order with in-process IPython because this host blocks
Jupyter kernel sockets. Native Jupyter kernel startup was not validated here.
External paper-figure, sounding and SHAP experiments were not rerun; their
original data/checkpoint requirements remain.

## Packaging and compatibility

The recommended Python 3.11 / PyTorch 2.14.1 CPU / NumPy 2.4.6 setup is unchanged.
The prior Windows x86-64 and macOS 14+ Apple Silicon binary-wheel resolution
records remain applicable to the unchanged core requirements. They are
compatibility checks, not native execution. **Native Windows/macOS, CUDA/AMP,
FSDP, TensorFlow/JAX and live external services remain unexecuted.** Multi-rank
Trainer/application execution remains explicitly unsupported.

Build, dependency, lint, notebook-format and installed-wheel smoke checks are
recorded under `validation/authors-*`. Old `audit-*` and `lotv-*` files describe
previous core audits. Superseded synthetic-notebook execution logs are marked
historical under `validation/previous-py311.3/`; their plots/results have been
removed from the current delivery.

## Reproduce

Follow the platform-specific Conda and pip commands in `README.md` and the
additional notebook dependencies/explicit precipitation path instructions in
`notebooks/README.md`. Then:

```bash
python -m pip check
python -m pytest -q
python examples/execute_notebooks.py notebooks/regression_example_torch.ipynb
python examples/execute_notebooks.py notebooks/regression_example.ipynb notebooks/classifier_example.ipynb
python examples/execute_notebooks.py notebooks/evidential_learning_your_data.ipynb
python examples/validate_custom_notebook.py
python -m build
```

Set `KERAS_BACKEND=torch` before importing Keras. The full suite requires the
optional Keras/data dependencies; PyTorch-only installations skip those paths.
Passing these tests supports the stated use cases and corrections, not universal
absence of errors, empirical calibration on new data, or reproduction of every
result in the authors' paper.
