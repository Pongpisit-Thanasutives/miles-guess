# What is being predicted?

These educational methods are available independently or inside the main MILES-GUESS package. The equations are preserved; the loss controls, tuning and training-score additions are described below.

The response is **total PM2.5 for one station-day**, in µg/m³. All six models parameterize a predictive distribution for this one response. For a two-stage model there are also three point estimates: corrected CMAQ contributions for biomass burning (BB), anthropogenic sources (anthro), and other sources (othr). They do not have separate training labels or predictive distributions.

## Backbones and outputs

| Model | Inputs and computation |
|---|---|
| MLP | All selected predictors for a station-day; three dense ReLU/dropout layers. |
| CNN1D | All selected predictors, including the static columns, at each date; three left-padded causal convolutions of widths 7, 5 and 3 (13 consecutive days of receptive field). |
| DB | Dynamic CMAQ/optional AOD/WRF features enter the causal CNN. The seven spatial features enter a parallel two-layer MLP once per station segment. The model combines the two branch outputs per date. |
| TwoStageMLP / TwoStageCNN1D / TwoStageDB | The corresponding shared representation feeds three separate correction heads, each also given its own standardized CMAQ source. A separate evidential head estimates uncertainty for the total. The scalar location is constrained to the sum of corrections. |

The supplied backbone and head structures, chronological grouping, and input feature roles are maintained. The **EDL output** follows the spectrally normalized `LinearNormalGamma` pattern of MILES-GUESS’s `DNN(lng=True)`. Single-stage models return four NIG parameters; two-stage models learn three positive evidence parameters and obtain the fourth (location) by source accounting. All evidence heads enforce positive ν, β and α > 1. Static variables for a DB must be constant within each station. A missing calendar **row** starts a new causal segment. A present row with a missing **label** remains valid model context; it is masked only for scoring. Segment predictions map back to original row positions.

**Source accounting.** For source k, let zₖ be its standardized CMAQ value, δₖ the learned residual and (mₖ,sₖ) its train-fitted mean and scale. The corrected physical value is cₖ = max(0, mₖ + sₖ(zₖ + δₖ)) with the default zero floor. The total mean is γ = c_BB + c_anthro + c_othr in µg/m³. Clamping standardized concentrations at zero would instead impose a floor at each source's training mean. The code sums *after* inverse scaling; it uses this very sum as the total, not a separate total-prediction head. The DataFrame recomputes the sum in its export precision. When checking a CSV after decimal serialization, read with round-trip precision or use a numerical tolerance.

Only the total is observed. Many component triples have the same sum. The original CMAQ inputs, model structure, nonnegativity and optional EDL source-diversity penalty constrain the decomposition, but do not independently validate it. Do not interpret these three outputs as measured source attribution or assign each a share of the total variance without an additional model and data.

## Deep ensembles

At a fixed input $x$, let $J$ be a uniformly chosen member of the **fitted** ensemble,
and $Y\mid x,J=m\sim\mathcal{N}(\mu_m(x),\sigma_m^2(x))$. Suppressing $x$,
$\bar\mu=M^{-1}\sum_m\mu_m$. The law of total variance gives

$$
\begin{aligned}
\operatorname{Var}(Y\mid x)
&=\mathbb{E}_J[\operatorname{Var}(Y\mid x,J)]
+\operatorname{Var}_J[\mathbb{E}(Y\mid x,J)]\\
&=\underbrace{\frac1M\sum_m\sigma_m^2}_{\text{aleatoric}}
+\underbrace{\frac1M\sum_m(\mu_m-\bar\mu)^2}_{\text{epistemic proxy}}\\
&=\frac1M\sum_m(\sigma_m^2+\mu_m^2)-\bar\mu^2 .
\end{aligned}
$$

The last form matches Lakshminarayanan et al. (2017, after Algorithm 1). The implementation centers
before squaring to reduce cancellation. Both formulas in the design are exact for
the uniform mixture. Divide by **M**, not M−1: these are the moments of a discrete
distribution on the fitted networks. Do not divide the disagreement by M again;
the goal is the variance of a new observation, not a standard error of the mean.
For example, member means 10 and 14 with variances 1 and 9 give mean 12, aleatoric
variance 5, epistemic variance 4 and total variance 9 (total SD 3).

The identity requires finite conditional moments and aligned predictions in the
same units, not independent member outputs or Gaussianity. Unequal weights would
require weighted means and variances. The interpretation is model dependent:
variance heads can absorb systematic error, and networks trained on the same data
can share a bias. A single member or identical means produce zero disagreement by
construction. Neither is evidence that the true mean is known. In control B, compare
error, interval width and observed coverage on the same station-days alongside
disagreement. Undercoverage is evidence about the **total** predictive distribution;
it does not isolate the epistemic component.

**Training.** Default $M=5$. A single preprocessing fit supplies each member with
the same training rows, validation rows and scaling. Each network starts from scratch
with its own derived seed, shuffle order, dropout stream (if enabled), optimizer
and validation checkpoint. No resampling, joint loss, evidence penalty, source
penalty or adversarial examples are used. Each member minimizes the mean of

$$
\ell_m(z)=\tfrac12\left[\log(2\pi)+\log v_m+(z-g_m)^2/v_m\right],
\quad v_m=\mathrm{softplus}(r_m)+10^{-6}.
$$

Here $z=(y-a)/s$ uses training mean $a$ and SD $s$. PyTorch's stable softplus
acts on a raw output $r_m$ and predicts **variance** directly. The physical mean
and variance are $\mu_m=a+s g_m$ and $\sigma_m^2=s^2 v_m$. For two-stage models
the three corrected physical source contributions define $\mu_m$, so $g_m$ is
calculated from their sum. Averaging each source across members preserves the
total. This does not identify component-specific uncertainty. A Gaussian likelihood
can place mass below zero even when the two-stage mean is nonnegative. We do not
clip quantiles, which would change the predictive distribution.

**Selection and scoring.** Optuna minimizes the validation NLL of the entire
mixture after fitting the members independently. For density $f_m$ and CDF $F_m$,
the per-observation score is $-\log(M^{-1}\sum_m f_m(y))$, evaluated using
log-sum-exp. It is not the average member NLL. PIT is $M^{-1}\sum_m F_m(y)$.
We numerically invert this CDF for both central interval endpoints; coverage,
mean width and Winkler scores use the same intervals. This retains the Gaussian
mixture rather than approximating it by one Gaussian with matching moments.
Scores are in physical units. Predictions include all rows; test and validation
scores include only finite observations. Training scores can include imputed labels.

## EDL: NIG notation and target scaling

In the notation of Schreck et al., let μ be the **latent mean** and σ² the **latent conditional variance**. The network produces (γ,ν,α,β). For a given input, σ² follows Inverse-Gamma(α,β) and μ | σ² follows Normal(γ,σ²/ν). An observation has distribution Normal(μ,σ²) conditional on these latent variables. Integrating them gives a Student-t predictive distribution:

```text
degrees of freedom = 2α
location           = γ
scale²             = β(1 + 1/ν)/α
aleatoric variance = E[σ²]   = β/(α − 1)
epistemic variance = Var[μ]  = β/[ν(α − 1)]
total variance     = E[σ²] + Var[μ]
```

These are the **single-model** terms in the law of total variance, not variances across multiple fitted models. The Student-t **scale** is not its standard deviation. The package uses the Student-t CDF/density/quantiles for PIT, NLL and central prediction intervals. On inverse-transforming a standardized target z to y = m + s·z, γ becomes m + sγ, β becomes s²β, ν and α stay fixed, and each SD scales by s. Exported parameters and metrics use physical units. For target densities, NLL in physical units equals standardized NLL + log(s).

The component SDs are estimates under the chosen evidential model. Calibration of the **total** predictive distribution does not establish that its aleatoric and epistemic components have been individually recovered. Also, the Student-t has support on the real line; intervals can extend below zero even when the two-stage predictive mean is nonnegative. The evaluation does not silently truncate or clip these intervals, which would change the distribution.

## EDL: training and tuning choices

Training uses standardized `pm25_filled` and the mean predictive NLL plus the Amini evidence penalty λ·|y−γ|(2ν+α), with the low-level training default λ = 0.01. When enabled, two-stage models add the reference absolute pairwise cosine similarity penalty on the source residual vectors (low-level default weight 0.05). Set `use_cosine_similarity=False` to disable it; single-stage models never include it. **This is a stated choice of EDL objective**: it replaces deterministic MSE and does not add the optional Lipschitz auxiliary MSE used in one MILES-GUESS regression example. Reported NLL excludes both penalties. Imputed training labels are treated as training values; this procedure does not propagate uncertainty in the imputer itself.

The single-objective tuner uses random search. Each model has its own editable defaults: active backbone widths and dropout, learning rate, and (when present) correction-head widths, source embedding width, head dropout and two-stage DB fusion width. Backbone chains stay non-increasing. `threshold` is a fixed physical concentration floor. The defaults for `evidential_weight` are log-uniform from 0.0001 to 0.1; `lambda_sim` ranges from 0.02 to 0.05 in steps of 0.01 only for enabled two-stage models. The notebooks expose the search configuration. Report the resolved space, training budget and seeds with results.

Within each trial, Adam fits on training stations and early stopping uses observed validation Student-t NLL. For single-objective studies, validation NLL also chooses the trial. The separate multi-objective tuner compares validation R² (maximize), NLL and Winkler (minimize) and exports the full Pareto front. A restored trial also records training diagnostics on filled labels. Compatible studies can resume to a larger completed trial count; a change of code, data or search policy requires a separate study. Final evaluations use observed test labels only.

## Interpreting the controls

* **A — noise:** perturb only training targets by zero-mean Gaussian noise with the specified standard deviation. Compare mean conditional aleatoric variance on identical clean test inputs across doses; track epistemic variance too.
* **B — station reduction:** retain every row of each selected training station. Within each seed, reduced sets are nested and sampling accounts for region. Regional singletons and integer quotas limit the attainable fractions: report the actual retained counts. Validation and test stations stay fixed.
* **C — regional holdout:** remove all stations in the selected region from both training and validation. Compare the holdout fit and the full-training reference on exactly the same original test stations in that region. This assesses transfer across regions, not a guaranteed increase in epistemic variance.

Refit scaling on the training rows available to each condition. Any upstream target imputation or predictor construction must also respect the removal: filtering a previously filled CSV cannot undo information borrowed from stations that were removed. Fixed externally supplied labels allow a sensitivity analysis conditional on that imputation. When the original training observations and imputer are available, recompute the fills on the retained training rows for a stricter exclusion experiment. Do not use the held-out region or test scores to choose hyperparameters for C. Seed-to-seed variability is distinct from the within-model evidential epistemic variance.

## Validation selection and plots across seeds

The four available EDL multi-objective criteria use finite observed validation targets. R² is maximized; predictive Student-t NLL, the central interval's mean Winkler score and PIT deviation (PITD) are minimized. With `B` equal-width bins and empirical probabilities `p_b`, raw PITD is `sqrt(sum((p_b - 1/B)²) / B)`. Zero is a perfectly flat empirical histogram; positive deviations also occur by chance on finite samples. Record the bin count (default 10), observation count and interval coverage. PITD measures marginal calibration, not point accuracy or sharpness. A validation split with constant targets cannot be used when R² is an active objective. Early stopping uses validation NLL regardless of the tuning objectives.

Pareto selection uses only validation scores. The balanced rule measures Euclidean distance from the best observed value of each active objective, scaling each difference by that objective’s range on the front. A constant objective contributes zero distance; ties go to the lowest trial number. A criterion based on just one metric requires that metric to have been enabled.

For a station-day available in `K` seed runs, let `γₖ`, `Aₖ` and `Eₖ` be its predictive mean and within-fit aleatoric and epistemic variances. Give the available fits equal weight. The plotted mean is `mean(γₖ)`. Its mixture aleatoric variance is `mean(Aₖ)`; the epistemic term shown is `mean(Eₖ) + var(γₖ)`, using population variance (divisor `K`). Their sum is the mixture predictive variance. The export separates within-fit epistemic variance from between-seed disagreement, which can reflect different training stations as well as initialization. Mixture PIT at an observed value `y` is `mean(Fₖ(y))` using each fit’s Student-t CDF (EDL) or Gaussian mixture CDF (ensemble). A mixture generally has no single NIG parameter vector. Pool only matching station-days before calculating daily summaries; the number of covering seeds is exported. Per-seed scores remain scores of the individual fits.

Controls A and B report an equal-weight mean of the per-seed result at each level. Error bars are one sample SD across seeds, not confidence intervals. C removes each named region separately during refitting and compares the two models on identical regional test rows. If that region was used in the original hyperparameter selection, describe the contrast as removal at fixed settings, not fully unseen-region validation.

## Reading the evaluation

| Output | Interpretation |
|---|---|
| R², RMSE, MAE | Point accuracy of γ on observed station-days. Higher R² and lower RMSE/MAE are better. R² is undefined for constant observations. |
| Mean NLL | Average negative log predictive density at observed PM2.5. Compare on the same rows, in the same units; smaller is better. |
| Mean Winkler | For a central interval [L,U] of coverage 1−q, score = (U−L) + (2/q)·max(L−y,0) + (2/q)·max(y−U,0). The default is 90% (q=0.10). It penalizes unnecessarily wide intervals and missed observations; smaller is better. |
| PIT histogram | Predictive CDF (Student-t for EDL, Gaussian mixture for ensembles) evaluated at each observation; marginal uniformity is the reference. Not a test of component-specific calibration. |
| Discard fraction | Remove station-days with the largest total predictive SD first, then plot RMSE over retained observations. Falling error suggests the model ranks harder observations as more uncertain. Tied cutoffs are handled without dependence on row order. |
| Daily network average | Forecast mean across available test stations per date; observed means use finite observations. A component band uses the square root of the mean station-level variance. It describes a typical station's uncertainty and is **not** an interval for the network mean, which would require cross-station covariances. |
| Prediction vs observation | Each finite observed test station-day is one point; compare the fitted line (predicted versus observed) to the 1:1 line. |

For a manuscript, report observed counts and station coverage, the split rule/seed, feature option, trial search space/budget, chosen settings, target units and interval level. Pooled scores here weight each observed station-day equally; assess station/region differences and sensitivity to seeds when scientifically relevant. These notebooks evaluate spatial generalization to held-out stations. Causal convolutions alone do not make this a future-time forecasting experiment; forecasting would also require a time-based evaluation and predictors available at the forecast origin.

## References

- Lakshminarayanan, Pritzel & Blundell, [*Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*](https://arxiv.org/abs/1612.01474), NeurIPS 2017. See the regression loss, variance constraint, Algorithm 1 and mixture moments.

- Schreck et al., [*Evidential Deep Learning: Enhancing Predictive Uncertainty Estimation for Earth System Science Applications*](https://doi.org/10.1175/AIES-D-23-0093.1), particularly sections 2.5–2.7; [MILES-GUESS source](https://github.com/ai2es/miles-guess). The companion local MILES-GUESS release used for checking the output head was `2025.1.0+py311.10`.
- Amini et al., [*Deep Evidential Regression*](https://proceedings.neurips.cc/paper/2020/hash/aab085461de182608ee9f607f3f7d18f-Abstract.html), NeurIPS 2020.
- Gneiting & Raftery, [*Strictly Proper Scoring Rules, Prediction, and Estimation*](https://doi.org/10.1198/016214506000001437), JASA 2007, interval score.
- The station architectures, schema, split strategy and reference search were provided in `nn_models.py`, `nn_data.py`, `nn_training.py`, and `cnn1d_hpt.ipynb`. No observations, station locations, authorship metadata or imputation implementation are assumed from these files.
