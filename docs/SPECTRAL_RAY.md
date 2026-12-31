# Testing hidden maps from the same strong predictor

[Implementation](../htemtl/spectral_ray.py) · [Study](../experiments/synthetic/spectral_ray_study.py) ·
[Tests](../tests/test_spectral_ray.py) · [Results](../results/spectral_ray.csv)

Can hidden maps improve prediction when both models start with the
same strong weights? To isolate this question, the two depth-two
fits use the same initial predictor, penalties, singular bases, update
rule and tuning budget. The observed-only control is free to refit
its output. The previous [one-step algorithm](SPECTRAL_STEP.md)
also runs with and without hidden maps on exactly these draws.

## Usage

```python
from experiments.synthetic.isometric import prepare
from htemtl.spectral_ray import SpectralRay

# Balanced signed binary tasks under an isotropic Gaussian design.
task, _, Q = prepare((x_train, y_train))
ray = SpectralRay(task, Q)
penalties = (.018, .252, .027)
model, history, radius = ray.fit(*penalties, radius=.10)
observed, _, _ = ray.fit(*penalties, radius=.10, hidden=False)
scores = [x @ w for x, w in zip(x_new, model.W.T)]
# For selection, evaluate each fit on validation data within its own fold.
fits = ray.sweep(*penalties, [.04, .07, .10, .13, .16, .20, .24])
```

The optimizer accepts a nonzero feature-by-task matrix and a compatible
prepared problem. The Gaussian initializer and the supplied numbers
are specific to this simulation. Use fresh training-derived predictors
and penalty choices for other settings.

## A fixed-basis update for pHTEMTL

Let the thin SVD of the initial joint predictor be
$Q=U\,\mathrm{diag}(s)V^\top$. Hold the two singular bases fixed for
one step. With $G$ the gradient of the profiled training objective on
the selected branch, form

```math
g_i = u_i^\top Gv_i,\qquad
d_i = \sqrt{s_i/\|s\|_2}\ g_i,\qquad
a_i = \max\left(0,s_i-r\|s\|_2 d_i /\|d\|_2\right).
```

The step scales down the motion of small coefficients. At an isolated
positive mode the leading first-layer penalty derivative diverges as
$s_i^{-1/3}$ near zero. Multiplying by the square root reduces this
term to order $s_i^{1/6}$. The projected search has
$g^\top d \geq 0$ and decreases each positive coordinate by at most
its current value. The candidate output is $U\,\mathrm{diag}(a)V^\top$.
The update cannot rotate the bases or introduce directions missing from
the start. A zero direction leaves the predictor unchanged.

Sorting the nonnegative coefficients and permuting both bases produces
an SVD even when modes cross. Recompute the [profile](SPECTRAL_PAIR.md)
after sorting. The hidden variant can encode a pair of modes with a
single base direction using both Z and L. Without L each positive mode
has its own base direction. Both use the same terminal penalty with
φ = 1. No explicit rank cap is imposed. The solver assembles the original
two-layer maps and requires a strict decrease of the profiled training
objective. It halves the proposed radius after rejection, with at most
16 trials. At ties the chosen branch supplies only a trial direction.
The early-stopped fit does not establish convergence or global optimality.

## Development protocol

Exploration used only the training and validation data from simulation
seeds 10000–10127. We inspected singular-direction gradients, predicted
margins and validation loss for different diagonal scalings
and step sizes. The final [development sweep](../results/spectral_ray_dev.csv)
used 64 new seeds 10150–10213. Both variants retained the earlier
penalties and tested the same seven radii in the example above.
Mean validation AUC was the selection criterion, with lower error
breaking ties. The two separate optima and the equal-weight mean over
the two variants all chose radius .10. The validation ER / AUC at that
radius were .189375 / .897246 with L and .189422 / .897201 without L.
The separate and common comparisons therefore coincide.

## Matched confirmation

Each [simulation](../experiments/synthetic/synthetic.py) has 20 tasks, 200 training examples per
task and 100 held-out test examples per task. Seeds 11000–11255 were
reserved for confirmation. Their validation rows were unused. The
shared initialization uses training data alone. The primary contrast is
macro test AUC with and without L at the common radius. Error rate
pools examples. Grouping AUC ranks all 190 unordered task pairs by
the symmetrized absolute terminal Z scores. Planted memberships and
teacher weights enter only the grouping and [population diagnostics](../experiments/synthetic/spectral_study.py).

| Fit | Test ER | Test AUC | Population ER | Population AUC | Pair AUC |
|---|---:|---:|---:|---:|---:|
| Shared Q | .189277 | .896731 | .189587 | .896736 | — |
| Previous step, L enabled | .188930 | .896830 | .189454 | .896855 | .972961 |
| Previous step, L = 0 | .189000 | .896825 | .189444 | .896867 | .973247 |
| SpectralRay, L enabled | .189006 | .896865 | .189429 | .896882 | .972656 |
| SpectralRay, L = 0 | .189131 | .896812 | .189475 | .896839 | .972658 |

Compute a paired difference per complete problem. Intervals below are
two-sided 95% Student intervals for mean differences over those 256
independent draws. The common-radius test AUC contrast is primary.
Secondary diagnostics have no multiplicity correction.

* **Hidden-map effect.** With both fits accepting radius .10 on every
  problem, mean test AUC rose by .00005367 [.00002422, .00008312]
  when L was enabled. It rose on 147 of 256 draws. This is a small
  effect. Enabling L saved 64 mistakes among 512,000 test decisions.
  The mean reduction in ER was .000125 [−.00001288, .00026288].
  This interval includes zero, as does that of pair AUC, which changed
  by −.00000128 [−.00009418, .00009163]. The population diagnostics
  favor L by .00004645 in ER and .00004337 in AUC.
* **Mechanism.** The output retained all 20 modes in every
  hidden fit. The mean base rank was 12.77. With L disabled the mean
  output and base ranks were both 18.41. Clipping can zero weak
  coefficients when the singleton penalty has a steep derivative.
  There was no constraint forcing this difference. The hidden fit
  reduced its mean objective from 13.18799 to 12.11897.
* **Comparison with the previous optimizer.** Under the previous update,
  the mean AUC gain from L was .00000477 [−.00003085, .00004040].
  Comparing the two hidden fits, SpectralRay increased mean test AUC
  by .00003569 [−.00000934, .00008071] and increased mean ER by
  .00007617 [−.00012479, .00027713]. These data do not establish that
  changing optimizers improves test performance. Relative to Q alone
  the new hidden fit gained .00013448 AUC [.00007242, .00019654] and
  lowered mean ER by .00027148 [.00001160, .00053137].


### Why the setting matters

The terminal penalty can transfer mass between Z and L at fixed output
without changing its value. The observed-only and hidden variants
therefore differ through the **first** layer in this experiment. The small
conditional predictive effect here does not establish that increasing
depth helps or that L improves every initialization. The Gaussian
initializer alone is a strong comparator. The simulation draws,
initialization and early stopping differ from those in
[Jin et al. (2023), Table 1](https://doi.org/10.3233/FAIA230392).

## Computing cost

The [timing comparison](../results/spectral_ray_time.csv) starts from prepared
training inputs and a fixed Q. Fit all seven radii with and without L.
One method constructs a fresh SpectralRay and fits each setting
individually. The batched method shares the initial SVD and loss
gradient, profiles each arm once and groups binary forward evaluations.
Both methods assemble every model and compare the entire training trace,
the accepted radius and the fitted weights. Alternating order across
12 independent problems follows a discarded warm-up. Single-thread
process CPU excludes data generation, Gaussian initialization, validation
scoring and output checks.

The batched search computes one initial SVD and one initial data
gradient. Separate fits require fourteen of each. All 168 fitted matrices and
accepted radii agreed exactly. The largest absolute trace difference
was 5.33 × 10⁻¹⁵. The separate and batched medians were 162.51 and
52.35 ms respectively. The median of the paired ratios was 3.50×,
with 11 of 12 comparisons faster. Individual ratios ranged from
0.98× to 39.57× on a heavily loaded shared host. Timing estimates
are noisy. This benchmark isolates batching of the new solver and
does not measure an end-to-end speedup over the earlier algorithm.

## Reproduction

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_spectral_ray
python -m experiments.synthetic.spectral_ray_study
python -m experiments.synthetic.spectral_ray_study --run new_ray_results
```

The first study command verifies the archived measurements and prints
paired comparisons. The second repeats selection, confirmation and
timing in a new directory. For the archived run, starting matrices for
an initial block were cached from the same deterministic training-only
initializer and the confirmation jobs were split by seed. The script
recomputes those starts in one process. Other BLAS implementations
may give slightly different rounding and timing.
