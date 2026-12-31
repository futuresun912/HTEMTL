# Grouped Multi-Task Learning with Hidden Tasks Enhancement

[Home](../README.md) · [All experiments](README.md)

Run commands from the repository root. The archived scores live under [results/](../results/).

An independent NumPy/SciPy implementation of HTEMTL and progressive HTEMTL
(pHTEMTL), with a MATLAB/Octave entry point. It implements the nuclear-norm
models in Eqs. (9) and (12) of [Jin et al., ECAI 2023](https://doi.org/10.3233/FAIA230392).
The [authors' original MATLAB repository](https://github.com/jiachunjin/HTEMTL)
is a useful reference for the loss, synthetic design and initialization.

[Run the examples](#run) · [MATLAB and Octave](#matlab-and-gnu-octave) · [Citation](../README.md#citation)

## Earlier experiments

| Question | Code and experiments | Main observation |
|---|---|---|
| What does the hidden map add at a strong start? | [Matched spectral update](SPECTRAL_STEP.md) | At fixed output the hidden model lowers the objective on 64/64 synthetic problems. Mean base rank is 12.72 vs 20. When refitting both arms, the AUC difference of .000020 is inconclusive. The batched search is 2.41× faster. |
| How fast can we select 81 settings on School? | [Batched tenfold selection](SCHOOL_PATH.md) | Selection and refitting are 2.24× faster at the paired median. All 77,800 predictions agree across 20 new splits. The earlier cohort correction lowers RMSE on 20/20 splits and MAE on 19/20 relative to consensus. |
| How fast is a direct map proposal? | [Scaled orthonormal frame](ISOMETRIC.md) | On 36 new synthetic problems, median CPU per fit falls from 61.03 to 42.12 ms. ER changes from .18992 to .19026 and AUC from .89675 to .89678. Neither prediction difference is conclusive. |
| Can we correct within-school residuals? | [Cohort effects](SCHOOL_COHORTS.md) | Across 20 paired splits, training-only tenfold selection lowers RMSE from 10.01250 to 9.99954 and MAE from 7.92752 to 7.91816. The adjustment can raise rank and slightly hurts the medium-size group. |
| Can we reduce the cost of transfer? | [Polar initialization](POLAR.md) | On 32 independent synthetic draws, median time including the refreshed proposal and 12 map steps falls from 78.19 to 58.59 ms. Mean AUC rises from .89645 to .89677. Starting near the joint predictor reduces the hidden-map advantage. |
| How much do smaller schools benefit? | [Partial pooling](SCHOOL_CONSENSUS.md) | Across 20 new splits, shrinking slopes toward the mean lowers RMSE from 10.03405 to 10.01172. A separate per-split tenfold selection gives 10.01250. |
| When does the hidden map help? | [Bilateral transfer](BILATERAL.md) | Starting from the same independent base, transfer with a hidden map improves AUC in 48/48 draws. A direct restart from the joint proposal closes this gap. |
| Can we lower base rank? | [Spectral pairing](SPECTRAL_PAIR.md) | On 40 synthetic problems, the same predictions use mean base rank 10.5 with hidden maps versus 20 without. |
| Can we improve CIFAR-10? | [Signed gradients](CIFAR_SIGNED.md) | On ten paired draws progressive ER falls from .14203 to .11848 and AUC rises from .92347 to .94185. Preprocessing costs more. |
| Can we speed up Fashion-MNIST? | [Faster encoder](FASHION_FAST.md) | Ten runs including one-time encoding use 32% less CPU. All 360,000 test scores match. |
| What about regression? | [One-direction School fit](SCHOOL_RANK_ONE.md) | On 12 paired splits the optional weighted fit reaches 9.99016 RMSE and 7.91049 MAE. It takes 38% less CPU including shared preparation. |

With the extra constraint rank(W₁) ≤ 10, the hidden map improves
predictive AUC in all 30 synthetic comparisons. The paper does not
require this cap. On the unrestricted problems most predictive quality
comes from the initialization. On CIFAR-10 and Fashion-MNIST, disabling
hidden maps remains competitive. See the linked reports for matched
controls, validation choices and exact reproduction commands.

### Choose an entry point

- For one calibrated School model, use [fit_school](SCHOOL_FIT.md). It selects settings with tenfold validation and returns a predictor in exam points.
- Use [DirectStep](SPECTRAL_STEP.md) to compare hidden and observed
  maps at the same nonzero predictor, or to search one-step updates
  with shared decompositions. [select_path](SCHOOL_PATH.md) evaluates
  the School cohort grid in batches. Both are optional Python APIs.

- Use [PreparedTasks](#reuse-a-training-fold) for different training
  sets per task. Use [SharedTasks](SHARED.md) when all tasks share
  their examples or [SharedWideTasks](SHARED_WIDE.md) if d > n.
- Use [fit_cifar](../experiments/images/cifar_predict.py) or [fit_fast](../experiments/images/fashion_fast.py) to
  train from raw images. Both score new images without refitting.
- Use [spectral_pair.fit](../htemtl/spectral_pair.py) for an optional depth-two
  fit that starts from an output predictor. The ordinary solver and
  its defaults are unchanged.
- Use [bilateral.fit](BILATERAL.md) for a transfer between two
  training-derived predictors. Use [fit_school](SCHOOL_RANK_ONE.md)
  for centered regression with one common direction and school-specific
  loadings. Both are available from Python and MATLAB/Octave.
- [Isometric transfer](ISOMETRIC.md) can change the initial basis
  while keeping its column span. [Cohort calibration](SCHOOL_COHORTS.md)
  uses the first three School indicators and evaluates 81 settings
  with the same 90 inner model fits as the nine-setting baseline.
  These optional extensions are available in Python.
- [Polar transfer](POLAR.md) accelerates the fixed-endpoint step.
  The optional covariance refresh changes the initializer for the
  Gaussian experiment. [School consensus](SCHOOL_CONSENSUS.md)
  adds an optional slope penalty. Use `eta=0` for the previous
  weighted rank-one objective or `eta=1` for the fixed pooling study.

[Earlier experiments](EXPERIMENTS.md)

## Results and attribution

The experiments separate the paper objectives from optional changes in
initialization and representation. Each cell gives mean ER / macro AUC.
Lower ER and higher AUC are better. Reference values come from Table 1.
The splits are reconstructed and the extensions use different inputs or
optimization schedules.

| Data and protocol | HTEMTL | pHTEMTL | Main control |
|---|---|---|---|
| [Synthetic, bilateral transfer, seeds 9100–9147](BILATERAL.md) | — | .18574 / .89932 | L = 0, .20130 / .88548 from the same base or .18570 / .89931 with a direct restart |
| [Synthetic, spectral pairing, seeds 810–849](SPECTRAL_PAIR.md) | .18560 / .89844 | .18560 / .89844 | pHTEMTL L = 0, .18560 / .89844 |
| [Synthetic, independent start, seeds 60–79](TASK_UPDATES.md) | .20040 / .88792 | .20028 / .88801 | pHTEMTL L = 0, .20363 / .88289 |
| [Synthetic, posterior start, seeds 60–79](TASK_UPDATES.md) | .19243 / .89556 | .19255 / .89521 | Initializer alone .19230 / .89578 |
| [Synthetic, posterior start, seeds 20–39](REFINE.md) | .18900 / .89753 | .18943 / .89745 | Initializer alone .18798 / .89803 |
| [Fashion-MNIST, gradient features and KPCA](FASHION.md) | .04706 / .98556 | .04533 / .98564 | STL .06124 / .98194 |
| [Fashion-MNIST, partial whitening](FASHION.md#partial-whitening-without-pooled-labels) | .03590 / .98890 | .03514 / .98943 | Same-feature STL .11368 / .96539 |
| [Fashion-MNIST, mixed scales and common origin](FASHION_KERNEL.md) | .03231 / .99041 | .03130 / .99099 | pHTEMTL L = 0, .03126 / .99099 |
| [Fashion-MNIST, supervised transfer](FASHION.md#supervised-transfer-results) | .02884 / .99253 | .02931 / .99194 | Direct pooled KRR .02453 / .99343 |
| [Fashion-MNIST, faster encoder, seeds 410–419](FASHION_FAST.md) | .03349 / .99007 | .03269 / .99062 | pHTEMTL L = 0, .03270 / .99063 |
| [CIFAR-10, signed orientations](CIFAR_SIGNED.md) | .12297 / .93880 | .11848 / .94185 | pHTEMTL L = 0, .11841 / .94190 |
| [CIFAR-10, descriptors](IMAGES.md) | .14442 / .92213 | .14213 / .92409 | STL .16021 / .90781 |
| [AwA2, attribute tasks](IMAGES.md) | .11006 / .94739 | .11962 / .93987 | See matched hidden-term ablations |

The [independent-start update](TASK_UPDATES.md) tests the hidden map
under a fixed training budget. Enabling L improves pHTEMTL AUC on 19
of 20 synthetic problems. Starting that same update at the posterior
weights reverses the advantage. The earlier posterior pipeline remains
stronger for prediction. It clears the reference means on seeds 20–39
and 60–79. On seeds 0–9 the revised shallow AUC is .890573, just below
.8906 before rounding.

On Fashion-MNIST, partial whitening brings HTEMTL above both targets
without pooled labels. The mixed-scale representation also clears both progressive
references. The supervised transfer version clears both, though the
direct pooled classifier has the best mean results. In matched two-layer
fits on CIFAR-10 pixels and AwA2, enabling the hidden term reduces error
in all ten splits per dataset. Extra depth helps on CIFAR-10 and hurts
on AwA2. Both School methods beat their paper RMSE and MAE means.

[The original synthetic and School protocols](#reproduction-results)
and [the pixel baselines](IMAGES.md) remain available, including the
missed targets. See [the new paired study](REFINE.md) for bootstrap
intervals, smaller training sets, matched controls and CPU timings.

## Run

Python 3.10+ is recommended. These commands use a POSIX shell.

```sh
python3 -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m unittest -v
python3 -m experiments.synthetic.synthetic --trials 10 --refit --jobs 2
python3 -m experiments.synthetic.subspace --trials 20 --jobs 2
python3 -m experiments.school.school /path/to/school.mat --trials 10
python3 -m experiments.benchmarks.benchmark
python3 -m experiments.benchmarks.training_benchmark
```

The experiment scripts regenerate the corresponding CSV files in the
working directory. Omit `--refit` to run only the 200-example setting.
School uses [MALSAR's school.mat](https://github.com/jiayuzhou/MALSAR/blob/master/data/school.mat)
(Git blob `2420f5c1ac617bce7090d7a47d800641e72532f1`). No external data
is needed for the synthetic experiments, unit tests or kernel benchmark.

### Python

```python
from htemtl import fit, metrics
from experiments.synthetic.synthetic import synthetic

train, validation, test, _ = synthetic(0)
params = dict(lam=.15, gamma=.25, beta=.01)
shallow = fit(*train, **params)
deep = fit(*train, depth=2, phi=1., init=shallow, **params)
print(metrics(*validation, deep.W))
```

Each task has a design matrix of shape (samples, features) and a label
vector. The feature dimension must be shared. Binary labels may be 0/1
or -1/+1. Use `regression=True` in both functions for squared loss and
RMSE/MAE. Add a column of ones if you need a penalized intercept. The
predictor for task t is `X[t] @ model.W[:, t]`. The fitted model exposes
`W1`, all `Z` and `L` matrices, the final optimization objective, iteration
count and the solver's convergence flag. Set `hidden=False` to enforce
zero L at all layers.

### MATLAB and GNU Octave

Run `addpath(fullfile(pwd, 'matlab'))` from the repository root first.

Make sure `python3`
(or `python` on Windows) has the dependencies above. The bridge uses temporary
MAT files and the same Python solver. Per-call process startup is excluded
from the Python benchmark.

```matlab
test_bridge
X = {randn(50,4), randn(35,4)};
y = {sign(X{1}(:,1)), sign(X{2}(:,1))};
model = fit_htemtl(X, y, struct('depth', 2, 'lam', .15, 'gamma', .25));
scores = X{1} * model.W(:,1);
% Two balanced Gaussian tasks for the optional two-sided transfer
U = {randn(100,12), randn(100,12)};
binary = {U{1}(:,1)>0, U{2}(:,1)>0};
opts = struct('accelerated', true, 'refresh', true, 'iterations', 12);
transfer = fit_htemtl(U, binary, opts, 'bilateral');
% For school-specific regression, W is in transformed coordinates
school = fit_htemtl(X, {X{1}(:,1), X{2}(:,1)}, struct('power', .5), 'school');
raw_scores = X{1} * school.slopes(:,1) + school.intercepts(1);
pooled = fit_htemtl(X, {X{1}(:,1), X{2}(:,1)}, struct('eta', 1), 'consensus');
% A single design with two target columns
shared = fit_htemtl(X{1}, X{1}(:,1:2) > 0, struct('compact', true));
% A wide design shared by three tasks
A = randn(24,120);
reduced = fit_htemtl(A, A(:,1:3) > 0, struct('wide', true, 'depth', 2, 'gtol', 0));
```

The interface was tested with GNU Octave 9.4.0. MATLAB itself was
unavailable. This interface accepts a training set and an options struct.
Use the validation data outside the solver to select hyperparameters.
Set `compact=true` to export factor pairs instead of dense maps.
For d larger than the total training sample count, `wide=true` enables
the [reduced solver](WIDE.md) and implies compact output. For
[shared matrices](SHARED_WIDE.md), count the rows of X just once.
Windows has not been tested.

### Reuse a training fold

For repeated fits on the same data, build one `PreparedTasks` per training
fold. Classification stores [signed batches](PERFORMANCE.md). Regression
stores feature Gram matrices for tasks with at least half as many rows
as features. Wider tasks keep independent copies of the rows and targets
for matrix products and sample-space ridge fits. The usual `fit` and `stl` calls remain supported.

```python
from htemtl import PreparedTasks
from experiments.synthetic.synthetic import synthetic

train, _, _, _ = synthetic(0)
fold = PreparedTasks(*train, regression=False)
warm = fold.stl(beta=.01)
shallow = fold.fit(lam=.1, gamma=.01, beta=.01, init=warm)
progressive = fold.fit(lam=.1, gamma=.01, beta=.01, depth=2, init=shallow)
```

The School script now shares these statistics across candidates and
refits only the selected configurations and required warm starts.
All 30 score records were reproduced exactly, including the CV scores.
Classification metrics compute tied ranks in batches of equal task size.

### Compact prediction and reconstruction

For large feature spaces use `compact=True` on either fitting interface.
This returns low-rank factors for Z and L at every layer, including
automatic shallow pretraining. The default still returns dense arrays.
Both representations use the same optimizer. Factor products can
differ slightly in floating point.

```python
from htemtl import fit
from experiments.synthetic.synthetic import synthetic

train, _, _, _ = synthetic(0)
model = fit(*train, depth=2, compact=True)
layer_two = model.W1 @ model.Z[0] + model.L[0] @ model.W1
predictor = model.reconstruct()  # equals model.W up to roundoff
Z = model.Z[0].dense()           # optional for small diagnostic maps
```

[The compact benchmark](../results/compact_benchmark.csv) uses eight tasks with
40 examples and 2,048 features each. Run `python -m experiments.benchmarks.compact_benchmark`
with the single-thread limits above. It uses seven alternating repeats
after a warm-up and 12 iterations per stage. Training preparation is
shared and excluded. Storage counts just the map arrays or their two
factors, excluding optimizer state, predictor matrices and input data.

| Depth | Dense map bytes | Factor bytes | Median CPU, dense / compact | Ratio |
|---|---:|---:|---|---:|
| 1 | 33,554,944 | 263,168 | 102.21 / 45.15 ms | 2.26× |
| 2 | 67,109,888 | 526,336 | 321.53 / 224.10 ms | 1.43× |

The maximum absolute predictor difference was below 3e−15 in this check.
When feature and task counts are similar, dense maps may be smaller.

## Numerical method

Each layer maps P to Q = PZ + LP. The predictor is the input to the final
layer, W_m. We sum the mean logistic or half squared loss over tasks and
use the paper's layer scales λ/φ^(k−1) and γ/φ^(k−1). The MATLAB reference
script `func/init_pHTEMTL.m` multiplies by φ^(k−1). The two conventions
coincide for φ = 1, used for the main synthetic and School runs.

**Eliminate the terminal layer exactly.** For fixed W = U diag(s) Vᵀ, write
Z in the right singular basis and L in the left singular basis. Dropping
off-diagonal entries cannot increase either nuclear norm or the squared
reconstruction error. The remaining scalar problems are

```math
\min_{q_i}\;\frac{\lambda}{2}s_i^2(1-q_i)^2+\gamma|q_i|,
\qquad q_i=\max(0,1-\gamma/(\lambda s_i^2)).
```

Take q = 0 for zero singular values. Any nonnegative split of each q
between Z and L attains the same minimum. We use equal shares when hidden
tasks are enabled. With L = 0 we put the entire mass in Z. The envelope
gradient is U diag(λ s (1−q)²) Vᵀ. During optimization an eigensolve on
the smaller Gram matrix computes the value and gradient. Only final
reconstruction needs the full thin SVD. **Consequently, exact profiling
gives identical shallow predictors with and without L.** This is an
identifiability property of the stated penalty. Alternating methods can
take different optimization paths.

**Earlier layers.** Write Z = ABᵀ and L = CDᵀ. We use the variational
nuclear norm, e.g. the minimum of (‖A‖² + ‖B‖²)/2 over factorizations of Z.
Width min(d, T) suffices. For a given input P, projecting Z onto the row
space of P and L on the right onto the column space of P preserves Q and
cannot increase the penalties. Reverse differentiation through the chain
and L-BFGS jointly update W₁ and the factors. This changes the optimizer.
At finite iterates the factor penalty may upper-bound the nuclear norm.
The reported optimization objective includes this factor penalty.
No global optimum is guaranteed. An iteration limit is also used for
early stopping. A run reaching the cap can have `converged=False`.

## Reproduction results

These are new random splits. Original split IDs were unavailable. We
report mean ± sample standard deviation across trials. ER pools errors
over all test observations. ROC AUC averages per-task AUCs with half
credit for ties. The reference `eval/evalAUC.m` uses the number of cell
rows as its task count, so row-vector inputs can evaluate only the first
task. We always use all tasks. The original evaluation orientation and
random splits may affect comparability.

### School

The 139 tasks have 28 MALSAR features. Each of ten seeds (0–9) reserves
the final quarter of a random within-task permutation for testing. The
training size is floor(0.75 n). We select each model separately by mean
RMSE in ten folds of the training partition and refit on that partition.
Every fold uses only its fitting data to estimate means and scales.
Centering uses 60% local and 40% pooled means, global feature scale
with a 0.4 floor, a 0.4 constant column and pooled response scale.
Errors are converted back to exam score units. The compact grids and
40-step limits are in [school.py](../experiments/school/school.py). All [trial records](../results/school.csv)
include the chosen settings and inner-fold RMSE.

| Model | RMSE ↓ | Paper RMSE | MAE ↓ | Paper MAE |
|---|---:|---:|---:|---:|
| STL | 10.3051 ± 0.1266 | 10.3127 | 8.1484 ± 0.1139 | 8.1472 |
| HTEMTL | 10.0953 ± 0.1190 | 10.1806 | 7.9981 ± 0.0940 | 8.0443 |
| pHTEMTL | 10.1055 ± 0.1169 | 10.1769 | 8.0147 ± 0.0918 | 8.0370 |

Both models beat STL on both metrics in every split. Additional depth
does not improve the means. The rerun did not include the competing
grouping algorithms from Table 1.

### Synthetic classification

Section 6.2 uses 150 features and four orthogonal subspaces of dimensions
3, 4, 4 and 5, with 4, 5, 5 and 6 tasks. Each task gets independent
200/100/100 train/validation/test samples and noise with standard deviation
0.1. The search minimizes validation ER minus AUC over compact grids.
No cluster IDs, ground-truth parameters or test scores enter selection.
The following comparisons use the same 10 seeds (0–9) and 200 training
examples per task.

| Model | ER ↓ | AUC ↑ | Paper ER / AUC |
|---|---:|---:|---:|
| STL | 0.24075 ± 0.01427 | 0.84375 ± 0.01290 | 0.2392 / 0.8535 |
| HTEMTL | 0.21140 ± 0.00787 | 0.87613 ± 0.01013 | 0.2076 / 0.8906 |
| pHTEMTL | 0.21660 ± 0.00953 | 0.86985 ± 0.01068 | 0.2042 / 0.8868 |
| Warm-start initializer only | 0.20110 ± 0.01244 | 0.88790 ± 0.01227 | — |
| Warm-start HTEMTL | 0.20185 ± 0.01028 | 0.88488 ± 0.01175 | 0.2076 / 0.8906 |
| Warm-start pHTEMTL | 0.20285 ± 0.01166 | 0.88192 ± 0.01237 | 0.2042 / 0.8868 |

[Base runs](../results/synthetic.csv) use a logistic STL start for HTEMTL and a
shallow start for pHTEMTL. The optional 300-example rows combine training
and validation after selection. Their ER/AUC means are 0.17235/0.91449
and 0.17995/0.90752. These rows use extra data and are excluded from
paper comparisons.

**Warm-start extension.** [subspace.py](../experiments/synthetic/subspace.py) estimates signed
task affinities from training-only ridge logistic coefficients. It
thresholds the cosine matrix, clips its eigenvalues to obtain a stable
precision matrix, then fits a graph-regularized logistic initializer.
The final objectives remain Eqs. (9) and (12). Their fitting budgets are
five shallow iterations and fourteen progressive iterations. Warm start
and regularization choices use the validation set. Pilot choices used
validation on distinct seeds 420–424. [Full records](../results/subspace.csv)
also include an extra ten seeds (10–19), which give ER/AUC of
0.20330/0.88545 for HTEMTL and 0.20610/0.88312 for pHTEMTL. Across all
20 seeds, these means are 0.20258/0.88516 and 0.20448/0.88252. The
initializer alone gets 0.20133/0.88776. Most of the gain is already
present at initialization. The extra trials place progressive ER slightly
above its paper target overall. Both AUC targets remain unmet.

**Group recovery and ablations.** We rank unordered task pairs by the
symmetrized absolute affinity and measure ROC AUC against group membership.
Diagonal entries are excluded. Over 20 warm-start runs, the exact
STL low-rank representation projector has pair AUC 0.5 because full
column rank makes it the identity. STL absolute cosine achieves 0.8626.
The shallow Z achieves 0.9044. The first and second progressive Z matrices
achieve 0.8888 and 0.8878. These results show group structure but do not
establish improvement with depth. With matched hyperparameters and L = 0,
shallow scores are identical, and progressive ER/AUC is 0.20420/0.88258.
There is no consistent synthetic advantage from enabling L.

## Efficiency and verification

[Benchmark records](../results/benchmark.csv) report the median of seven alternating
CPU-time measurements, one BLAS thread, Python 3.12, NumPy 2.3.5 and SciPy
1.17.0. Inputs are identical within each comparison. The explicit baseline
reconstructs Z and L and evaluates both nuclear norms. The thin-SVD
baseline uses the same scalar minimization as the Gram implementation.

| Shape d × T | Gram vs thin SVD | Gram vs explicit terminal value and gradient |
|---|---:|---:|
| 150 × 20 | 1.51× | 14.97× |
| 467 × 85 | 2.23× | 25.51× |
| 28 × 139 | 2.10× | 8.27× |

Batched logistic loss and gradient were 1.45× faster than the task loop
on the synthetic shape. The largest absolute numerical difference was
below 2 × 10⁻¹⁵. These are kernel timings.

[Complete fitting benchmark](../results/training_benchmark.csv) compares the same
Python optimizer and stopping budget against a per-task logistic loop
with the thin-SVD envelope. Each run includes pretraining and excludes
data generation, search and scoring. Synthetic seed 0, 40 iterations
per stage, one warm-up and 15 alternating repetitions per variant gave
the following median process CPU times.

| Model | Reference | Optimized | Speedup |
|---|---:|---:|---:|
| HTEMTL | 184.0 ms | 141.5 ms | 1.30× |
| pHTEMTL | 343.6 ms | 292.4 ms | 1.18× |

Test ER and AUC were unchanged. Maximum absolute weight difference was
below 1.1 × 10⁻¹². Shared CPU contention affects timings. A shorter
five-repeat pilot ranged from 0.90× for pHTEMTL to 3.05× for HTEMTL.
No speed ratio against the original MATLAB package has been measured.
Tests cover dense equivalence, finite differences through depth three,
regression, fold isolation, hidden ablations, metric ties and the
planted group structure.
