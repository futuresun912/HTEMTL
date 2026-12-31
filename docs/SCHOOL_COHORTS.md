# Training-only cohort effects on School

The [consensus model](SCHOOL_CONSENSUS.md) shares one slope direction
and shrinks the school intercepts. Can we correct residual variation
within a school while preserving its mean prediction?

## Prediction

```python
from experiments.school.school_cohorts import fit_school_cohorts, select_cohorts

(eta, alpha), cv = select_cohorts((X_train, y_train))
model, slopes, offsets = fit_school_cohorts(X_train, y_train, eta=eta, alpha=alpha)
pred = [x @ w + b for x, w, b in zip(X_test, slopes.T, offsets)]
```

Use the [MALSAR School](https://github.com/jiayuzhou/MALSAR/blob/master/data/school.mat)
feature order. We define a cohort by the active one of the first three
columns. They must be one-hot in both training and query rows. Each
list element represents the same school in training and evaluation.
Shuffle **within** each school before calling the selector, with at
least ten training observations per school.

The returned `model` is the original rank-one progressive model in
reduced coordinates. Use the raw slopes and offsets for prediction.
The adjusted slopes can have higher rank. This optional calibration
step changes the predictor and cannot establish a hidden-map advantage.

### What the cohort indicators mean

[Evgeniou, Micchelli and Pontil (2005)](https://jmlr.csail.mit.edu/papers/volume6/evgeniou05a/evgeniou05a.pdf#page=17)
list exam year among the inputs of this benchmark. The MALSAR MAT file
contains X and Y without column names. Its 28th feature is constant.
Across the 15,362 rows, indicators 1–3 have counts 4,915, 4,514 and
5,933. There are 304 observed school-by-indicator groups. Within each
group, columns 4 and 5 are constant. This pattern is consistent with a
cohort encoding, but the column-to-year mapping is unverified.
Calibration uses only the observed groups and requires no chronological
interpretation. The split evaluates new pupils within known schools.
It does not evaluate forecasting a future year.

To check these counts without using any labels, run the following.

```python
from scipy.io import loadmat
import numpy as np

schools = loadmat('data/school.mat', variable_names=['X'])['X'].ravel()
x = np.vstack(schools)
assert x.shape == (15362, 28) and np.all(x[:, -1] == 1)
assert np.all(x[:, :3].sum(1) == 1) and np.isin(x[:, :3], [0, 1]).all()
assert x[:, :3].sum(0).tolist() == [4915, 4514, 5933]
for d in (3, 5):
    assert sum(len(np.unique(a[:, :d], axis=0)) for a in schools) == 304
```

## Constrained residual fit

For one school, let Z contain its three indicator columns, n their
column sums and r the training response minus the consensus prediction.
Choose effects d to minimize

```math
\|r-Zd\|^2+\alpha\|d\|^2,\qquad n^\top d=0.
```

Write $s=Z^\top r$. Since the indicators are disjoint,
$Z^\top Z=\mathrm{diag}(n)$. Solving the constrained system gives

```math
\mu=\frac{\sum_c n_c s_c/(n_c+\alpha)}
            {\sum_c n_c^2/(n_c+\alpha)},\qquad
d_c=\frac{s_c-\mu n_c}{n_c+\alpha}.
```

Add d to the three raw indicator slopes. Absent cohorts receive zero.
A school with only one observed cohort also receives zero. The
constraint preserves each school's mean prediction on its training
rows, including the existing intercept adjustment. An infinite penalty
disables the correction.

## Efficient joint selection

Each outer split retains the original per-school training fraction
(floor of 75%). Select the smallest mean inner tenfold RMSE over the
[original nine slope penalties](../experiments/school/school_consensus_study.py) and
$\alpha\in\{\infty,5,10,20,35,50,75,100,200\}$. The candidate grid
was motivated by a training-fold pilot on permutation 600. Permutations
share pupils, so this is repeated-split evidence on one population.

Each inner fold gets fresh centering, projection, scaling, weighting,
intercept adjustment and cohort statistics. Precompute the fold boundaries
once. Cache $Z^\top X$ and $Z^\top y$ in each training fold. Then
$s=Z^\top y-Z^\top X w-nb$ needs only small matrix products for each
slope w and intercept b. Broadcast the nine corrections together.
The 81 combinations require 90 consensus fits over ten folds and one
final refit, the same count as the original nine-candidate search.
There is no need to train a separate progressive model for each
cohort penalty.

## Results on the same 20 permutations as the consensus study

Each value averages per-split student-pooled errors in exam points
on seeds 610–629. The full test partition contains 3,890 students
from 139 schools. Group sizes use the number of training students.
Wins count splits with a lower error after joint selection.

| Training size | Consensus RMSE / MAE | With correction RMSE / MAE | Wins RMSE / MAE |
|---|---:|---:|---:|
| All | 10.01250 / 7.92752 | 9.99954 / 7.91816 | 19 / 18 |
| ≤ 50 | 10.11644 / 8.05148 | 10.09280 / 8.03534 | 20 / 16 |
| 51–100 | 9.81220 / 7.76521 | 9.81497 / 7.76813 | 9 / 7 |
| > 100 | 10.11951 / 8.00897 | 10.09866 / 7.99292 | 19 / 19 |

The mean gains were 0.01296 RMSE and 0.00935 MAE. The medium-size
group worsened slightly on both metrics. The selected η stayed the
same on 18 splits, where the mean gains were 0.01313 and 0.00959.
The selector chose cohort penalties 50, 75 and 100 on 11, 7 and 2
splits respectively. The disabled column agreed with all 180 baseline
validation scores to within 5.33e-15. All final fits reported convergence.

These values are numerically below the paper's pHTEMTL results of
10.1769 / 8.0370. Split IDs, rank restriction, regularization and
calibration differ. This comparison cannot verify the original
protocol or isolate the effects of hidden tasks.

The median CPU time for selection plus refitting was 0.963 s for the
nine-setting baseline and 0.853 s for the 81-setting search. The run
discarded a warm-up on seed 609, alternated order, and excluded data
loading, outer splitting and test scoring. Host load varied substantially.
The median **paired** time ratio was only 1.025 and the new search was
faster on 12 splits. Mean times were 1.687 and 1.682 s. The main gain
was evaluating nine times as many settings at comparable cost.

### Cost of scoring the nine cohort penalties

[The scoring benchmark](../results/school_cohort_timing.csv) compares nine calls
to the same routine, one per penalty, with one vectorized call. Both
methods reuse the same fitted predictor (η = 1), precomputed cohort
statistics and base validation errors. The median CPU cost fell from
1.019 to 0.369 ms per set of nine scores (2.76×). The largest absolute
RMSE difference was 1.25e-14 or less. This measures the scoring step
only. For each of the ten inner folds on permutation 600, discard a
warm-up, alternate method order across folds and average 20 calls.
Full model fitting, preparing the inputs and selecting η are excluded.

## Reproduction

Use the same MAT file as [the previous study](SCHOOL_CONSENSUS.md).
[The CSV](../results/school_cohorts.csv) contains aggregate results only. The
timings repeat across size groups, so count them once per method and
seed by filtering to `group=all`. The study checks that the disabled
column reproduces all nine original validation RMSE values on every
split, with a maximum tolerance of 1e-10.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_school_cohorts
python -m experiments.school.school_cohort_study data/school.mat -o rerun_cohorts.csv
python -m experiments.school.school_cohort_study data/school.mat --timing -o rerun_timing.csv
```
