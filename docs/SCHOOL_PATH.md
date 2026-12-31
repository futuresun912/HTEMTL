# Batched School cross-validation

[Tenfold selector](../experiments/school/school_path.py) · [Size-dependent option](../experiments/school/school_size_path.py) ·
[Tests of the solver](../tests/test_school_path.py) · [Tests of the size option](../tests/test_school_size_path.py)

Evaluate the same 81 settings as [the cohort study](SCHOOL_COHORTS.md)
with cached fold statistics and batched rank-one optimization. Across
20 fresh School permutations the median paired speedup for selection
and refitting was **2.24×**. All 20 selected pairs and all 77,800
held-out predictions, counting repeats, matched exactly.

## Usage

```python
from experiments.school.school_cohorts import fit_school_cohorts
from experiments.school.school_path import select_path

(eta, alpha), validation = select_path((x_train, y_train))
model, slopes, offsets = fit_school_cohorts(x_train, y_train, eta=eta, alpha=alpha)
scores = [a @ w + b for a, w, b in zip(x_test, slopes.T, offsets, strict=True)]
```

Supply lists of within-school shuffled training rows in the
[MALSAR format](SCHOOL_COHORTS.md). Each school needs at least ten
training pupils, and columns 1–3 must be the binary one-hot indicators.
Use `slopes` and `offsets` in the original feature coordinates for prediction.
The returned model is the consensus model before residual calibration.

## Computation and isolation of held-out rows

1. Split each school into the same ten contiguous chunks as
   [school.fold](../experiments/school/school.py). For chunk j of one school, store its
   size, mean and centered scatter of the concatenated row
   $z=[x,y]$. Use prefix and suffix sums to exclude the held-out
   chunk from totals and the within-chunk part of the scatter.
2. In a fold, let $J$ index the nine training chunks, with sizes
   $n_j$, means $m_j$ and centered scatter matrices $S_j$. For
   $n=\sum_{j\in J} n_j$ and $m=\sum_{j\in J} n_j m_j/n$ the
   within-school scatter is

```math
S=\sum_{j\in J} S_j + \sum_{j\in J} n_j(m_j-m)(m_j-m)^\top.
```

3. Compute the pooled standard deviations by combining the school
   means and scatter matrices. Apply the same .3 feature floor and
   rank cutoff as [WithinSchool](../experiments/school/school_centered.py). Diagonalize
   the standardized within-school feature scatter once per fold.
   In this basis the ridge initialization uses elementwise division
   by the normalized eigenvalues plus .001. The consensus fit and
   intercept correction use the same transformed moments.
4. Batch the nine values of η in the [alternating solver](../experiments/school/school_consensus.py).
   Each has its own loadings, direction, majorization parameter,
   objective, zero-model alternative and stopping test. Remove
   converged candidates from the batch. Only the final refit needs
   to build the compact task and hidden maps.
5. Recover cohort sums from the first three rows of $S+nmm^\top$.
   These are cross-products of the binary indicators with each
   feature and the response. Evaluate all nine cohort penalties
   for every slope fit on the same held-out rows. Minimize the
   average of the ten pupil-pooled validation RMSEs.

The code stores ten scatter blocks per school. Memory for this part
scales as $O(10T(d+1)^2)$ for T schools and d input columns. Use the
[reference selector](../experiments/school/school_cohorts.py) on very wide designs. Numerical
order differs between paths and can affect late stopping iterations.
If the gap between the two lowest validation scores is at most
$10^{-8}\max(1,\mathrm{RMSE}_{min})$, the selector runs the reference
calculation to resolve the tie. Tests include changes of magnitude
$10^{20}$ to held-out rows, direct comparisons of statistics, batched
slopes, intercepts and all 81 validation errors.

## Paired speed and predictive checks

[Script](../experiments/school/school_path_study.py) · [Timings](../results/school_path.csv) ·
[Errors by group](../results/school_path_groups.csv)

Seeds 640–642 checked the numerical implementation using training
data only. We discarded a warm-up at 649 and alternated timing order
over seeds 650–669. Each method gets the same training data, 90
inner slope fits and 81 settings. Single-thread process CPU excludes
loading, outer partitioning and test scoring. The final predictor uses
the same refit in both arms. The maximum absolute difference over
1,620 validation scores was below 1.34e−10.

| Operation | Reference median | Batched median | Median paired speedup | Faster / 20 |
|---|---:|---:|---:|---:|
| Tenfold selection | .32679 s | .13769 s | 2.44× | 19 |
| Selection and refit | .34788 s | .15693 s | 2.24× | 18 |

The medians are computed separately for each column. The full
paired speedup ranged from .66× to 5.55× on a shared host.

To check the earlier calibration result, compare the selected
cohort model with the best setting in the uncorrected column of
the reference grid, refitting both on the complete outer training
partition. This comparison measures the incremental value of the
calibration and its training-only selection. The batched solver
does not change the selected predictor on these permutations.

| Outer training size | Consensus RMSE / MAE | Cohort RMSE / MAE | Lower RMSE / MAE out of 20 |
|---|---:|---:|---:|
| All | 10.08335 / 7.97206 | 10.06720 / 7.96267 | 20 / 19 |
| ≤ 50 | 10.24301 / 8.16535 | 10.21941 / 8.15003 | 19 / 17 |
| 51–100 | 9.83177 / 7.78204 | 9.83245 / 7.78796 | 11 / 5 |
| > 100 | 10.21126 / 8.05746 | 10.18602 / 8.03920 | 20 / 20 |

The mean errors for medium-sized schools again increased slightly.
Each split had 3,890 test pupils across the same 139 schools, after
retaining floor(75%) of each school's rows for training. Bins use
outer training counts, with 37, 55 and 47 schools respectively.
The splits reuse the same observations. These results describe new
pupils within observed schools. They cannot establish a general
hidden-task advantage or performance at new schools.

## Optional size-dependent correction

[Separate study](../experiments/school/school_size_study.py) · [Results](../results/school_size_path.csv)

```python
from experiments.school.school_size_path import select_size_path, fit_size_path

(eta, alphas), profile = select_size_path((x_train, y_train))
model, slopes, offsets = fit_size_path(x_train, y_train, eta=eta, alphas=alphas)
```

First select the common η and α using the ordinary procedure.
Hold η fixed. Allow each of the three pre-existing training-size bins
to choose its own α using the same nine candidate values, including
disabling the correction. Score each candidate by the mean of ten
within-bin RMSEs. This reuses the validation predictions from the joint
grid without extra model fits. Prefer the common penalty for numerical
ties or an absent bin. The profile matrix has one row per size bin
and one column per α, with missing bins marked NaN.

We used another 20 permutations, 680–699, alternating order after
a discarded warm-up at 679. Only paired comparisons within this table
measure the change from shared to size-specific penalties.

| Outer training size | Shared α RMSE / MAE | Three α values RMSE / MAE | Lower RMSE / MAE out of 20 |
|---|---:|---:|---:|
| All | 9.99751 / 7.90681 | 9.99663 / 7.90591 | 13 / 14 |
| ≤ 50 | 10.14112 / 8.06255 | 10.12969 / 8.05493 | 12 / 12 |
| 51–100 | 9.81732 / 7.77361 | 9.81791 / 7.77242 | 10 / 11 |
| > 100 | 10.08353 / 7.96249 | 10.08391 / 7.96316 | 3 / 2 |

Size-dependent calibration helped most in the small group. Medium
schools had lower MAE and slightly higher RMSE. Large schools tied on
12 splits and had slightly higher mean errors. The overall reduction
was under .001 exam points on both metrics. The optional extension
used 1.009× the summed CPU time for selection and refitting on these
splits. The shared α remains a reasonable starting point.
Timing columns in this CSV repeat across size groups, so use only
the rows with `group=all` for runtime summaries.

## Reproduction

Use the [School data file](https://github.com/jiayuzhou/MALSAR/blob/master/data/school.mat)
and run from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_school_path tests.test_school_size_path tests.test_school_cohorts tests.test_school_consensus
python -m experiments.school.school_path_study data/school.mat --timings new_timing.csv --results new_groups.csv
python -m experiments.school.school_size_study data/school.mat -o new_size.csv
```
