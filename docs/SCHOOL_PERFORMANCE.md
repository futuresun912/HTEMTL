# Scoring School calibration choices with less memory

[Training objective](../htemtl/model.py) · [Validation](../experiments/school/school_update.py) · [Checks](../tests/test_school_performance.py) · [Benchmark](../experiments/benchmarks/school_performance.py) · [Paired measurements](../results/school_performance.csv)

The [student-weighted School procedure](SCHOOL_UPDATE.md) evaluates
15 fitted slope matrices, two intercept choices and nine cohort
penalties per fold. This update keeps all 270 choices, the same rows,
training weights, regularizers and 18-step limits.

## How it works

For a single fitted predictor, group the validation residuals by school
and cohort. Each intercept shift and each cohort effect add a constant
$c_g$ within a group. Write $r_i$ for the uncorrected residual,
$\bar r_g$ for its group mean and $n_g$ for the number of pupils.
Then

```math
\sum_{i\in g}(r_i+c_g)^2
= \sum_{i\in g}(r_i-\bar r_g)^2 + n_g (\bar r_g+c_g)^2.
```

Only the second term depends on calibration. Compute the first directly
from centered residuals to avoid subtracting large sums of squares.
For each choice divide the total by the pupil count before taking the
square root. Each pupil retains equal weight even with uneven groups.

The scorer packs rows by school and cohort. A batched product gives
one base prediction per pupil and slope fit, avoiding a separate copy
of all slopes for each pupil. Padding is limited to four times the
validation row count. Wider cases use one product per nonempty school.
Only observed groups contribute to errors. Calibration coefficients
still come exclusively from the training fold.

The solver also uses the sorted eigenvalues of the smaller Gram
matrix in the terminal penalty. It skips the projection when all
eigenvalues are below or at the threshold. When only one exceeds the
threshold, it needs just the last eigenvector. Otherwise it takes the
active suffix. The correction buffer becomes the gradient in place.

## Paired results

| Measure | Earlier median | Updated median | Earlier / updated, paired median | Lower on |
|---|---:|---:|---:|---:|
| First-fold scoring CPU | 1.830 ms | 1.005 ms | 1.80× | 21/24 |
| First-fold scoring peak | 4.226 MB | 1.403 MB | 3.01× | 24/24 |
| Full suite CPU | 1.780 s | 1.772 s | 1.02× | 13/24 |

First-fold scoring used 66.8% less peak traced memory. The table
combines four timing passes over the same six splits. Each ratio is
computed within a pair before taking the median. The four median
ratios for scoring were 1.46×, 1.98×, 1.90× and 1.73×. For the full
suite they were .83×, .99×, 1.09× and 1.02×. Training dominates the
overall time and these runs show no consistent end-to-end speedup.

All 66 output configurations matched on each pass, including the regularizers,
intercept switches and cohort penalties. Maximum absolute RMSE gaps
were below 2e-14 across the first-fold grids and below 5.4e-15 for
selected cross-validation scores. All reported test RMSEs and MAEs
were identical on all four passes. Floating-point summation order can still
cause small differences on other inputs or systems.

Each implementation ran in a fresh process, alternating order over
seeds 18000–18005 with one BLAS thread. The suite includes data loading,
tenfold selection, refits and testing for all 11 outputs of the
student-weighted procedure. It excludes imports and the separate
historical comparison in the original study. First-fold measurements
reuse the same fitted coefficients within a run and exclude fitting.
Each scoring time averages 20 calls after warm-up. The separate peak measurement uses
Python's tracemalloc and may exclude native allocations. The run used
Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0 on a shared CPU.

## Isolated spectral measurements

We also recorded all 187 terminal-penalty calls from the first training
fold of development seed 17900. Both implementations evaluated the
same 18-by-139 matrices in the same process. Values and gradient
entries agreed within 1e-11. Across 32 pairs of batches, alternating
the execution order, the median CPU times per call were 119.19 and
107.39 microseconds. The median paired speedup was 1.09×, with 22
faster batches. Separate peak traced allocations fell from 66,138 to
46,064 bytes. These timings exclude optimization and validation.

## Reproduce

The first command summarizes the archive. For the paired run place
[school.mat](https://github.com/jiayuzhou/MALSAR/blob/master/data/school.mat)
in `data/` and supply a fresh output path.

```sh
python -m experiments.benchmarks.school_performance
git worktree add --detach ../htemtl-v17 1a357f47b53fd3dd6cba555d4e2d0f48ba23a8ee
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.benchmarks.school_performance --school data/school.mat --baseline ../htemtl-v17 --repeats 4 -o repeat_performance.csv
python -m experiments.benchmarks.school_performance --school data/school.mat --baseline ../htemtl-v17 --spectral
python -m unittest tests.test_school_performance
```
