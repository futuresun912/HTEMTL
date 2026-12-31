# School cross-validation speed and numerical agreement

[School protocol](SCHOOL_ABLATION.md) · [Experiment](../experiments/school/school.py) · [Benchmark](../experiments/benchmarks/school_cv.py) · [Paired runs](../results/school_cv.csv) · [Tests](../tests/test_school_cv.py)

The [progressive solver](../htemtl/model.py) reuses the forward product
`W @ A` during backpropagation and writes gradients directly into a single
flat array. The objective, initial values and solver limits are unchanged.

The School experiment now validates each fold once, multiplies each
school's data by all candidate weight vectors together and computes one
scaled residual norm per candidate. Pooling all rows preserves the original
sample weighting across differently sized schools. The batch keeps all
candidate weights and validation residuals in memory. Selection still
uses the mean of ten fold RMSEs separately for each method. Test evaluation
uses the original RMSE and MAE implementation.

## Measurements

The paired comparison uses seeds 16000–16005 on all 139 schools with
`--ablate`. Each version runs in a fresh process with one BLAS thread and
the order alternates by seed. Total CPU time includes data loading, cross-
validation, refits and testing, excluding imports. A separate first-fold
measurement scores the twelve fitted candidates twenty times after one
warm-up, excluding all fitting. Speedups are medians of paired ratios.

| CPU time | Earlier median | Updated median | Paired speedup | Faster splits |
|---|---:|---:|---:|---:|
| Full trial | 8.260 s | 7.184 s | 1.17× | 4/6 |
| First-fold scoring | 37.46 ms | 2.25 ms | 19.97× | 6/6 |

All 24 method and split combinations selected the same settings. Maximum
absolute differences were 1.85e-12 or less for first-fold standardized
scores, 6.79e-13 for selected validation RMSE and 9.19e-13 for test
RMSE or MAE in exam units. Floating-point reductions can differ slightly.
This checks numerical agreement on these splits. Timings on this shared
CPU varied considerably and two complete trials slowed down. Fitting
dominates total runtime, so the scoring gain applies to one step only.

For a separate allocation check, a depth-two objective and gradient call
on synthetic Gaussian data with 28 features, 139 tasks and 120 rows per
task used the following peak traced bytes after a warm-up.

| Model | Earlier | Updated | Reduction |
|---|---:|---:|---:|
| Hidden | 376,840 | 308,392 | 18.2% |
| Observed only | 351,000 | 289,208 | 17.6% |

These `tracemalloc` peaks exclude preparation and optimization. They measure
allocations visible to Python for a single call. Whole-process memory use
may differ. Measurements used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0.

## Reproduce

Run the first command to summarize the committed CSV. For a fresh comparison
place [school.mat](https://github.com/jiayuzhou/MALSAR/blob/master/data/school.mat)
at `data/school.mat` and use a new output path. The benchmark checks that
all chosen settings match and fails on absolute score differences above
`1e-8`. Passing only `--baseline` repeats the allocation check and summarizes
the stored CSV.

```sh
python -m experiments.benchmarks.school_cv
git worktree add --detach ../htemtl-v15 f4b97399835d13fae04fa33c7ce97171aebfbec2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.benchmarks.school_cv --baseline ../htemtl-v15 --school data/school.mat -o repeat_school.csv
```
