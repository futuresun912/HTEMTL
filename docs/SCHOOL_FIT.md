# Training one calibrated School predictor

[API](../experiments/school/school_update.py) · [Tests](../tests/test_school_performance.py) · [Benchmark](../experiments/benchmarks/school_fit.py) · [Paired timings](../results/school_fit.csv)

Use this path for predictions on new pupils in the same schools. It
keeps the [student-weighted protocol](SCHOOL_UPDATE.md), with all 54
settings for the requested method and ten training folds. The complete
comparison remains available with `select(training)`.

```python
from experiments.school.school import load_school
from experiments.school.school_update import fit_school

training, (query, _) = load_school("data/school.mat", seed=19000)
model = fit_school(*training, method="pHTEMTL")
predictions = model.predict(query)
print(model.settings, model.cv_rmse, predictions[0][:3])
```

For your own rows, shuffle pupils within each school before calling
`fit_school(x, y)`. Pass one matrix and target vector per school with
at least ten training rows each. The first three columns are one-hot
cohort indicators. Keep school and column order fixed for prediction.
Pass a zero-row matrix for any school with no new pupils. Predictions
are in raw exam points. The model exposes slopes, intercepts, the
selected regularizers, shift switch and cohort penalty in `settings`,
and the mean validation RMSE. No query labels are required.

## What changes

Each fold still trains a shallow model for every progressive start.
It can omit the other progressive model and the separate ridge grids.
It keeps the ridge initialization and pooled calibration slope used
by the requested model. The number of grouped optimizations during
tenfold selection falls from 90 to 30 for HTEMTL and 60 for either
pHTEMTL or its observed-only control (`method="pHTEMTL-L0"`).
Training multiple methods with the default selector shares their
shallow starts. Use the [full study](SCHOOL_UPDATE.md) for matched
controls and comparisons with calibration disabled.

The terminal penalty in the [solver](../htemtl/model.py) now uses a
partial eigensolve on small, rectangular problems dominated by a few
directions. For a Gram eigenvalue s above the shrinkage threshold
t = γ / λ, the contribution is γ(1 − t / (2s)). The remaining terms
sum to λ / 2 times the trace left after subtracting those active
eigenvalues. Only active eigenvectors enter the gradient correction.
This evaluates the same objective and keeps the full factor width.

The shortcut applies to float64 Gram matrices of order 12–64 with
aspect ratio at least four in the predictor. For a trace at most t,
all directions are inactive. Otherwise the solver requests only
eigenvalues above t when a single diagonal entry accounts for at
least a quarter of the trace. It uses the full spectrum for very
small relative thresholds to limit cancellation, for unsafe spectral
bounds or if the partial solver fails.

## Held-out errors

The [48 fitted configurations](../results/school_scores.csv) cover
eight within-school 75/25 permutations (19000–19007). Count each split
once. The same pupils can recur across splits. Results are mean test
errors in exam points, pooled over pupils within each split.

| Calibrated model | RMSE ↓ | MAE ↓ | Paper RMSE / MAE |
|---|---:|---:|---:|
| Independent ridge | 10.305741 | 8.177800 | — |
| Pooled ridge | 10.061068 | 7.962955 | — |
| HTEMTL | 10.053235 | 7.978901 | 10.1806 / 8.0443 |
| pHTEMTL | 10.041503 | 7.963884 | 10.1769 / 8.0370 |
| pHTEMTL without hidden maps | 10.040913 | 7.963992 | — |
| Without hidden maps, matched settings | 10.040913 | 7.963992 | — |

Both grouped methods beat independent ridge on both metrics on every
split. Compared with pooled ridge, pHTEMTL had lower mean RMSE and
slightly higher MAE. Its observed-only control selected the same
settings as pHTEMTL on all eight splits. The hidden model improved
RMSE on only one split and MAE on four. This supports sharing
information across schools but gives little evidence for an additional
benefit from hidden maps. [Table 1 values](SCHOOL_ABLATION.md) are
reference points. Preprocessing, calibration and split IDs differ.

A separate replay of all 110 plain, calibrated and matched rows of
the [previous study](SCHOOL_UPDATE.md) on seeds 17000–17009 selected
the same settings. Maximum changes in validation and test errors were
below 2.5e-14.

## Paired CPU time

| Requested | Earlier median | Current median | Paired speedup | Faster |
|---|---:|---:|---:|---:|
| All five calibrated models | 2.098 s | 2.111 s | 0.95× | 7/16 |
| HTEMTL alone | 2.055 s | 0.505 s | 3.98× | 16/16 |
| pHTEMTL alone | 2.075 s | 1.097 s | 1.87× | 15/16 |

The table combines two timing passes on the same eight permutations
(seeds 19000–19007). All selected regularizers, intercept switches and
cohort penalties matched the earlier version on both passes. Across
the 40 method/split choices and separate single-model runs, the largest
absolute differences were below 3.1e-14 for validation RMSE and 2.2e-14
for both test RMSE and MAE. The single-model savings come primarily
from skipping unrelated fits. Timings for all five models together
varied across runs and show no reliable overall speedup.

Timings use CPU seconds on a shared host with one BLAS thread. Each
version runs in a separate process with alternating order by seed.
The clock covers tenfold selection and refitting the requested
calibrated models on all training rows. Imports, loading, test
prediction and scoring are excluded. The earlier version selects all
five methods and then refits only the requested models. Its same
selection time contributes to each comparison on a split. Each new
single-method timing includes its own selection and refit. The speedup
column reports the median of within-pair ratios.

An isolated check used 187 training predictors from the first fold of
development seed 17900. Values and gradients agreed within 1e-11.
Over 32 alternating batches, median CPU time per terminal penalty
fell from 104.54 to 77.47 microseconds, with a median paired ratio of
1.32× and 30 faster batches. Peak traced allocation rose from 46,064
to 47,624 bytes. This timing excludes the rest of optimization.

## Reproduce

Put [school.mat](https://github.com/jiayuzhou/MALSAR/blob/master/data/school.mat)
in `data/`. The first command reads the archived CSV without the dataset.
Use a fresh output path for new timings.

```sh
python -m experiments.benchmarks.school_fit
python -m experiments.benchmarks.school_fit --scores
git worktree add --detach ../htemtl-v18 28c585198f2b6a1aff77afdc162f66507c24ed24
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.benchmarks.school_fit --baseline ../htemtl-v18 --school data/school.mat --repeats 2 -o repeat_fit.csv
python -m experiments.benchmarks.school_fit --scores --school data/school.mat -o repeat_scores.csv
python -m experiments.benchmarks.school_performance --baseline ../htemtl-v18 --school data/school.mat --spectral
python -m unittest tests.test_school_performance
```
