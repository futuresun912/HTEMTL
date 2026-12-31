# Centered regression on the School dataset

The [centered pipeline](../experiments/school/school_centered.py) fits one unpenalized intercept
per school and shares a smaller feature basis across schools. Its
HTEMTL and pHTEMTL fits use the same objective and optimizer as
[htemtl.py](../htemtl/model.py). The [previous School pipeline](../experiments/school/school.py)
remains available.

## Paired comparison

Each of ten permutations (310–319) uses the first floor(0.75 n) rows
per school for training and the remaining students for evaluation.
Both pipelines use the same training and test indices and the same
ten validation folds within each training set. RMSE and MAE pool all
test students in the original score units. Values after ± denote sample
standard deviations over the ten permutations. A student can participate
in more than one split, so these differences are descriptive. The
original paper's split IDs are unavailable.

| Pipeline | Model | RMSE ↓ | MAE ↓ |
|---|---|---:|---:|
| Previous | STL | 10.26453 ± 0.12674 | 8.12016 ± 0.07981 |
| Previous | HTEMTL | 10.03048 ± 0.10183 | 7.94939 ± 0.06242 |
| Previous | pHTEMTL | 10.01499 ± 0.07792 | 7.93398 ± 0.05625 |
| Centered | STL | 10.30961 ± 0.13011 | 8.14786 ± 0.08319 |
| Centered | HTEMTL | 10.01092 ± 0.09648 | 7.91212 ± 0.05607 |
| Centered | pHTEMTL | 10.00179 ± 0.08079 | 7.90331 ± 0.05284 |
| Centered | Pooled ridge | 10.02472 ± 0.08216 | 7.91141 ± 0.06536 |
| Centered | pHTEMTL, L = 0 matched | 10.00173 ± 0.08094 | 7.90259 ± 0.05301 |
| Centered | pHTEMTL, L = 0 reselected | 10.00143 ± 0.08104 | 7.90113 ± 0.05407 |

Compared with the earlier implementation, both centered grouped models
reduce RMSE on nine splits and MAE on all ten. Centered STL is worse on
both metrics on all ten. The progressive fit improves on centered HTEMTL
on six splits for RMSE and eight for MAE. Its mean RMSE is .02294 lower
than pooled ridge, with lower error on eight splits. Disabling hidden
maps yields slightly smaller mean errors in both controls.

Both grouped models in both pipelines improve on the Table 1 reference
means (HTEMTL 10.1806 / 8.0443, pHTEMTL 10.1769 / 8.0370). These are
comparisons across different splits and search settings. None of the
paper's competing grouped methods were rerun here.

The centered STL control uses the same centered input representation
as the grouped models. The pooled control estimates one common slope
by ridge regression using all students with their school means removed.
Both have the same per-school intercept formula as the centered grouped
models. The controls help separate the effects of task centering, global
sharing and hidden maps. The original paper notes that schools can be
similar and exhibit weak group structure. These runs alone cannot
establish a hidden-task advantage.

## Training and selection

For each training fold, subtract each school's feature means and mean
exam score. Divide features by the pooled raw standard deviations with
a lower bound of .3, and responses by the pooled raw standard deviation.
The former pipeline uses a .6 mixture of local means with .4 pooled
means, a .4 floor and an explicit .4 constant.

For the centered solver, assemble the standardized training design A
and diagonalize its Gram matrix. Keep eigenvectors with eigenvalues
above machine epsilon times max(A.shape) times the largest eigenvalue.
This removes constants and exact dependencies from the School design.
Every school uses the same retained basis. Solvers operate entirely in
the reduced coordinates. If P denotes the retained basis divided rowwise
by feature scales, and s denotes the exam score scale, the test prediction
at school t is

```math
\hat y_t(x)=\bar y_t + (x-\bar x_t)^\top P w_t s .
```

Training means determine all offsets. No statistics of test students
enter the construction. The unpenalized local intercept changes the
role of school-level constant features, which now have zero variation
within schools. This approach requires training data for each school.
It does not estimate the intercept of an unobserved school.

Development used only the training partition from seed 300. Preliminary
fold checks explored partial and full centering, scaling floors, task
weights, interaction terms and penalties. We froze full local centering
with the original 28 inputs, equal task contributions in the grouped
loss, a .3 floor and a small candidate set before scoring the new draws.
The new grid comprises (λ, γ, β) = (1, 1, .01), (1, 1, .1) and
(1.5, 2, .05), with φ = 1. We initialize each shallow fit with per-school
ridge at .1 and use compact maps with an 18-iteration cap per stage.
The earlier pipeline uses its original three settings and a cap of 40.
Early stopping is part of both estimators.

Independent regression chooses β from .01, .1 and 1. The pooled ridge
grid is .001, .01 and .1. Each method independently minimizes mean
validation RMSE across ten folds. We then refit on all training rows.
For the L = 0 control, move both halves of the balanced terminal
shrinkage into Z while retaining the same shallow W. This gives the
observed-only initialization. We disable L throughout the progressive fit.
The matched control uses pHTEMTL's selected penalties. The separately
tuned control chooses its own triple within the same search. Shared
selections reuse one fit and count once in each comparison.

## Efficiency and the effect of compression

The [paired runs](../results/school_centered.csv) alternate order after discarding
seed 309 as a warm-up. Median single-thread process CPU time per split
fell from 5.208 s to 2.675 s (1.95× ratio). Both include MAT loading, ten-fold
selection, refitting and evaluation. The new run also includes all pooled
and hidden-map controls. Its smaller iteration cap, different grid and
input processing all affect this timing. The suite time repeats in each
row of a split and pipeline. Count it once.

To isolate compression, [school_projection.py](../experiments/school/school_projection.py)
repeats the same centered fitting schedule with and without projection
on the ten development folds. It evaluates all nine primary candidates
per fold at identical caps. After one warm-up, fitting order alternates.
The [projection audit](../results/school_projection.csv) includes training
preparation and these fits, excluding evaluation. Median fold CPU time
falls from .19015 s to .16398 s (1.16×), with the design reduced
from 28 to 18 columns. Per-student validation score differences stay
below 2.2e−11 for STL and shallow HTEMTL. Progressive factor initialization
seeds null directions with small nonzero values. Removing such directions
can change the finite optimization trajectory. The largest absolute
pHTEMTL score difference was .124 exam points, and the largest validation
RMSE change was .00141.

## School size check

A [post hoc check](../results/school_sizes.csv) refits only the configurations
selected within the training folds. The table groups schools by their
training counts and shows mean pooled test RMSE within each size bin.
The last column gives the mean of the 139 individual school RMSEs,
which gives a small school as much weight as a large school. The
script outputs counts and aggregate scores without individual records.

| Pipeline | Model | ≤ 50 | 51–100 | > 100 | All, school mean |
|---|---|---:|---:|---:|---:|
| Previous | HTEMTL | 10.22763 | 9.81586 | 10.12702 | 9.87074 |
| Previous | pHTEMTL | 10.08498 | 9.84140 | 10.11145 | 9.82699 |
| Centered | HTEMTL | 10.22640 | 9.79407 | 10.10506 | 9.85099 |
| Centered | pHTEMTL | 10.16051 | 9.79845 | 10.09891 | 9.81858 |
| Centered | Pooled ridge | 10.13163 | 9.90497 | 10.07847 | 9.85288 |
| Centered | pHTEMTL, L = 0 matched | 10.16120 | 9.79879 | 10.09846 | 9.81883 |

The centered progressive model reduces mean RMSE for schools with
more than 50 training students. In the smaller group it increases RMSE
by .07553. The distribution of school sizes therefore matters to the
comparison. The aggregate scores from all 90 refits agree with the
primary experiment to within 1e−10. A [separate follow-up](SCHOOL_OFFSETS.md)
tests partial pooling on 20 further permutations.

## Reproduction

Use the [MALSAR School file](https://github.com/jiayuzhou/MALSAR/blob/master/data/school.mat).
The experiments require NumPy and SciPy. Use separate output names to
retain the reported results.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_school_centered
python -m experiments.school.school_centered data/school.mat -o rerun_centered.csv
python -m experiments.school.school_projection data/school.mat -o rerun_projection.csv
python -m experiments.school.school_sizes data/school.mat rerun_centered.csv -o rerun_sizes.csv
```

To select penalties and obtain predictors in the original units with
the same settings, supply per-task lists of training designs and labels.

```python
from experiments.school.school_centered import WithinSchool, candidates, choose

training = (X_train, y_train)
best, cv_errors = choose(training, controls=False)
fold = WithinSchool(*training)
requested = {"pHTEMTL": {best["pHTEMTL"]}}
_, _, w = next(candidates(fold, controls=False, selected=requested))
slopes, offsets = fold.raw_parameters(w)
scores = [x @ a + b for x, a, b in zip(X_test, slopes.T, offsets)]
```
