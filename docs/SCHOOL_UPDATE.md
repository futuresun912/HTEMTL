# School regression with equal student weights

[Experiment](../experiments/school/school_update.py) · [Paired results](../results/school_update.csv) · [Checks](../tests/test_school_update.py)

The original [School experiment](SCHOOL_ABLATION.md) and its default
settings remain available. This extension tests calibration on unrestricted
HTEMTL and progressive fits, with the same choices for pooled ridge,
independent ridge and the model without hidden maps. It uses the 139
schools from [MALSAR](https://github.com/jiayuzhou/MALSAR/blob/master/data/school.mat).
It predicts new pupils in known schools.

## Training and selection

1. Reserve the last quarter of each school's shuffled rows for testing,
   retaining floor(0.75 n) rows for training. Seeds 17000–17009 give ten
   paired splits. Use the same ten inner folds for all pipelines.
2. In each fitting fold, [center within schools](SCHOOL_CENTERED.md)
   and compress the standardized designs into their common training
   span. Multiply the loss of school j by its training size divided by
   the mean training size. Each pupil then has the same squared-error
   weight. The pooled ridge control already weights pupils equally.
3. Use the [centered grids](../experiments/school/school_centered.py)
   with three settings per method and up to 18 optimizer steps per
   layer. For each fit, optionally add a [school intercept shift](SCHOOL_OFFSETS.md)
   estimated from pooled ridge residuals and a [cohort correction](SCHOOL_COHORTS.md)
   fitted on training residuals. Cohorts are the first three one-hot
   columns. Their exact interpretation is unverified. The correction
   has zero weighted sum within each school, so a constant school shift
   leaves it unchanged.
4. Compare all 18 calibration settings per fit, combining the shift
   switch with nine cohort penalties including infinity to disable.
   The 270 validation scores share 15 fitted slope matrices, one set
   of cohort statistics and one pooled shift per fold. On the first
   development fold they agreed with separate scalar predictions to
   within 1.25e-14 RMSE.
5. Select the lowest mean fold RMSE separately for each method and
   refit on the outer training rows. **Plain** restricts selection to
   zero shift and infinite cohort penalty. **Calibrated** includes
   plain as an option. The **matched** control applies pHTEMTL's
   regularization and calibration choices to the observed-only fit.
   The independently selected control can choose different settings.

The training-size power was fixed at one before the paired runs. In a
tenfold screen on the training partition of development seed 16900,
powers 0, .5 and 1 gave calibrated pHTEMTL validation RMSEs of 9.99896,
9.99663 and 9.99536. No outer test scores entered this selection.
All permutations reuse the same dataset and can overlap.

## Results

Entries are mean pupil-pooled RMSE / MAE in exam points, averaged over
ten splits. Lower is better. Original uses the [previous pipeline](SCHOOL_ABLATION.md)
with the same split IDs as both new options.

| Model | Original | Plain | Calibrated |
|---|---:|---:|---:|
| Independent ridge slopes | 10.26272 / 8.12276 | 10.30098 / 8.14411 | 10.29782 / 8.14762 |
| Pooled ridge slopes | — | 10.03000 / 7.91579 | 10.01893 / 7.91043 |
| HTEMTL | 10.04889 / 7.96080 | 10.02907 / 7.92283 | 10.02729 / 7.92831 |
| pHTEMTL | 10.05010 / 7.96043 | 10.02706 / 7.91481 | 10.01418 / 7.91317 |
| pHTEMTL without hidden maps | 10.05000 / 7.96039 | 10.02640 / 7.91464 | 10.01325 / 7.91227 |
| Without hidden maps, matched | — | — | 10.01345 / 7.91295 |

Both calibrated grouped models improved both errors over their original
versions on all ten splits. Independent ridge worsened on average. Its
slopes remain separate, though the optional intercept correction uses
information pooled across schools. Relative to plain fitting, calibration
lowered pHTEMTL RMSE on eight splits and MAE on six. For shallow HTEMTL
it increased mean MAE by .00547 despite improving mean RMSE slightly.

With calibration, pHTEMTL beat shallow HTEMTL on ten splits by RMSE and
eight by MAE. Against pooled ridge, pHTEMTL won seven and four times
respectively. Against each observed-only control it won only three
times per metric. The two controls chose the same settings on nine
splits. The evidence for depth is stronger than for a distinct hidden-map
benefit on these splits. Errors are below the published HTEMTL and
pHTEMTL means, but preprocessing, calibration and split IDs differ.

## Cost

Single-thread median process CPU time per split fell from 4.642 s to
1.608 s. The median paired speedup was 2.91×, with ten faster splits.
The order alternated by seed. Each run includes data loading, tenfold
selection, final refits and test scoring. In the CSV, count time once
per seed for the original suite and once for the new suite. Plain and
calibrated results share the latter measurement.

The comparison includes changes to both computation and estimation.
The new suite compresses centered features, uses an 18-step limit
instead of 40 and changes the regularization grid. It evaluates all
calibration choices together. The timing does not isolate one change.
Measurements used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0.

## Reproduce

Place the MALSAR file in `data/`. The first command reads the archived
measurements. The second requires a fresh output path.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.school.school_update
python -m experiments.school.school_update data/school.mat -o repeat_update.csv
python -m unittest tests.test_school_update
```

Use shuffled lists of per-school training matrices and responses, each
with at least ten pupils. Retain the same school and column order at
prediction time. The returned slopes include any cohort correction.

```python
from experiments.school.school_update import select, refit

best, cv = select((x_train, y_train))
slopes, offsets = refit((x_train, y_train), best)["pHTEMTL"]
scores = [x @ w + b for x, w, b in zip(x_test, slopes.T, offsets, strict=True)]
```

To repeat the development screen, load the training partition using
`training, _ = load_school("data/school.mat", 16900)` from
[school.py](../experiments/school/school.py). Call
`best, cv = select(training, power=p)` for each power and compare
`cv["pHTEMTL"][best["pHTEMTL"]]`.
