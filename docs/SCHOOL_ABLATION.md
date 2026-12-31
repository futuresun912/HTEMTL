# Does the hidden map improve School regression?

[Experiment](../experiments/school/school.py) · [Results by split](../results/school_ablation.csv) · [Earlier School results](guide.md#school)

Use the same 139 schools and the [MALSAR data](https://github.com/jiayuzhou/MALSAR/blob/master/data/school.mat).
Seeds 14000–14009 generate ten additional 75/25 splits within each school.
Every method uses the same ten inner folds, with means and scales learned
from the fitting rows of each fold. Choose the lowest mean validation RMSE
separately per method, refit on the outer training set, and evaluate once
on its held-out quarter. The grids and 40-step limits match the earlier
School experiment. For the observed-only control, the depth-one profiled objective has
the same predictor regardless of how the terminal shrinkage is split.
When both variants use the same hyperparameters we fit that predictor
once and assign all shrinkage to the observed map (double Z, set L to
zero). If only the control needs a setting we fit it directly. Depth two
uses compact maps and separate optimization with or without hidden tasks.

With the control enabled this saves one shallow fit per setting in every
inner fold, or 300 fits across ten seeds. The resulting 40-row CSV,
including hyperparameters and validation scores, matched the original
separate-fit run byte for byte.

| Method | RMSE ↓ | Paper RMSE | MAE ↓ | Paper MAE |
|---|---:|---:|---:|---:|
| STL | 10.27674 ± 0.09214 | 10.3127 | 8.13490 ± 0.08030 | 8.1472 |
| HTEMTL | 10.06198 ± 0.08329 | 10.1806 | 7.98403 ± 0.07658 | 8.0443 |
| pHTEMTL | 10.06014 ± 0.06647 | 10.1769 | 7.98330 ± 0.06784 | 8.0370 |
| pHTEMTL without hidden maps | 10.06010 ± 0.06652 | — | 7.98324 ± 0.06792 | — |

Values are means and sample standard deviations across overlapping splits.
Both grouped methods beat STL on both metrics on all ten splits. Their
means are lower than the paper references, with different random splits
and a reconstructed preprocessing and selection protocol.

Compared with the observed-only control, pHTEMTL won 5/10 times on RMSE
and 4/10 times on MAE. Its mean errors were higher by 0.000044 and
0.000058 respectively. Against the shallow fit it also won 5/10 and 4/10.
The results support sharing information across schools. They do not
establish a consistent advantage from the hidden map or extra depth.

## Reproduce

Place the data at `data/school.mat`. Omit `--ablate` to run the original
three methods. The default starting seed remains zero.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.school.school data/school.mat --first-seed 14000 --trials 10 --ablate --out repeat_school.csv
```
