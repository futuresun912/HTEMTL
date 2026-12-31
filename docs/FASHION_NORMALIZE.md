# Centering the signed gradient descriptors

Can a training-only normalization improve the [176-component study](FASHION_RANK.md)
without extra supervision or an ensemble? All variants keep those training
draw sizes, tasks, regularization, solver budgets and ablation controls.

For each training descriptor x, subtract the mean of the 900 training
descriptors, forming z. Let r be the root mean squared length of these
centered training vectors. Use the same mean and r on all held-out rows.
The new descriptor is z times (r / max(‖z‖, 10⁻⁶))^0.8. The Gaussian
kernel, KPCA and partial whitening then use these inputs. This operation
uses no labels. The only new statistics are the descriptor mean and r.

## Development

[55 training-file validation records](../results/fashion_normalize_dev.csv) compare
each change separately with the unchanged pipeline on seeds 5100–5104.
The first 44,000 official training images provide the training pool and the
remaining 16,000 provide the validation pool. The candidate choices were

- multiplying KPCA rows by (median training length / row length) raised
  to powers −.4, .25, .6 and 1,
- capping KPCA lengths at the training median or 80th percentile,
- shrinking centered descriptor lengths with powers .4 and .8,
- dividing descriptor coordinates by their training standard deviations
  floored at .002, raised to powers .15 and .3, then restoring unit RMS length.

The selection rule required pHTEMTL validation AUC to improve by at least
.0003 with no loss of HTEMTL AUC. Centering with power .8 had the highest
eligible pHTEMTL AUC. Its HTEMTL and pHTEMTL AUCs were .99027 and .99081
versus .98996 and .99042 on the baseline. These are development scores.

## Confirmation

The [80 held-out observations](../results/fashion_normalize.csv) compare only the
frozen variant and the original 176-component pipeline. The ten seeds
180–189 differ from the earlier panels. The source files are the same,
so individual images can recur. Each entry is mean ER / macro AUC.

| Model | Original | Centered | ER / AUC wins |
|---|---|---|---|
| STL | 0.14066 / 0.96222 | 0.14498 / 0.96346 | 4 / 8 |
| HTEMTL | 0.03583 / 0.98972 | 0.03596 / 0.98999 | 5 / 8 |
| pHTEMTL | 0.03437 / 0.99010 | 0.03467 / 0.99038 | 4 / 8 |
| pHTEMTL-L0 | 0.03430 / 0.99010 | 0.03462 / 0.99039 | 4 / 8 |

Both grouped models improve mean AUC and worsen mean ER.
The progressive mean AUC remains .000124 below Table 1's .9905.
Its L = 0 control is again similar. These results and the increased
CPU cost make centering an optional sensitivity check.

Wins count strict improvements over the original pipeline for the same
draw. CPU timing alternates execution order and includes projection,
training and STL selection. It excludes the shared gradient descriptor
encoding, loading and final scoring. The time is repeated on four rows
per variant and draw, counted only once. Median process CPU times on
this shared host were 1.386 s for the original and 1.816 s with centering.

## Reproduction

Use [the same folder and environment](FASHION_RANK.md#reproduction)
and the following two commands.

```sh
python -m experiments.images.fashion_normalize data/fashion --development -o dev.csv
python -m experiments.images.fashion_normalize data/fashion -o confirm.csv
```
