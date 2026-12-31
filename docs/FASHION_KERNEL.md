# Fashion-MNIST with two gradient scales and a shared origin

With a common kernel PCA origin and a mixture of smoothed and unfiltered
gradients, pHTEMTL reached **.03130 ER / .99099 AUC** on ten new draws.
Both grouped models cleared their Table 1 means without pooled class
labels. Median CPU time per split increased by 32% on this host.

## The question

In a comparison between two clothing categories, each task has only
20 training images. The sample mean of its projected features can be
noisy. It is also a different origin for every binary task, which can
affect sharing across the 45 tasks. We tested how much of this local
translation is needed once the training kernel PCA has already centered
all 900 training images together.

## Representation and solver

- Compute the original [smoothed gradient map](../experiments/images/fashion_features.py)
  and the [raw-pixel gradient map](../experiments/images/fashion_edges.py) on the same image.
  Both have 16 signed bins with linear interpolation and horizontal
  reflection pooling. Their grids and bin order agree. For the mixed
  version, add the two unit feature vectors and normalize the sum to
  unit length, with a 1e−6 floor. This keeps the 1,568 coordinates of a
  single descriptor. Compute both scales in batches of 128.
- Apply the [training-only radial normalization](FASHION_NORMALIZE.md)
  with power .8. Fit RBF kernel PCA on the 900 training descriptors,
  retaining 176 directions and whitening power .48. A kernel temperature
  t gives exp(−t ‖x−y‖²/2). Project each requested evaluation image
  ID only once per split and restore its positions in the tasks. No
  statistics are estimated across evaluation examples.
- For each task, let μ be the mean of its 20 projected training rows.
  Subtract qμ from training and query vectors before dividing by the
  training RMS of the translated coordinates. Add a constant column.
  With q = 1 this is the old task centering rule. With q = 0 all tasks
  use the common kernel PCA origin. The multiplier q controls the
  shift toward the local origin. RMS normalization and the intercept
  remain active even at q = 0.
- Use the same [shallow and progressive fits](FASHION_RANK.md). Each
  grouped model starts from logistic STL at β = .1. Shallow and
  progressive stages have a 35-step cap and (λ, γ, β) = (.25, .25, .025).
  The full progressive fit and its L = 0 control share the shallow
  predictor and initial product. Independent STL selects its own
  penalty by validation ER minus AUC.

No pooled class labels, supervised transfer, external training data,
or category-pair features are used in this representation. The task
sampler uses labels for balanced assignment, then the solver receives
the 45 binary tasks. As in the earlier studies, descriptor extraction
and the number of components differ from the paper's pixel PCA.

## Development on the official training file

All fitting images come from the first 44,000 training examples.
The remaining 16,000 supply the validation pool. Exploratory runs used
seeds 7200–7206, 7211–7214, 7231–7234, 7251–7253 and 7261–7264. They
considered kernel temperature and spectral scaling, raw and smoothed
gradient mixtures, gray-level features, orientation pooling, task
centering and intercept strength. These preliminary comparisons
narrowed the settings to the following validation screen.

The [final grid](../results/fashion_kernel_dev.csv) uses new seeds 7300–7304.
Among settings whose mean progressive validation ER is at most that
of the original centered reference, select the largest mean progressive
validation AUC. The selected row is marked in bold. Values are means
of ER and macro AUC, using all five draws. The task count, per-task
training budget and grouped penalties remain the same in every row.

| Features | Temperature | q | HTEMTL | pHTEMTL |
|---|---:|---:|---:|---:|
| Smooth | 7 | 1.0 | 0.033222 / 0.990609 | 0.031689 / 0.990936 |
| Smooth | 7 | 0.3 | 0.029711 / 0.991375 | 0.028933 / 0.991765 |
| Smooth | 7 | 0.0 | 0.029778 / 0.991419 | 0.029244 / 0.991815 |
| Mixed | 6 | 1.0 | 0.031778 / 0.991256 | 0.031022 / 0.991209 |
| Mixed | 6 | 0.3 | 0.029267 / 0.991733 | 0.028889 / 0.991847 |
| **Mixed** | 6 | 0.0 | 0.030000 / 0.991766 | **0.029022 / 0.992202** |
| Mixed | 7 | 1.0 | 0.032556 / 0.990632 | 0.031400 / 0.990839 |
| Mixed | 7 | 0.3 | 0.029222 / 0.991735 | 0.028533 / 0.992119 |
| Mixed | 7 | 0.0 | 0.029689 / 0.991745 | 0.028933 / 0.992131 |

This selected the mixed features with t = 6 and q = 0. The full shift
to the common origin accounted for much of the improvement in this
screen. With smoothed descriptors alone, the same change increased
mean pHTEMTL validation AUC by .00088. The final mixed setting had
the highest progressive validation AUC. Other settings gave slightly
lower validation ER. These scores measure model selection on reused
validation draws. The held-out comparison tests the changes together.

## Paired confirmation

[All 80 test records](../results/fashion_kernel.csv) use fresh seeds 300–309.
Per task and class the split takes 10 training images from the official
training file, then 100 validation and 100 test images from disjoint
parts of the official test file. No image is both a validation and
a test example within a draw. Draws can reuse images, so this is a
descriptive comparison. The earlier arm uses the centered smoothed
descriptor at t = 7 and q = 1. Wins count strict improvements by the
selected arm on matched draws.

| Model | Earlier ER / AUC | Selected ER / AUC | ER / AUC wins |
|---|---|---|---|
| STL | 0.147078 / 0.963241 | 0.102733 / 0.962587 | 10 / 1 |
| HTEMTL | 0.035833 / 0.989854 | 0.032311 / 0.990413 | 10 / 9 |
| pHTEMTL | 0.034122 / 0.990348 | 0.031300 / 0.990989 | 10 / 9 |
| pHTEMTL-L0 | 0.034067 / 0.990347 | 0.031256 / 0.990989 | 10 / 9 |

The Table 1 reference ER / AUC values are .0699 / .9865 for HTEMTL
and .0710 / .9905 for pHTEMTL. The selected HTEMTL model reached
its AUC reference on ten draws and pHTEMTL on eight. The progressive
mean exceeded the reference by 0.000489. Its sample standard deviation
was 0.000852, down from 0.001408 in the earlier version. Shared images
across draws and differences in preprocessing limit comparisons to
the original paper.

Compared with the selected shallow model, the progressive fit improved
ER on 8 and AUC on 10 draws. Its mean AUC equaled that of L = 0,
with a slightly higher mean ER. The L = 0 fit also includes a second
optimization stage. These comparisons do not establish a benefit specific to the
hidden map.

## CPU time

The table gives single-thread process CPU seconds. Each arm encodes the
held-out file once per process and reuses those descriptors. After seed
302 the host stopped the first process. A second run completed seeds
303–309 with allocator trimming and the identical code and settings.
The held-out column shows the two one-time costs in order. Other entries are
medians over ten seeds, alternating execution order. Preparation includes
training-image encoding, fitting the kernel and projecting the images.
Fitting includes STL selection and the three grouped fits. The last
column excludes initial held-out encoding, loading, splitting and final
scoring. Time columns repeat across the four model rows and should be
counted once per arm and draw.

| Pipeline | Held-out encoding once | Preparation | Fitting | Per split |
|---|---:|---:|---:|---:|
| Earlier | 6.935 / 5.972 | 1.497 | 0.559 | 2.054 |
| Selected | 9.229 / 9.631 | 1.897 | 0.707 | 2.711 |

Median per-split CPU time increased by 32%, including a second
gradient pass. Restricting the cross-kernel to
the distinct requested IDs reduces its size. This experiment times the
combined changes. The implementation checks numerical agreement with
the previous projection when using the original settings.

## Reproduce

Use the [Fashion-MNIST files](IMAGES.md#reproduce) and run from the
repository root. The development command reads only the training
images and training labels. The confirmation command uses the fixed
setting stored in the script. The tests check that it is the same
choice obtained from the archived validation grid.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v tests.test_fashion_kernel
python -m experiments.images.fashion_kernel data/fashion --development -o rerun_kernel_dev.csv
python -m experiments.images.fashion_kernel data/fashion -o rerun_kernel.csv
```

## Fit once and score new images

The [standalone predictor](../experiments/images/fashion_predict.py) needs only training images
and their task labels. Supply raw pixels on the 0–255 scale. Each task
has its own binary labels (0/1 or −1/+1). Images must have shape
(tasks, examples per task, 784). The settings above use 45 × 20 images.
Queries need no labels or task assignments. The result has one score
per image and task. Use a zero cutoff for positive predictions.

```python
from experiments.images.fashion_predict import fit_fashion

model = fit_fashion(train_images, binary_labels, depth=2)
scores = model.predict(new_images, batch_size=2048)
```

For shallow HTEMTL set depth=1. The model retains training-derived
descriptor vectors, so handle it as training data. Each query batch
computes one cross-kernel with all training descriptors. The fitted
predictor absorbs KPCA centering, basis, task scales and weights into
a coefficient matrix and bias. With 10,000 images and 900 training
rows the largest cross-kernel has 1,843,200 entries at the default
batch size, down from 9,000,000 entries for one full batch.

In a first single-precision check, 2 of 4.5 million binary decisions
changed near zero. The predictor now recomputes near-zero rows with
double-precision coefficients and accumulation. The margin is a heuristic.
The [recheck](../results/fashion_predict.csv) on seeds 300–309 compared all
10,000 queries across all 45 tasks per fitted progressive model. No
decisions changed and the largest absolute score difference was below
2.41e−5. The same task-specific test subsets reproduce each split's
ER and AUC. This all-task check measures agreement, including on
unrelated classes. Accuracy is evaluated only on the specified pairs.

Median single-thread scoring CPU time was .784 seconds for a cached
KPCA basis in one batch and .754 seconds for the composed predictor.
Six of ten pairs were faster. Both consume previously encoded images,
excluding feature extraction, training, loading and metric evaluation.
This modest change does not remove the extra training and encoding
cost of the mixed features.

```sh
python -m unittest tests.test_fashion_predict
python -m experiments.images.fashion_predict_study data/fashion -o rerun_predict.csv
```
