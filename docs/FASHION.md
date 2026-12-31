# Fashion-MNIST with signed gradients and kernel PCA

This optional feature extension keeps all 45 binary tasks, training draws,
evaluation IDs, model objectives, solver budgets and hyperparameter grids
from the [image experiment](IMAGES.md). Table 1 used pixel PCA. Keep the
[pixel results](../results/fashion.csv) alongside this comparison.

## Held-out results

Means and sample standard deviations cover the ten draws in
[fashion_features.csv](../results/fashion_features.csv). ER is the pooled error rate.
AUC averages the per-task ROC areas.

| Model | ER ↓ | AUC ↑ | Table 1 ER / AUC |
|---|---:|---:|---:|
| STL | .06124 ± .00344 | .98194 ± .00262 | .1097 / .9812 |
| HTEMTL | .04706 ± .00309 | .98556 ± .00203 | .0699 / .9865 |
| pHTEMTL | .04533 ± .00294 | .98564 ± .00161 | .0710 / .9905 |
| pHTEMTL with L = 0 | .04522 ± .00306 | .98561 ± .00171 | — |

Both grouped methods improve on same-feature STL in both metrics on every
draw. Both beat their published ER targets. HTEMTL misses its published AUC
by .00094 and pHTEMTL by .00486. Relative to the [earlier descriptor
experiment](../results/fashion_descriptors.csv), AUC rises by .00519 and .00644.
HTEMTL error increases by .00017 and pHTEMTL error drops by .00183.
The full progressive model and its independently tuned L = 0 control have
nearly equal means. These data give little evidence of a separate gain
from the hidden term. Repeated draws can reuse images, so the comparisons
are descriptive.

## How features were selected

1. During development, use only the official training file. Draw validation
   images from its first 15,000 rows and training images from the remaining
   45,000, using the same per-task counts and seed 2728. Explore orientation,
   smoothing, spatial resolution and kernel transformations on this split.
2. Use 16 signed gradient bins, Gaussian spatial pooling on a 14 × 14
   grid, square-root histograms and horizontal reflection pooling. Keeping
   one symmetric half reduces 3,136 coordinates to 1,568. Normalize each
   image independently to unit norm, leaving constant images at zero.
3. Compare Gaussian kernels exp(−t ‖x − z‖² / 2) for t in {3, 6, 10, 14}.
   The highest development AUC for each grouped model occurs at t = 10,
   β = .01 for λ = γ = .1. HTEMTL reaches .98881 and pHTEMTL reaches
   .98864 on that one development split. Smaller t values gave lower
   development error. Freeze t = 10 before the ten benchmark draws.
4. For each seed 0–9, fit the centered 128-dimensional kernel PCA on the
   900 distinct training images only. Use 10 examples per class per task
   for fitting and 100 each for validation and testing. Each held-out
   descriptor depends only on its own image and the training projection.
   As in [image_experiment.py](../experiments/images/image_experiment.py), select each model's
   parameters separately by minimizing validation ER minus validation
   AUC, then score the selected model once on the test partition.

## Reproduce

Use the four Fashion-MNIST gzip files listed in [IMAGES.md](IMAGES.md).
The development command replays the final kernel comparison. The benchmark
uses a separate output file so the committed measurements remain intact.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_fashion_features
python -m experiments.images.fashion_features data/fashion --development
python -m experiments.images.fashion_features data/fashion --out rerun.csv
```

## Supervised transfer using class identities

[fashion_transfer.py](../experiments/images/fashion_transfer.py) explores a different input to
the same grouped methods. The 45 pairs identify which two classes each
binary task compares. Combining the pair identity and the sign of each
training label recovers the original ten-class identity. This experiment
uses those identities to share supervision across tasks **before** fitting
the grouped model. It requires known correspondences between classes and
does not apply directly to arbitrary binary tasks.

Each trial fits a pooled kernel ridge regression (KRR) model on exactly
the same 900 training images, 90 per class. The transform uses the signed
gradient descriptors above. Its ten scores replace the 128 kernel PCA
coordinates. No extra images enter the fitted model. The following
development procedure uses a separate draw from the official training
file to fix KRR hyperparameters.

- Seed 142906 draws fitting images from the first 45,000 rows and
  validation images from the last 15,000. The temperature grid is
  {1, 3, 6, 10, 15} and the ridge grid is {.01, .1, .5, 2}.
- The direct KRR classifier and both grouped models have their highest
  development AUC at t = 6 and ridge = .5. The grouped fits in this
  comparison have λ = γ = .1 and β = .01. The ten benchmark runs use
  the frozen KRR settings and the same validation-based downstream
  selection as the unsupervised feature experiment.

For one-hot training targets Y, write A = K + .5 I and B = A⁻¹Y. A
training image i receives the leave-one-out score vector Yᵢ − Bᵢ/(A⁻¹)ᵢᵢ.
This excludes its own label from its input. One Cholesky factorization
serves all ten targets and all 900 leave-one-out predictions. Validation
and test images receive ordinary scores K(new, train) B. The tests
compare these training features against explicit leave-one-out refits.
For a pair (i, j), the direct pooled baseline predicts with score i
minus score j. This baseline requires no second training stage. Its
three downstream hyperparameter columns in the CSV are set to zero.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_fashion_transfer
python -m experiments.images.fashion_transfer data/fashion --development
python -m experiments.images.fashion_transfer data/fashion --out transfer_rerun.csv
```

### Supervised transfer results

All means and sample deviations come from the [ten repeated
draws](../results/fashion_transfer.csv). Accuracy equals one minus ER.

| Model on shared supervised features | ER ↓ | Accuracy ↑ | AUC ↑ |
|---|---:|---:|---:|
| Pooled KRR, direct | .02453 ± .00273 | .97547 | .99343 ± .00082 |
| STL | .02886 ± .00214 | .97114 | .99255 ± .00110 |
| HTEMTL | .02884 ± .00185 | .97116 | .99253 ± .00114 |
| pHTEMTL | .02931 ± .00187 | .97069 | .99194 ± .00123 |
| pHTEMTL with L = 0 | .02930 ± .00187 | .97070 | .99194 ± .00123 |

The two grouped models exceed all four Table 1 means under this extended
protocol. Direct KRR gives the best mean error and AUC. STL with the same
supervised features nearly ties HTEMTL and beats pHTEMTL on average.
The gain can therefore be explained by the shared class information and
the feature transform. The results do not establish a separate benefit
from grouping or hidden tasks in this setting.

## Partial whitening without pooled labels

This additional experiment uses the same fixed gradient histograms and
900 disjoint training examples per draw. The representation only sees
image pixels. No pair identities, binary labels, shared class labels,
validation rows or test rows enter its fit. Supervised learning starts
after projection. This changes the paper's pixel representation and
remains separate from the higher-scoring supervised transfer experiment.

### Protocol

Build a Gaussian kernel with exponent −7 times half the squared distance
between unit descriptors. Center on training rows and retain the largest
128 eigenvalues. For each eigenvalue s, divide the corresponding KPCA
coordinate by s^0.48. Ordinary KPCA uses power zero. A power of .5
would whiten fully. For each binary task center at its training mean,
divide by its training RMS and add the usual intercept.

Preliminary training-pool pilots explored bandwidth, whitening and
row normalization. [The final training-only comparison](../results/fashion_whiten_dev.csv)
used seeds 2394–2396 with 44,000 potential training images and a
separate 16,000-image validation pool, all from the official training
file. We fixed the highest mean validation AUC configuration separately
for each method. Both selected the same representation. For HTEMTL the
penalties (λ, γ, β) are (.3, .3, .01), for pHTEMTL (.1, .1, .1).
Each stage has a 50-iteration cap. The L = 0 control matches the full
progressive model's penalties and initial predictor. The extra pretrain
row is the actual shallow start of the progressive fit, which uses
different penalties than the standalone shallow model. STL chooses
β from {.01, .1, 1, 10} by validation ER minus AUC. The common starting
weights of the grouped models use β = .1.

### Results

Mean held-out ER / macro AUC from [all 100 measurements](../results/fashion_whiten.csv).
The two ten-draw panels can reuse images. The first shares the earlier
sampling IDs. The second is an additional split check.

| Model | Seeds 0–9 | Seeds 60–69 |
|---|---|---|
| STL | .11368 / .96539 | .11023 / .96679 |
| HTEMTL | .03590 / .98890 | .03598 / .98920 |
| Shallow pretraining for pHTEMTL | .05780 / .98365 | .05428 / .98469 |
| pHTEMTL | .03514 / .98943 | .03479 / .99022 |
| pHTEMTL, L = 0 | .03513 / .98943 | .03478 / .99022 |

Compared with the earlier unsupervised gradient pipeline on seeds 0–9,
each grouped model improves both metrics in all ten pairs. This change
covers both scaling and hyperparameters. STL gets worse, so comparing
against the earlier, stronger STL (.06124 / .98194) is also important.
HTEMTL now exceeds the .9865 paper AUC. pHTEMTL is still short of
.9905 by .00107 on the paired draws and .00028 on the additional draws.
The tiny difference between the two progressive arms gives no stable
evidence for a hidden-map advantage on these features.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.images.fashion_whiten data/fashion --development -o rerun_grid.csv
python -m experiments.images.fashion_whiten data/fashion -o rerun_whiten.csv
```

The two CPU columns repeat the shared cost per seed. Feature time
excludes the fixed, once-only encoding of the official test images.
Fitting time includes all five arms and STL selection, excluding test
scoring. The two experiments do not use the official test file for
training or preprocessing statistics.
