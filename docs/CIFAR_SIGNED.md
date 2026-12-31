# Signed gradients on CIFAR-10

On ten paired splits, signed orientations and partial whitening reduce
progressive ER from .14203 to .11848 and raise AUC from .92347 to
.94185. Both metrics improve on every split. A refit with hidden maps
disabled is slightly better on average. This experiment supports the
representation and the second fitting stage, with little evidence for
a predictive gain specific to the hidden map.

## Use a fitted model on new images

```python
from experiments.images.cifar_predict import fit_cifar

# images is (N, 3072) with flattened red, green and blue planes at 0–255.
# ids and labels are T by n. Each task indexes n training rows of images.
model = fit_cifar(images, ids, labels, depth=2)
scores = model.predict(query_images, batch_size=512)
positive = scores >= 0
```

Binary labels can be 0/1 or −1/+1. Use depth=1 for the shallow model.
Only the distinct training IDs contribute to PCA. Each binary task uses
its own training rows for centering, RMS scaling and loss. Choose a
smaller PCA rank than the number of distinct rows for a small example.
The default is 210. Each query yields T decision scores. Predicting
a single ten-class label would require an extra decision rule.

The [inference code](../experiments/images/cifar_predict.py) folds the PCA projection and
affine transforms into a single matrix and bias. It stores no images
or per-image descriptors. With 45 tasks there are 60,525 coefficients
and intercepts. In the [scoring check](../results/cifar_scores.csv) on seed 430
we scored all 10,000 test-file images with each of three batch sizes
(128, 512 and 2,048). At each size, all 450,000 binary decisions matched
the separate PCA and task steps. The largest absolute score discrepancy
was below 6.01e−6. ER and AUC are calculated only on the relevant test
pairs, excluding the validation rows.

## Representation and selection

The [earlier descriptor](../experiments/images/descriptors.py) uses nine unsigned orientations
of smoothed intensities in disjoint cells. In [this implementation](../experiments/images/cifar_signed.py),
divide the grayscale image by its standard deviation floored at .05,
differentiate without smoothing and linearly interpolate the gradient
magnitude between two adjacent signed orientation bins. Pool votes into
8 × 8 cells with separable Gaussian weights (standard deviation 1.6
pixels). Discard weights below 1e−18 before normalization. Divide each
histogram by its total plus .03, then take the square root.

Mix each histogram with its horizontal reflection at weight .65.
Reflection changes the orientation from θ to π−θ. Also mix the pooled
RGB and hue features with their spatial reflections, preserving colors.
Unit-normalize the three blocks separately, then concatenate with weights
1, .22 and .45. The result has 1,344 entries for 16 bins. Fit centered
PCA on training descriptors and divide principal scores by the
corresponding eigenvalues relative to their mean, raised to power p.

An exploratory run on training batch 1 at seed 7150 examined image
smoothing, cell width, bin count, whitening and task centering.
The [final screen](../results/cifar_signed_dev.csv) uses three other draws
(7151–7153) from this file only. Each draw uses 675 training images
per class, allocating 75 to each opponent. Use 120 held-out
validation images per class and pair from the remaining pool.
Minimize mean progressive validation ER minus AUC over 12 settings.
The candidates use 12 or 16 bins, p in {.15, .25, .35} and either
a common origin or full training-task centering. The selected setting
uses 16 bins, p = .15 and full centering. Mean validation ER / AUC
is .119414 / .940310. Development and final fitting may share training
images. No test-file rows enter development.

## Matched results

Use the [earlier CIFAR-10 sampling procedure](IMAGES.md) with 900
training images per class (seed 17) from data_batch_1. Each new seed
430–439 allocates 100 per class per pair, with disjoint training sets
across 45 tasks. Each task has 400 test images per class from test_batch.
The reserved validation portion of that file is unused. Draws can share
images. The [80 records](../results/cifar_signed.csv) below summarize these paired
resamplings, with no pooling of training class labels across classifiers.

| Model | Table 1 ER / AUC | Unsigned ER / AUC | Signed ER / AUC | Wins ER / AUC |
|---|---|---|---|---|
| Independent | — | .160897 / .906878 | .140086 / .924943 | 10 / 10 |
| HTEMTL | .2284 / .8878 | .144897 / .921473 | .122969 / .938797 | 10 / 10 |
| pHTEMTL | .2234 / .8880 | .142028 / .923473 | .118475 / .941847 | 10 / 10 |
| pHTEMTL, L = 0 | — | .141961 / .923547 | .118414 / .941902 | 10 / 10 |

The two grouped models and both feature sets clear both paper means.
This is an extension of the pixel-based protocol. In the signed arm,
the progressive model beats the shallow model on both metrics on all
ten draws. Against L = 0 it wins ER on three draws and AUC on one.

Both arms keep (λ, γ, β) = (.3, .2, .1), φ = 1 and use compact maps.
The independent start uses β = 1, and the separately reported
independent control uses .1, each capped at 30 steps. The shallow
and progressive stages have 25-step limits. The L = 0 refit starts
from the same shallow solution with its spectral mass transferred
to Z. These are fixed-budget comparisons. The earlier benchmark's
search and iteration counts differ.

Median process CPU time to prepare and fit all four models was
1.285 seconds with unsigned and 1.439 seconds with signed descriptors.
One-time encoding and PCA for the entire study took 8.63 and 17.91
seconds, respectively, measured once in that order. These costs
exclude loading, splitting and scoring. Count the one-time value
only once per pipeline and the fit time once per seed and pipeline.
Increased accuracy came with additional preprocessing cost.

## Reproduce

Use the two [official files](IMAGES.md#reproduce) in the same folder.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest tests.test_cifar_signed
python -m experiments.images.cifar_signed data/cifar-10-batches-py --development -o rerun_dev.csv
python -m experiments.images.cifar_signed data/cifar-10-batches-py -o rerun_signed.csv
python -m experiments.images.cifar_score_study data/cifar-10-batches-py -o rerun_scores.csv
```
