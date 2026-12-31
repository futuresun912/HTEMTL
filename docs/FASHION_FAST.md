# Faster mixed-gradient features for Fashion-MNIST

[The encoder](../experiments/images/fashion_fast.py) retains the mixed gradient features,
reflection pooling and fixed [training-only selection](FASHION_KERNEL.md).
It uses NumPy and SciPy. No compiler, additional data, class-pair
features or pooled multiclass labels are needed.

## Reuse the predictor

Give each task its own training images and 0/1 or −1/+1 labels.
Use flattened rows with pixel values in [0, 255]. The archived runs
below use 45 tasks, 20 images per task, and 784 pixels per image.
A query matrix has shape (n, 784). The returned score matrix has
shape (n, 45). Scores at or above zero predict the positive class.

```python
from experiments.images.fashion_fast import fit_fast, predict_fast, multiscale_fast

model = fit_fast(train_images, train_labels, depth=2)
scores = predict_fast(model, new_images, batch_size=512)

# For repeated comparisons on the same rows, cache their descriptors once.
descriptors = multiscale_fast(new_images)
same_scores = model.predict_encoded(descriptors, batch_size=512)
```

Set depth=1 for HTEMTL. The fitted object is a standard
[FashionPredictor](../experiments/images/fashion_predict.py). Its original predict method
still works and uses the earlier encoder. To score an existing
mixed-gradient predictor with the new encoder, use predict_fast.
The model contains training-derived descriptor vectors. Use the same
handling precautions as for the training data.

## Computation

The old pipeline standardized the same pixels twice. The fast path
shares that work across both gradient scales and reuses one scratch
array for the two orientation histograms. Blocks of 16 images keep
the vote buffer at 200,704 float32 entries. The former smoothed path
allocated 1,605,632 entries for a 128-image block. This comparison
counts the vote buffer alone. It excludes model training and all
other arrays. The reflection permutation uses two reversed slices.

In Gaussian pooling a distant cell may have a subnormal float32
weight. Operations on these tiny products can be expensive on some
CPUs. The new path multiplies the horizontal and vertical pooling
weights by the exact binary factor 2⁵⁶. If H is the pooled histogram,
the new histogram is 2¹¹² H in real arithmetic. Scaling the additive
stabilizer .03 by 2¹¹² preserves the normalized response. With input
in [0, 255] and a .05 floor for the pixel standard deviation, scaled
pixel magnitudes are at most 20. Each gradient norm is bounded by
20√2 before pooling. The scaled histogram sums remain well below
the float32 limit. No filtering weights are intentionally dropped.
Rounding in the extreme tails can change tiny descriptor coordinates.

We chose the block size and checked the scaling using training images
only. A preliminary diagnostic on the first 1,800 training images
compared block sizes, clipping distant weights and rescaling. The
binary scaling preserves the filter formula without a cutoff and
was fixed before the paired study.

## Matched trials

The [experiment](../experiments/images/fashion_fast_study.py) repeats the [previous protocol](FASHION_KERNEL.md#paired-confirmation)
on ten additional draws, seeds 410–419. Each task uses ten training
images per class and 100 per class for each of validation and test.
All tasks use the same train-only kernel PCA with 176 components,
whitening power .48, temperature 6 and common origin. The previous
and fast encoders have their own held-out caches. Each arm independently
recomputes the projection, STL selection, grouped fits and scores
using the same sample IDs. Images may recur across draws.

| Model | Original ER / AUC | Fast ER / AUC | Changed test decisions |
|---|---|---|---:|
| STL | 0.107789 / 0.959513 | 0.107789 / 0.959513 | 0 |
| HTEMTL | 0.033489 / 0.990069 | 0.033489 / 0.990069 | 0 |
| pHTEMTL | 0.032689 / 0.990624 | 0.032689 / 0.990624 | 0 |
| pHTEMTL-L0 | 0.032700 / 0.990627 | 0.032700 / 0.990627 | 0 |

Across all four models, 45 tasks, 200 evaluation images per task and
ten draws, all 360,000 test scores matched exactly on this machine.
All selected penalties and both validation and test metrics matched
on every pair. The largest absolute descriptor difference was
6.78e-21 on sampled training images and 1.69e-21 on the held-out
file. These measurements do not guarantee bitwise equality for other
arrays, floating-point libraries or backends.

The Table 1 references are .0699 ER / .9865 AUC for HTEMTL and
.0710 / .9905 for pHTEMTL. On these ten draws HTEMTL reaches its
AUC target on 10/10 and pHTEMTL on 7/10. The new progressive
mean is 0.0001238 above the reference before rounding. The same
mean is observed with the reference encoder on exactly these splits.

For context, combining these ten fast runs with the ten earlier
[selected runs](../results/fashion_kernel.csv) on seeds 300–309 gives
0.032900 / 0.990241 for HTEMTL and 0.031994 / 0.990806 for pHTEMTL.
Each draw is counted once. These are repeated draws from the same
image pools and use different features from the paper. The matched
hidden-map control remains close. The study tests runtime and
prediction agreement, with no new evidence of a hidden-map advantage.

## Process CPU time

The two methods alternate execution order. The held-out file is
encoded once in ten blocks of 1,000 after a 128-image warm-up per
arm. The first row is total CPU time for that file. Subsequent rows
are medians over ten paired splits. The pipeline includes training
encoding, projection, STL selection and the three grouped fits. Loading,
splitting, final scoring and numerical checks are excluded. The pipeline
median need not equal the sum of stage medians.

| Stage | Original seconds | Fast seconds | Original / fast |
|---|---:|---:|---:|
| All 10,000 held-out images | 9.694 | 3.043 | 3.19× |
| 900 training images | 0.954 | 0.434 | 2.20× |
| Projection and task preparation | 0.994 | 1.136 | 0.87× |
| Selection and fitting | 0.738 | 0.881 | 0.84× |
| Per split, excluding held-out cache | 2.762 | 2.294 | 1.20× |

Encoding training images was faster on 10/10 draws. The complete
pipeline was faster on 9/10 draws. Counting the held-out
cache once and summing the ten pipeline times gives 47.504
versus 32.283 seconds (1.47×). Host load varied.
Only the encoder changed. Differences in projection and fitting times
measure timing variability. The [80 records](../results/fashion_fast.csv) repeat
one-time costs across rows and one split cost across all four models.
Count each expense once. The size of the gain on other systems depends
on the processor, subnormal arithmetic, and BLAS implementation.

## Reproduce

Use the [Fashion-MNIST IDX files](IMAGES.md#reproduce). The experiment
uses one BLAS thread. The allocator setting shown here limits retained
memory on Linux systems using glibc.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MALLOC_TRIM_THRESHOLD_=131072
python -m unittest -v tests.test_fashion_fast
python -m experiments.images.fashion_fast_study data/fashion -o rerun_fast.csv
```
