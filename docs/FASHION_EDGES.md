# Gradients from original Fashion-MNIST pixels

[This experiment](../experiments/images/fashion_edges.py) compares the previous
[centered descriptor](FASHION_NORMALIZE.md) to the same pipeline with
one change to its features. Take signed gradients directly on the
contrast-normalized image, skipping the initial Gaussian blur with
standard deviation .55 pixels. Both retain soft voting into 16 signed
orientation bins, Gaussian spatial pooling, square-root normalization
and horizontal reflection pooling. The new implementation uses
single-precision interpolation and writes batches directly to a
preallocated output array.

The [binary tasks and sampling](IMAGES.md) remain unchanged. Each of 45
tasks has 10 training, 100 validation and 100 test examples per class.
The 900 distinct training images determine the descriptor center, radial
scale and kernel PCA basis. No class labels enter these transformations.
This uses a changed representation and 176 components, versus 128 in
the paper. All models use the [same solver settings](FASHION_RANK.md)
as the centered study. Only STL chooses a penalty on validation rows.
The grouped models always start from STL with β = .1. The progressive fit
and its L = 0 control reuse one shallow fit per variant and draw.

## Development

Exploratory pilots on training-file splits 6201–6203 varied smoothing,
gradient magnitude weighting, histogram normalization, spatial scale
and angular resolution. Reducing the preliminary blur to .25 pixels
raised mean pHTEMTL validation AUC by .00062. This motivated removing
the filter entirely. [Four more draws](../results/fashion_edges_dev.csv) evaluate
the unfiltered implementation on seeds 6300–6303. All development splits
draw training rows from the first 44,000 official training images and
validation rows from the remaining 16,000. The development command opens
only the two training files.

On these four additional draws, HTEMTL validation ER / AUC changed
from .033889 / .990601 to .033556 / .990694. For pHTEMTL the corresponding
means were .032000 / .991231 and .032000 / .991228. The larger exploratory
AUC gain therefore did not carry over to these draws.

## Matched confirmation

[All 80 held-out records](../results/fashion_edges.csv) use the same ten new draws
200–209 for the two fixed variants. No seed or model is selected by test
score. Repeated draws can share images. Entries give mean error rate
and macro AUC. Wins count strict improvements on corresponding draws.

| Model | Centered ER / AUC | Raw edges ER / AUC | ER / AUC wins |
|---|---|---|---|
| STL | .147867 / .960097 | .144600 / .962789 | 7 / 10 |
| HTEMTL | .035411 / .989928 | .035711 / .989530 | 4 / 2 |
| pHTEMTL | .033244 / .990462 | .034311 / .989937 | 1 / 2 |
| pHTEMTL, L = 0 | .033222 / .990474 | .034322 / .989942 | 1 / 2 |

The unfiltered features improve STL but worsen both grouped means.
Keep the centered descriptor for grouped prediction. Both pipelines
clear the paper's HTEMTL ER and AUC references (.0699 and .9865) and
pHTEMTL ER reference (.0710). The pHTEMTL mean AUC falls short of
.9905 by .0000384 with centering and .0005633 with raw edges. Across
draws, its sample standard deviation is .001868 and .002198 respectively.

With centering, pHTEMTL improves both metrics over HTEMTL on all ten
draws. With raw edges it improves ER on ten and AUC on nine. The deeper
model also has an extra optimization stage. Its L = 0 control gives
almost identical means in both variants. The experiment supports a
benefit for the progressive pipeline on these draws but provides little
evidence of a separate contribution from the hidden map.

## Cost

Each variant encodes the 10,000 held-out rows once. The new path projects
only the sorted union of the required validation and test IDs on each
draw. It restores every repeated task occurrence after projection.
Projection estimates its statistics solely from training rows.

The CSV repeats the one-time CPU cost on each row and per-draw costs on
all four model rows. Count each once. Pipeline times include training
image encoding, projection, task construction, validation-based STL
selection and all model fits. They exclude one-time encoding, loading,
split generation and final scoring. Execution order alternates by seed.

Median process CPU time on the shared host fell from 1.987 to 1.725 s
per draw (13.2% lower, ten strict wins). Training image encoding fell
from .298 to .244 s (nine wins). These are joint changes to the encoder
and projection workload. The `selected_tasks` helper can also project
the original centered descriptors without changing their definition.
The unit tests check task order and numerical agreement with projecting
all held-out rows. Timing for that combination is unmeasured.

The first process stopped after seed 206. A second process completed
only seeds 207–209, retaining all earlier results. One-time held-out
encoding costs were 5.141 and 4.099 s for the prior encoder, 3.558
and 3.441 s for raw edges, in the two respective processes.

## Reduce projection work with the original centered features

Use the existing smoothed `encode` for both sets of pixels and pass
its outputs to `selected_tasks`. This skips unused evaluation rows
without changing the descriptor, kernel, training set or task labels.
As with other floating-point matrix operations, small rounding
differences are possible when the matrix shape changes.

```python
import numpy as np
from experiments.images.fashion_edges import selected_tasks
from experiments.images.fashion_features import encode
from experiments.images.fashion_rank import fit_all
from experiments.images.image_experiment import load_images, pairs

(x, y), (z, w) = load_images("data/fashion", "fashion")
held = encode(z)  # Reuse for every seed.
tr, va, te = pairs(y, w, 10, 100, np.random.default_rng(200))
train, valid, test = selected_tasks(encode(x[tr.ravel()]), held, tr.shape, va, te)
models = list(fit_all(train, valid))
```

## Reproduce

Use the [standard data folder](IMAGES.md#reproduce) and run from the
repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_fashion_edges
python -m experiments.images.fashion_edges data/fashion --development -o dev.csv
python -m experiments.images.fashion_edges data/fashion -o confirm.csv
```
