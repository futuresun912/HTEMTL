# Row-space fitting for a shared wide design

Use [SharedWideTasks](../htemtl/wide.py) when all tasks share the same complete,
dense n × d matrix with n < d. Supply each training row once. Y has shape
n × T. Set regression=True for real targets. Binary labels may be 0/1
or −1/+1. Fit preprocessing on the training set and include a constant
column if needed.

```python
from htemtl.wide import SharedWideTasks

fold = SharedWideTasks(X_train, Y_train, gtol=0)
m = fold.fit(.03, .003, .01, depth=2, max_iter=15)
scores = X_test @ m.W
```

```matlab
options = struct('wide', true, 'gtol', 0, 'depth', 2, 'max_iter', 15, ...
                 'lam', .03, 'gamma', .003, 'beta', .01);
m = fit_htemtl(X_train, Y_train, options);
scores = X_test * m.W;
```

## What changes

The [shared loss](SHARED.md) operates on n coordinates, regardless of
the number of tasks. As in [WideTasks](WIDE.md), write X = R Qᵀ with
orthonormal Q. A well-conditioned XXᵀ permits Cholesky and an implicit
Q. Otherwise use thin QR on Xᵀ, including for repeated rows. Automatic
initialization and every stage run on R. Lift W and both sides of each
feature map with Q. Task maps stay in their original coordinates.
Compact output avoids constructing d × d arrays. Use SharedTasks
for external initializers or when n ≥ d.

The maximum component of the gradient depends on the coordinate
system. With the default L-BFGS stopping threshold of 1e−6, two
equivalent fits can stop at slightly different iterations. For a
closer comparison set gtol=0 on both matrix solvers. The relative
loss tolerance (1e−10) and iteration limit still apply. This option
may increase work. Finite precision and degenerate singular values
can still change the optimization path.

## Matched trials

The benchmark predicts ten one-vs-rest tasks from normalized pixels
on Fashion-MNIST and CIFAR-10. Each seed (8700–8709) takes 15 training
and 100 held-out images per class from separate files. Each image is
mean-subtracted, divided by its norm with a floor of 1 and given a
constant column. This gives 150 rows and 785 or 3,073 columns. These
tasks test the solver outside the paper's one-vs-one protocol.

Times are median single-thread process CPU milliseconds, excluding
image loading, normalization and scoring. They include fold preparation,
automatic independent and shallow starts, progressive fitting and
returning the model in the original coordinates. Both fits use compact
output and the settings in the example. Execution order alternates after
one warm-up. Compare within each pair, as host load varied between runs.

| Data | gtol | SharedTasks | SharedWideTasks | Ratio | Largest score gap |
|---|---:|---:|---:|---:|---:|
| Fashion-MNIST | 1e−6 | 97.27 | 31.01 | 3.14× | 9.89e−5 or less |
| CIFAR-10 | 1e−6 | 470.01 | 43.91 | 10.70× | 2.02e−4 or less |
| Fashion-MNIST | 0 | 180.17 | 47.82 | 3.77× | 2.99e−11 or less |
| CIFAR-10 | 0 | 1,214.88 | 115.21 | 10.55× | 2.97e−10 or less |

In the [default runs](../results/shared_wide.csv) ER and top-1 accuracy agree
on every pair. Macro AUC differs in two CIFAR-10 pairs by at most
4.45e−6. With the [relative loss setting](../results/shared_wide_relative.csv)
all three metrics agree in every pair. The iteration cap is deliberately
short. See the last-stage convergence flags in the CSVs.

## Reproduce

Place the [image files](IMAGES.md#reproduce) together in one folder
with the four Fashion-MNIST IDX gzip files and CIFAR-10 Python batches
data_batch_1 and test_batch.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest tests.test_shared_wide
python -m experiments.images.shared_wide_study ../real -o rerun.csv
python -m experiments.images.shared_wide_study ../real --gtol 0 -o rerun_relative.csv
```
