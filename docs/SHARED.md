# One design matrix for fully observed tasks

Use [SharedTasks](../htemtl/model.py) when every task observes the same rows in
the same order. For example, the columns of Y may be binary labels for
one set of images. Pass an n × d design and an n × T target matrix.
For missing labels, task-specific designs, or different row counts, use
[PreparedTasks](guide.md#reuse-a-training-fold) with one array per task.
Both solvers assume inputs have already been preprocessed on training rows.
Neither adds an intercept.

```python
from htemtl import SharedTasks

fold = SharedTasks(X_train, Y_train)
start = fold.stl(beta=.01)
shallow = fold.fit(init=start, compact=True)
deep = fold.fit(depth=2, init=shallow, compact=True)
scores = X_test @ deep.W
```

In MATLAB or GNU Octave pass the two dense matrices directly.

```matlab
m = fit_htemtl(X_train, Y_train, struct('depth', 2, 'compact', true));
scores = X_test * m.W;
```

Binary labels use 0/1 or −1/+1 per column. For regression pass
`regression=True` to the constructor or set the equivalent struct field
in the bridge. The logistic loss uses the score matrix XW and a single
matrix product with Xᵀ for all gradients. It stores X and signed labels
once. In regression, if n ≥ d, one Gram and one multi-output right hand
side suffice. If d > n the initial ridge fit uses an n × n dual system
and loss evaluation works on residuals. The original objectives, map
updates, warm starts and stopping rules apply at each depth. For d > n,
[SharedWideTasks](SHARED_WIDE.md) also reduces the grouped fit to
training coordinates. Use `wide=true` in the bridge for this mode.

## Paired checks on real multi-label data

These are additional numerical and CPU checks, outside the paper tables.
Use the [Emotions](https://github.com/futuresun912/MLC_toolbox/blob/7738124a19c1dc82deb751ebbdf3912d6fbccf94/dataset/matfile/emotions.mat)
and [Yeast](https://github.com/futuresun912/MLC_toolbox/blob/7738124a19c1dc82deb751ebbdf3912d6fbccf94/dataset/matfile/yeast.mat)
MAT files. Each split uses a random 80% for fitting (rounded down),
training-only standardization, a constant column and all remaining
examples for scoring. Seeds 3200–3209 alternate execution order.

| Dataset | Per-task CPU | Shared CPU | Ratio | Per-task array bytes | Shared array bytes | Largest score difference |
|---|---:|---:|---:|---:|---:|---:|
| Emotions | .12058 s | .07999 s | 1.51× | 1,660,896 | 299,568 | 4.07e−7 |
| Yeast | .99023 s | .45390 s | 2.18× | 22,515,584 | 1,824,752 | 1.67e−7 |

CPU times are medians of ten single-thread runs after warm-up. Each
includes preparation, a compact shallow fit with its logistic ridge start,
and a progressive fit initialized at that shallow model. Input loading,
standardization and metric evaluation are excluded. The array counts
measure only stored float64 loss data, 8ndT versus 8n(d+T) bytes.
They exclude temporary arrays, indices, optimizer state and returned maps.

All 40 paired evaluations had identical ER and macro AUC. Mean progressive
ER / AUC was .19888 / .84040 for Emotions and .20244 / .68628 for Yeast.
This tests a fixed cap of 40 iterations with default penalties. Most
fits reached the cap. Minor floating-point differences across BLAS
libraries can change the optimizer trajectory. The [measurements](../results/shared.csv)
include convergence flags, scores and objectives. CPU and byte columns
are repeated for both depths, so count them once per split and method.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest tests.test_shared
python -m experiments.benchmarks.shared_study data -o rerun_shared.csv
```
