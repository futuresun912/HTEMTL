# Orthogonal reduction for wide feature matrices

Use [WideTasks](../htemtl/wide.py) when the number of features d is much larger
than the total number of training observations n across all tasks.
It accepts the same raw training arrays as PreparedTasks, supports both
classification and regression, and returns the compact model format.
Construct one instance per training fold. Reuse it across candidate fits.

```python
import numpy as np
from htemtl.wide import WideTasks

rng = np.random.default_rng(3000)
x = rng.normal(size=(8, 20, 2048))
y = np.sign(x[:, :, 0] + x[:, :, 1])
problem = WideTasks(x, y)
shallow = problem.fit(.3, .005, .1, depth=1, max_iter=20)
deep = problem.fit(.3, .005, .1, depth=2, max_iter=20)
assert np.allclose(deep.W, deep.reconstruct())
```

## Coordinates and limitations

Stack the task matrices as X = R Qᵀ where Q has n orthonormal columns.
Use R to train the original objectives. Map every fitted weight matrix
U back as QU. The task maps Z stay in task coordinates. A feature map
ABᵀ becomes (QA)(QB)ᵀ. This preserves scores, all layer products,
Frobenius norms and nuclear norms for parameters in the retained space.
Ordinary independent initialization and the data gradients lie in the
training span. No principal components are truncated. Arbitrary custom
starts can contain other directions, so the wide interface uses
automatic pretraining only.

For well-conditioned row Grams, R is the lower Cholesky factor of XXᵀ.
A triangular solve applies Q = XᵀR⁻ᵀ only to thin matrices when returning
a model. If factorization fails or the estimated reciprocal condition
number is below 1e−5, an economic QR of Xᵀ supplies Q directly.
This fallback covers duplicate observations. Regression evaluates raw
residuals and solves each independent ridge fit in sample coordinates.
The preparation uses O(nd + n²) storage and O(dn²) work. When n is large,
the standard approach can cost less. Conditioning, nonconvexity,
finite precision and the coordinate-dependent gradient stopping test
can change both the stopping iteration and predictions. Identical
optimizer trajectories are not guaranteed.

## Paired comparison against compact fitting

[28 measurements](../results/wide_benchmark.csv) cover seven newly generated
problems per size, each with 8 tasks and 20 examples per task. The
baseline is PreparedTasks with compact=True. Both paths include fold
preparation and the returned maps. CPU times exclude generating data
and checking predictions. After one warm-up, each problem uses both
methods in alternating order with identical caps of 20 iterations
per stage. Values below are median milliseconds on a shared CPU.

| Features | Depth | Compact | Wide | Speedup | Max absolute score gap |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 1 | 37.40 | 16.73 | 2.24× | 4.11e−5 |
| 2,048 | 2 | 140.29 | 33.89 | 4.14× | 8.76e−5 |
| 8,192 | 1 | 124.81 | 23.42 | 5.33× | 1.84e−7 |
| 8,192 | 2 | 541.21 | 40.46 | 13.38× | 3.41e−8 |

The largest absolute objective gap was below 4.52e−10. Score gaps use
80 independent query rows per task. These are speed and numerical
checks on synthetic problems. No improvement in accuracy is inferred.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_wide
python -m experiments.benchmarks.wide_benchmark -o rerun_wide.csv
```

## MATLAB and Octave

```matlab
X = {randn(12, 512), randn(18, 512)};
y = cellfun(@(a) sign(a(:,1)), X, 'UniformOutput', false);
m = fit_htemtl(X, y, struct('wide', true, 'depth', 2));
W = (m.W1 * m.Z_left{1}) * m.Z_right{1}' + ...
    m.L_left{1} * (m.L_right{1}' * m.W1);
assert(norm(W - m.W, 'fro') < 1e-8);
```

With compact=true alone, the original solver returns these same factor
fields. With wide=true, compact output is required and enabled implicitly.
Both modes avoid writing dense feature maps to the temporary MAT file.
The default interface still exposes Z and L. Run test_bridge in Octave
to check dense, compact and wide transfers.
