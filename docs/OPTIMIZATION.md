# Faster binary classification fits

[Solver](../htemtl/model.py) · [Line search](../htemtl/spectral_step.py) ·
[Tests](../tests/test_logistic.py) · [Benchmark](../experiments/benchmarks/logistic.py) ·
[Per-seed measurements](../results/logistic.csv)

For a signed margin $z=-yx^T w$, the logistic loss and its derivative
with respect to $z$ share one exponential. When an array contains at
least 256 double-precision margins and its maximum is at most 700, the
solver computes $u=\exp(z)$ once, sums `log1p(u)` and overwrites the
margin buffer with $u/(1+u)$. The upper bound keeps the exponential
within double precision range. A padding margin of negative infinity
contributes zero to both outputs. For other blocks the solver keeps the
original `logaddexp` and `expit` computations. Candidate scoring during
the spectral line search only needs the loss.

This change affects classification with shared or separate designs.
Labels, normalization per task, optimization criteria and model
parameterization are unchanged. The order of floating-point operations
can affect convergence near a stopping threshold.

## Paired full fits

All layouts have 24 input features. Each seed generates a rank-three
teacher, Gaussian training data, noisy binary labels and 256 fresh
query rows. For each pair the benchmark changes only the logistic
kernel. Both variants retain the [uneven batching](PERFORMANCE.md).
Timings cover preparation, the independent start, the shallow fit and
the compact depth-two pHTEMTL fit with hidden maps. Each stage uses a
15-iteration limit. All final stages reached this limit.

| Layout | Tasks | Rows per task | CPU ms before → after | Paired speedup | Faster seeds |
|---|---:|---:|---:|---:|---:|
| Shared design | 24 | 1,536 | 160.96 → 41.13 | 3.39× | 8/8 |
| Separate designs | 16 | 1,024 | 63.29 → 28.92 | 2.20× | 8/8 |
| Separate, varying sizes | 40 | 128–167 | 42.99 → 31.64 | 1.37× | 8/8 |
| Small control | 8 | 24 | 9.90 → 9.72 | 1.03× | 7/8 |

Each seed from 15000 through 15007 uses one warm-up and five timed
pairs with alternating execution order. The table gives the median of
per-seed median process CPU times and the median of paired ratios.
The small control has only 192 margins and uses the original operations,
so its timing difference illustrates noise. Speedups can vary by machine
and sample count.

Across 180,224 query scores the largest absolute difference was
3.69 × 10⁻¹⁰. No signs changed at threshold zero. The largest objective
difference was 4.62 × 10⁻¹³. These measurements check efficiency and
numerical agreement on synthetic data. They do not measure any gain in
predictive accuracy.

## Reproduce

The second command prints the archived summary. The third runs fresh fits
and requires a new output filename.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest tests.test_logistic
python -m experiments.benchmarks.logistic
python -m experiments.benchmarks.logistic -o repeat_logistic.csv
```
