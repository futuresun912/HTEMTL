# Partial pooling of school slopes

An optional solver for [rank-one progressive regression](SCHOOL_RANK_ONE.md)
separates a numerical improvement from a change to the estimator. With
η = 0 it fits the previous objective by alternating two small quadratic
solves. With η > 0 it additionally shrinks the school slopes toward
their mean. This can help when each school has few observations.

## Prediction

```python
from experiments.school.school_consensus import fit_school_consensus

model, slopes, offsets = fit_school_consensus(X_train, y_train, power=.5, eta=1.)
predictions = [x @ w + c for x, w, c in zip(X_test, slopes.T, offsets)]
```

Supply one training design and response vector per school in consistent
order. Predictions require data from the same schools. Slopes and
offsets are in raw units. The model contains the compact two-layer
maps in standardized, reduced coordinates. For a separate regression
problem already prepared with `PreparedTasks`, use
`fit_consensus(problem, start, eta=0.)` with a nonzero common slope
of length d. This lower-level call only fits the model.

The high-level call retains training-only centering, the square-root
school size weighting, and the [residual correction](SCHOOL_OFFSETS.md).
The correction now reuses the common ridge slope b and the second
moments of the centered data. In standardized coordinates, the common
slope's mean squared residual is
$\overline{y^2}+b^\top(Gb-2c)$, where G and c are the pooled feature
and cross moments. Rescale by the raw score variance and apply the
usual residual degrees of freedom. This avoids a second pass through
pupil records. The correction is external to the training objective.

## Why the solver works

Write the output matrix as $W=u v^\top$, where u has unit norm and
v contains T school loadings. Let $P=I-\mathbf 1\mathbf 1^\top/T$.
Use the [profiled two-layer penalty](SCHOOL_RANK_ONE.md) p on
$s=\lVert W\rVert_F$. The added term is
$\eta\lVert W P\rVert_F^2/2$. It shrinks differences across tasks
without penalizing the average through this term.

For positive s, let x be the optimal first-layer singular value, put
$h=x/s$ and $r=\min(1,\gamma/(\lambda s^2))$. The stationarity
equation for x gives

```math
(\lambda+\beta)h-\lambda=\gamma/(h^2s^2),\qquad
\rho(s)=p'(s)/s=\lambda-2\lambda h+(\lambda+\beta)h^2+\lambda r^2.
```

Here h decreases with s and stays above $\lambda/(\lambda+\beta)$.
The quadratic in h increases on that interval and r is nonincreasing.
Thus ρ is positive and nonincreasing. The function $p(\sqrt{z})$ is
concave in z, so its tangent bounds it from above. At the current
iterate, replace p by $\rho\lVert W\rVert_F^2/2$ plus a constant.

For weighted task moments $G_i$ and $c_i$, let $C=[c_1,\ldots,c_T]$
and $q_i=u^\top G_i u$. A sweep minimizes the bound in each factor.

```math
(\mathrm{diag}(q+\rho)+\eta P)v=C^\top u,\qquad
\left(\sum_i v_i^2G_i+(\rho\|v\|^2+\eta\|Pv\|^2)I\right)a=Cv .
```

The first solve uses a diagonal matrix and a rank-one correction in
linear time once q is available. The second solves a d-by-d positive
definite system. Set $u=a/\|a\|$ and multiply v by $\|a\|$ to preserve
the fitted matrix. Each exact sweep decreases or preserves the objective.
The solver checks for increases beyond rounding, caps the iteration
count at 80 and compares against the all-zero solution. This argument
gives no guarantee of a global optimum. At rank one the allocation
between hidden and observed maps still has identical minimum cost,
so these experiments cannot establish a benefit from hidden maps.

## Experiment

Use [MALSAR School](https://github.com/jiayuzhou/MALSAR/blob/master/data/school.mat)
with 139 schools. Each split trains on the first floor(0.75 n)
shuffled rows within each school. Hold all previous solver settings
fixed, including (λ, γ, β) = (1.5, 2, .05), a .001 pooled ridge start,
and school loss weights proportional to the square root of the training
count. On [ten training folds of seed 600](../results/school_consensus_dev.csv)
the lowest mean validation RMSE among nine η values was 10.09363
at η = 1, compared with 10.12069 at zero. We fixed this choice
before scoring permutations 610–629. The same students recur across
permutations. See the additional nested check below.

The table reports means of the per-split pooled errors for 3,890 test
students per split. Times are medians of single-thread process CPU
milliseconds. Total includes preparation, solving and conversion to
corrected raw parameters. It excludes loading, splitting, development
and evaluation. Each method prepares its own data. Order rotates after
a discarded warm-up on seed 609.

| Fit | RMSE | MAE | Solver ms | Total ms |
|---|---:|---:|---:|---:|
| Paper pHTEMTL, Table 1 | 10.1769 | 8.0370 | — | — |
| Previous weighted rank-one | 10.034046 | 7.947480 | 13.886 | 48.765 |
| Alternating, η = 0 | 10.034046 | 7.947480 | 1.938 | 30.119 |
| Alternating, η = 1 | 10.011725 | 7.926181 | 2.460 | 27.966 |

For η = 0 the maximum absolute change in held-out predictions from the
previous implementation was .000226 exam points. Median solver time
fell by a factor of 7.16 and total time by 1.62. For η = 1 these
factors were 5.64 and 1.74. Total time was lower on 19 of 20 draws
for η = 1. Differences between the two alternating total times may
reflect variation in preparation cost on a shared CPU.

At η = 1, overall RMSE improved on 19 splits and MAE on 18. The
average gains were .02232 and .02130 points. Within the 37 smallest
schools (≤50 training pupils), RMSE moved from 10.18954 to 10.11330.
For schools with 51–100 pupils it moved from 9.81941 to 9.81628 and
for larger schools from 10.13934 to 10.11614. The mean Frobenius norm
of W P fell from 1.746 to .837. School-level differences remain.
Both estimators use a rank restriction, weighting and intercept
adjustment that differ from the paper's protocol. The split IDs also
differ. These are descriptive comparisons.

[Paired results](../results/school_consensus.csv) have one row per split, method
and size group. Filter to `group=all` for the main table and count
each timing once. Objective values across different η settings include
different penalties. No pupil records are published.

## Nested selection

As a follow-up check, repeat the tenfold selection inside **each**
training split for 610–629. Recompute all moments in each fold and
reuse only within that fold. The nine candidates remain fixed. Select
the minimum mean validation RMSE, then refit on the full training
partition. The [nested results](../results/school_consensus_nested.csv) include
all nine mean validation errors per split. The selector chose η = .5
nine times and η = 1 eleven times. Mean test RMSE was 10.01250 and
MAE was 7.92752. Against the previous weighted fit the corresponding
win counts were 19/20 and 18/20. These are the same twenty test sets
as above. Median CPU time including selection rose to .749 seconds
per split. The fixed-setting speedups exclude this search.

```python
from experiments.school.school_consensus_study import select_eta
from experiments.school.school_consensus import fit_school_consensus

# Use shuffled training rows within each school and at least 10 per task.
eta, validation_rmse = select_eta((X_train, y_train))
model, slopes, offsets = fit_school_consensus(X_train, y_train, eta=eta)
```

## Reproduction

Run the [study](../experiments/school/school_consensus_study.py) from the repository root.
The MAT file used here has SHA-256
`57fb3238fdd03a9aa17276e2ce18d9bbb5d128c3261e794fe6233b58b6909068`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_school_consensus
python -m experiments.school.school_consensus_study data/school.mat --development -o rerun_consensus_dev.csv
python -m experiments.school.school_consensus_study data/school.mat -o rerun_consensus.csv
python -m experiments.school.school_consensus_study data/school.mat --nested -o rerun_consensus_nested.csv
```
