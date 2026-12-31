# A one-direction solver for School and a hidden-map control

This optional depth-two solver fits a common slope direction with a
separate loading for each school. It retains the two nuclear-norm map
penalties and profiles the first and terminal layers. It imposes
rank(W₂) ≤ 1, which the paper does not require. Use the ordinary
solver for general tasks. We compare with independent, unrestricted
refits to assess how much this restriction matters on School.

## Reuse on an aligned collection of schools

For the weighted fit, start with one design and one response vector
per school. Rows and sample counts may differ across schools. The first
return value uses the reduced basis. The other two are in raw units.

```python
from experiments.school.school_rank_one import fit_school

model, slopes, intercepts = fit_school(X_train, y_train, power=.5)
pred = [x @ w + c for x, w, c in zip(X_test, slopes.T, intercepts)]
```

The MATLAB equivalent is
`m = fit_htemtl(X, y, struct('power', .5), 'school')`.
Use `m.slopes` and `m.intercepts` with the original feature coordinates.
Use power zero for equal weights. The following lower-level calls expose
each stage separately.

```python
from experiments.school.school_centered import WithinSchool
from experiments.school.school_offsets import offset_adjustment
from experiments.school.school_rank_one import fit_rank_one, weighted_tasks

training = (X_train, y_train)
data = WithinSchool(*training)
start = data.pooled(.001)[:, 0]
fit = fit_rank_one(data.tasks, start)
slopes, intercepts = data.raw_parameters(fit.W)
intercepts += offset_adjustment(training, data)
pred = [x @ w + c for x, w, c in zip(X_test, slopes.T, intercepts)]

# Optional: weight school losses in proportion to sqrt(number of pupils).
weighted = fit_rank_one(weighted_tasks(training, data), start)
```

Training requires a nonzero common starting slope. Both predictors need
training records for each school and expect query designs in the same
school order. As in [the offset study](SCHOOL_OFFSETS.md), the
intercept correction is fitted on training records and is external
to the pHTEMTL objective.

## Derivation

Write Q = W₂ = s uvᵀ with unit u, v and s > 0. Let x = ‖W₁‖_F.
Since Q = W₁Z + LW₁, the triangle and matrix norm inequalities give

```math
\lVert W_1-Q\rVert_F\geq |s-x|,\qquad
\lVert Z\rVert_*+\lVert L\rVert_*\geq s/x .
```

Both bounds are attained by W₁ = x uvᵀ, Z = (1−a)(s/x) vvᵀ and
L = a(s/x) uuᵀ for any a in [0,1]. Thus the hidden and observed-only
first layers have exactly the same minimum cost **conditional on this
rank-one Q**. The first-layer penalty is the minimum of

```math
f(x,s)=\tfrac12\beta x^2+\tfrac12\lambda(x-s)^2+\gamma s/x .
```

The positive minimizer is the unique root of
(λ + β)x − λs − γs/x² = 0 by strict convexity. The envelope derivative
in s is λ(s−x) + γ/x. With φ = 1, add the usual terminal penalty
λ(sr)²/2 + γ(1−r), where r = min(1, γ/(λs²)), and its derivative λsr².
At s = 0 choose all-zero factors. The solver compares the resulting
zero predictor with the L-BFGS solution on Q = abᵀ. It uses a balanced
initialization from a common ridge slope. The zero cusp, other stationary
points and different initialization can affect the result. There is no
global optimality guarantee over Q.

The inner loop avoids matrix decompositions and has only d + T variables
for d reduced features and T schools. Both maps in each layer are
returned as compact factors. `hidden=False` directs all mass to Z at
both layers. It cannot change the profiled optimization at rank one.

### Check in the larger parameter space

For nonzero output, `first_order` evaluates one subgradient norm in
the full W₁, Z, L coordinates after minimizing the terminal penalty.
Write H for the loss gradient in Q plus λr²Q + λ(Q−W₁). The three
blocks are

```math
\begin{aligned}
G_W &= (\beta+\lambda) W_1 - \lambda Q + H Z^\top+L^\top H,\\
G_Z &= W_1^\top H + \gamma vv^\top,\\
G_L &= H W_1^\top + \gamma uu^\top.
\end{aligned}
```

Omit the last block for the observed-only model. The projectors are
valid subgradients of the respective nuclear norms at these maps. A
small residual is a first-order check only. It does not rule out other
solutions, including those of higher rank.

## Protocol

Use [MALSAR School](https://github.com/jiayuzhou/MALSAR/blob/master/data/school.mat)
with the [centered training transform](SCHOOL_CENTERED.md). Within
each of 139 schools, train on floor(0.75 n) shuffled rows. Fix
(λ, γ, β) = (1.5, 2, .05) from the previous experiment. Use the
same shrunk intercept adjustment on every arm. The reference fits
use 18 shallow iterations initialized by ridge at .1. Progressive
budgets are 18 (`standard`) or 120 (`long` and `long-L0`). For
`long-L0`, use the same shallow weights and transfer the hidden
terminal share into Z before refitting without L. The one-direction
arms start from pooled ridge at .001 with an 80-step cap. No
validation or test labels enter initialization or stopping.

The optional `weighted` arm multiplies each school's mean loss by
nᵖ divided by the average of nᵖ across schools. It scales the
centered features and response by the same square root weight.
The penalty is unchanged, but the training objective now differs.
On [ten inner folds](../results/school_rank_dev.csv) of the seed 500 training
partition, powers 0, .5 and 1 gave mean validation RMSE of 10.05003,
10.04720 and 10.04737. We retained .5. Exploratory checks on the
same training folds also considered predicting the intercept correction
from school means. We kept the simpler previous correction in every arm.

## Results on 12 paired permutations

Seeds 510–521 reuse the same pupils across draws. Each split evaluates
3,890 held-out students. Errors are means of per-split pooled errors in
exam points. The paper's pHTEMTL reference means are 10.1769 RMSE and
8.0370 MAE. The split IDs, estimator and search protocol differ.

| Arm | RMSE | MAE | Median fit ms | Median preparation + fit ms |
|---|---:|---:|---:|---:|
| Standard | 9.992847 | 7.913476 | 138.67 | 231.57 |
| Long | 9.993412 | 7.913675 | 753.25 | 842.59 |
| Long, L = 0 | 9.993411 | 7.913677 | 668.26 | 770.39 |
| One direction | 9.993415 | 7.913678 | 25.73 | 119.18 |
| One direction, L = 0 | 9.993415 | 7.913678 | 23.48 | 113.87 |
| Weighted one direction | 9.990159 | 7.910494 | 50.64 | 143.12 |

The weighted model improves RMSE and MAE on 12/12 splits against the
equal-weight one-direction fit and 10/12 for each metric against Standard.
The latter differences average −.00269 and −.00298, small compared with
the between-split variation. Standard's RMSE and MAE sample deviations
are .07529 and .04850. The corresponding weighted deviations are .07616
and .04921. Among schools with at most 50 training pupils, Standard and
Weighted have mean RMSE 10.14688 and 10.14040.

Standard and One direction optimize the same objective with different
parameterizations and optimization budgets. One direction lowers the
training objective on all twelve draws by .00835 on average, while
test RMSE increases by .00057. The median fit speedup relative to
Standard is 5.39×. The weighted model gives a 2.74× fit speedup, including
the extra cost of constructing its weighted loss. Ratios for preparation
plus fitting are 1.94× and 1.62× respectively. The shared preparation
includes centering, dimensionality reduction and intercept adjustment.
Times use single-thread process CPU and exclude loading, splitting,
diagnostics and evaluation. We warmed up on seed 509 and rotated method
order. Timing varied with host load.

**Hidden-map comparison.** Long and Long-L0 both fit without the
rank-one restriction. Across these 24 refits, the Euclidean
norm of all singular values after the first is below 3.82e−9. The
average difference between Long and Long-L0 is only .0000014 RMSE.
Each wins six splits for RMSE and six for MAE. On these data, the
one-direction restriction closely captures the learned solution. Long's
predictions differ from One direction's by at most .00813 exam points.
Their mean training objectives differ by less than 2e−7. The maximum
unrestricted subgradient norm for One direction is below .000103.
The two rank-one fits have identical predictions by construction.
These observations explain the weak effect of the hidden component
on School for these settings. They do not extend to generic multi-rank
problems.

[Per-split results](../results/school_rank_study.csv) also report size bins
defined by training count (≤50, 51–100, >100). Filter on
`group == "all"` for the main table. Count each repeated shared cost
once per split. `tail` is the norm of the singular values after the
first and `max_diff_to_one` is the maximum prediction difference
across all held-out students, repeated across bins. `subgradient`
is evaluated for the rank-one solver only. Training objectives for the weighted
arm are not directly comparable to those of the other arms.

## Reuse regression statistics

`PreparedTasks.reweighted(weights)` creates an independent regression
problem with each task loss multiplied by its positive scalar weight.
Multiply the per-task Gram, feature-response product and response
second moment by the same scalar. This gives the same objective as
rescaling the corresponding feature and response rows by the square
root of the weight. The new problem keeps the penalty scale fixed.
`WithinSchool.reweighted(power)` normalizes the school weights to mean
one. The [high-level predictor](../experiments/school/school_rank_one.py) uses this path.

The original 12-split benchmark above rebuilds weighted rows. In a
[separate comparison](../results/school_reweight.csv) with the same seeds we reused
the centered tasks and the initial slope. Median CPU time for changing
weights fell from 18.566 to 0.258 ms. Including the subsequent rank-one
fit it fell from 35.420 to 14.616 ms. The largest absolute prediction
change was below 9e−9 exam points. These timings exclude common fold
preparation and intercept adjustment. The comparison alternates order
and discards one warm-up. System load varied across studies, so the
speedups should not be multiplied.

## Reproduction

Run from the repository root with the MALSAR data file. No individual
student records are included here. The [solver](../experiments/school/school_rank_one.py)
and [study](../experiments/school/school_rank_study.py) use the existing NumPy and SciPy
dependencies.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest tests.test_school_rank_one
python -m experiments.school.school_rank_study data/school.mat --development -o rerun_rank_dev.csv
python -m experiments.school.school_rank_study data/school.mat -o rerun_rank_study.csv
python -m experiments.school.school_reweight data/school.mat -o rerun_reweight.csv
```
