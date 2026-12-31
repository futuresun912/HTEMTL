# Faster transfer within the initial task span

A [scaled orthonormal frame](../experiments/synthetic/isometric.py) removes the iterative map
solve from the [two-sided transfer](BILATERAL.md). A separate warm start
shortens the Gaussian proposal. Across [36 new paired problems](../results/isometric.csv)
the combined procedure takes 42.12 ms per fit at the median, down from
61.03 ms. The difference in predictive accuracy is small and uncertain.
The earlier [polar solver](POLAR.md) attains a lower mean training
objective and remains available for users who want to keep the original
base weights fixed during transfer.

## Use

```python
from experiments.synthetic.isometric import prepare, fit, frame

# Optional Gaussian proposal. X has shape (tasks, samples, features).
# Y contains signed binary labels and has shape (tasks, samples).
task, base, target = prepare((X, Y))
model, trace, proposal, fraction = fit(task, base, target)
control = fit(task, base, target, hidden=False)[0]
scores = [x @ w for x, w in zip(test_tasks, model.W.T)]

# Inspect the proposed base and maps before the line searches.
p, maps = frame(base, target)
```

Use `fit` with any `PreparedTasks` problem and compatible training-derived
predictors for other designs. The initial predictor must have full column
rank and condition number below 10⁹. The target must be nonzero. The
Gaussian `prepare` assumes balanced isotropic data and does not take
teacher coefficients, true task memberships or held-out data. All
changes are optional. The general HTEMTL optimizer is unchanged.

## What the new solver optimizes

Let U be an orthonormal basis of the initial predictor's column space,
Q the proposed output, and T the task count. Hold Q fixed and allow a
base P = cR where c > 0, RᵀR = I and R has the same span as U. At this
step in Eq. (12) the first-layer maps must satisfy PZ + LP = Q. The
nuclear norm inequality

```math
\|Q\|_* \le c(\|Z\|_* + \|L\|_*)
```

is tight at Z = 0 and L = QRᵀ/c. The code stores L as two thin factors.
Only the distance from P to Q depends on R after this substitution.
The orthogonal Procrustes solution uses R = UAVᵀ for a thin SVD
UᵀQ = AΣVᵀ. A rank-deficient projection can give multiple solutions.
Removing constants, the scalar problem is

```math
\min_{c>0} \frac{(\lambda+\beta)T}{2}c^2
-\lambda \|U^\top Q\|_* c + \gamma\|Q\|_*/c .
```

The derivative is strictly increasing and crosses zero once. Eight
scalar Newton steps solve for the positive root. Tests check its
stationarity, the span, an independent conditional map solver and the
reconstructed objective. The analytical certificate covers the map
proposal with this calibrated P and fixed Q. The frame restriction can
raise the objective compared with starting at an unrestricted base.

The matched observed-only control uses the **same calibrated P** and
Z = RᵀQ/c, giving the best Frobenius projection RRᵀQ. Both fits begin at
the identity task map for that P, backtrack toward the proposed maps,
then take one unrestricted base step with the [same line search](../experiments/synthetic/bilateral.py).
The trace starts after choosing P. Every main and matched control run
accepted the full map step. This makes the first Z identically zero for
the frame-based hidden fits. Only the terminal Z is used to evaluate
group recovery. An application requiring a nontrivial first Z should
retain the original transfer.

## Shortening the Gaussian proposal

The previous initializer uses nine independent iterations followed by
twelve coupled iterations starting from zero. Here four independent
iterations supply the weights, residuals and variance for the first
coupled step. The cosine mask, covariance scale 1.6, noise .15 and
transport weight .8 follow the [previous proposal](POLAR.md). The
coupled iteration refreshes its covariance after steps 2 through 11.
For current covariance C and stabilized second moment M, use
1.5 M − .5 C before applying the initial support mask, clipping
eigenvalues and normalizing the diagonal. The eigenvalue floor during
refresh is .01. These are empirical choices for this Gaussian design.

Exploratory validation on seeds 9400–9411 varied the independent count
(4, 6, 9), coupled restart, timing of the first covariance refresh,
eigenvalue floor and shrinkage toward the identity. With four independent
steps fixed, the [validation sweep](../results/isometric_dev.csv) on seeds
9412–9427 compared eight combinations of coupled count, floor and
extrapolation factor. The lowest mean validation ER minus AUC at Q
used 12, .01 and 1.5 (ER .190781, AUC .896551). Confirmation used fresh
draws and left their validation sets unused.

## Paired confirmation

Seeds 9500–9535 of the [Section 6.2 simulation](../experiments/synthetic/synthetic.py) each have
20 tasks with 200 training and 100 test examples per task. All fits use
(λ, γ, β) = (.00005, .0014, .00015), φ = 1 and base or output step .1.
No rank cap is applied. ER pools examples, AUC averages over tasks,
and pair AUC ranks the 190 unordered off-diagonal pairs using the
symmetric absolute terminal Z scores. The teacher is used only to score
pair recovery and the [population metrics](../experiments/synthetic/spectral_study.py).

| Same draws | Test ER | Test AUC | Population ER | Population AUC | Pair AUC | Mean objective |
|---|---:|---:|---:|---:|---:|---:|
| Previous refresh + polar, 12 | .189917 | .896748 | .190233 | .896074 | .955348 | .784108 |
| Frame, previous proposal | .189972 | .896740 | .190229 | .896077 | .954721 | .788356 |
| Frame, warm proposal | .190264 | .896778 | .190122 | .896163 | .952620 | .805956 |
| Same frame and warm proposal, L = 0 | .199653 | .886475 | .200919 | .885772 | .949037 | 1.592795 |
| Original independent base and warm proposal, L = 0 | .205542 | .880676 | .206141 | .880599 | .925465 | 1.263545 |
| Direct restart at warm Q | .190375 | .896784 | .190131 | .896155 | .953407 | .794697 |
| Direct restart at warm Q, L = 0 | .190375 | .896784 | .190131 | .896155 | .953407 | .797912 |
| Shallow HTEMTL at warm Q | .190375 | .896784 | .190131 | .896155 | .953407 | .794872 |
| Warm Q alone | .190375 | .896800 | .190130 | .896155 | — | — |

The new progressive fit and the shallow comparator clear the respective
[Table 1](https://doi.org/10.3233/FAIA230392) ER / AUC references
.2042 / .8868 and .2076 / .8906. Both use a different initialization
and simulation draws. Q by itself also clears both references.

Relative to the previous solver, the combined changes increase mean
ER by .000347 (95% interval −.000250 to .000958), increase mean AUC by
.000031 (−.000249 to .000253), and reduce mean pair AUC by .002728
(−.006416 to .000327). All three intervals include zero. With the same
frame and the same warm Q, enabling L lowers ER in 34/36 draws by a
mean .009389 [.007403, .011458] and increases AUC in 36/36 draws by
.010303 [.009191, .011449]. The pair AUC difference of .003583
[−.001055, .008353] is inconclusive. [Direct restarts](SPECTRAL_PAIR.md)
with and without L are competitive. The evidence favors a hidden map
when transferring from a restricted initial span under a short update
budget. It does not establish a general benefit from L or extra depth.
Intervals are descriptive percentiles of 20,000 paired resamples of
complete problems using seed 9500, without multiplicity adjustment.

| Median process CPU, ms | Preparation | Fitting | Total | Faster than previous |
|---|---:|---:|---:|---:|
| Previous refresh + polar, 12 | 37.67 | 20.60 | 61.03 | — |
| Frame, previous proposal | 39.82 | 7.96 | 48.12 | 27/36 |
| Frame, warm proposal | 33.77 | 7.67 | 42.12 | 31/36 |

Timing rotates the three complete fits after a discarded warm-up. It
includes preparing the raw training data, fitting and assembling the
model, and excludes generation, controls and scoring. Medians are taken
separately for each column. The fit stage with the original proposal
is 2.59× faster. The combined total is 1.45× faster by the ratio of
medians. Timing depends on the host.

## Reproduction

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_bilateral tests.test_polar tests.test_isometric
python -m experiments.synthetic.isometric_study --develop new_validation.csv
python -m experiments.synthetic.isometric_study -o new_results.csv
python -m experiments.synthetic.isometric_study --summary results/isometric.csv
```
