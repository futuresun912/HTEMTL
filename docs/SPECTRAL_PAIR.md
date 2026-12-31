# When can a hidden map help at depth two?

For a fixed predictor, a hidden map can reduce the rank of the base
weights and the cost of representing those weights. The [new solver](../htemtl/spectral_pair.py)
constructs this reduction directly. A predictive benefit appears in
a separate experiment that limits the base rank. Without that added
constraint, the refitted model with all L maps disabled makes essentially
the same predictions.

## Main experiment without a rank limit

The [40 paired runs](../results/spectral_synthetic.csv) use fresh seeds 810–849 of
the [Section 6.2 generator](../experiments/synthetic/synthetic.py). Per task we use 200 training
and 100 test examples. The additional 100 validation examples per task
are unused in these runs. Each test ER is pooled over examples and AUC
is averaged over tasks. Pair AUC measures ranking the 190 unordered
off-diagonal task pairs by the symmetrized absolute entries of the actual
task map Z, with co-membership in the planted group as the target.
Neither planted labels nor teacher parameters enter training or selection.

| Method | Test ER | Test AUC | Population ER | Population AUC | First Z pair AUC | Last Z pair AUC |
|---|---:|---:|---:|---:|---:|---:|
| [Previous progressive solver](TRANSPORT.md) | .185700 | .898078 | .188813 | .897067 | .662956 | .969721 |
| New start alone | .185575 | .898429 | .188510 | .897374 | — | — |
| HTEMTL | .185600 | .898442 | .188505 | .897379 | .975012 | .975012 |
| pHTEMTL | .185600 | .898442 | .188505 | .897379 | .875692 | .975012 |
| pHTEMTL with L = 0 | .185600 | .898442 | .188505 | .897379 | .976760 | .975012 |

Both model means clear the Table 1 references for ER / AUC (.2076 /
.8906 shallow and .2042 / .8868 progressive). The initializer also
clears those references. The data draws and optimization schedules
differ from the paper.

Compared with the earlier progressive solver on the same problems,
the mean test AUC increases by .000364 and final map pair AUC by .005291.
The corresponding paired bootstrap intervals are [.000113, .000645]
and [.001649, .009331]. The mean ER reduction is .000100, with an
interval spanning zero. The progressive fit improves pair AUC from
its first to last Z in 39/40 draws. Its first map scores below the
refitted L = 0 control's first map, and the terminal pair rankings are
equally accurate in all 40. The paired first map is not unique. Changing
signs of singular vectors can change this intermediate diagnostic.

All 40 progressive fits have lower Eq. (12) objectives than their
observed-only counterparts. Mean objective drops from .890226 to
.887039. ER ties on every draw, and AUC ties on 38/40. A better objective
here provides little evidence of better unrestricted prediction.
Most predictive performance comes from the common initializer.
The intervals in this document are descriptive 95% percentiles from
20,000 resamples of entire paired problems with RNG seed 7711, without
multiplicity adjustment.

Median single-thread process CPU time per progressive fit falls from
.20279 to .14684 seconds (1.38×), with 33/40 faster fits. One posterior
estimate replaces two. Both times include fitting from raw training
arrays and model assembly. Generation, evaluation and the conditional
factorization checks are excluded. Order alternates after a discarded
warm-up. Absolute times depend on machine load.

### Fixed predictions

Let Q denote the final prediction matrix W₂ and P the base W₁. Hold Q
fixed at the fitted pHTEMTL value and recompute the best observed-only
representation and the feasible paired representation below. Both
reconstruct the **same** Q. First-layer cost includes the base ridge
penalty, reconstruction penalty and nuclear norms of Z₁ and L₁.

| Fixed output | Mean rank P without L | Mean rank P paired | Cost without L | Cost paired | Mean relative saving |
|---|---:|---:|---:|---:|---:|
| Synthetic, 40 problems | 20 | 10.5 | .05281063 | .04963702 | 6.016% |
| [School](../results/spectral_school.csv), 20 permutations | 18 | 9 | 2.84901498 | 2.84900056 | .000505% |

Synthetic base rank ranges from 10 to 12 with pairing. The reduction
in first-layer cost at fixed Q ranges from 4.21% to 7.17%. This
comparison separates representation from a separate fit of Q. A lower
base rank alone does not imply lower model storage or runtime.

For School we use training data only, the [centered regression](SCHOOL_CENTERED.md)
pipeline, seeds 340–359, (λ, γ, β) = (1.5, 2, .05), and an 18-step cap
per stage. The existing unrestricted hidden solver yields the fixed Q.
Its mean first-layer cost, 2.84482821, is **lower** than the cost from
pairing on every draw. The paired construction illustrates feasibility
and leaves the predictions unchanged. We recommend retaining the
existing School optimizer for this objective. The CSV's earlier
objective uses the original solver's quadratic factor penalties, which
upper-bound the nuclear norms. The column for the earlier first-layer
cost uses the actual nuclear norms for the comparison in this section.

## Separate base-rank experiment

A rank-r P can produce Q of rank at most r with PZ alone and up to
2r with PZ + LP. We checked this distinction on [30 additional
problems](../results/spectral_stress.csv), seeds 850–879, using a rank-10 limit on
P alone. **The paper does not impose this cap.** The 20-task setup
gives the cutoff by halving the smaller matrix dimension, without using
any true group sizes. The two models have different capacities under
this common base-rank limit. This is a mechanism check, not a comparison
at equal parameter count.

| Updates | Base rank limit | Hidden ER / AUC | Refit L = 0 ER / AUC | Hidden ER / AUC wins |
|---|---|---|---|---|
| 1 | 10 | .189667 / .896256 | .198800 / .885811 | 25 / 30 |
| 1 | None | .189667 / .896256 | .189667 / .896257 | 0 / 0 |
| 12 | 10 | .190067 / .896201 | .201017 / .884589 | 25 / 29 |
| 12 | None | .190067 / .896198 | .190133 / .896202 | 5 / 13 |

At the rank limit, both base matrices have rank 10, and Q has rank 20
with L and 10 without it on every draw. In the one-update experiment
the mean ER reduction is .009133 [.006167, .012317] and the AUC gain
is .010445 [.008306, .012875]. Both population metrics improve on
all 30 capped problems. The final map pair AUC gain of .000158
[−.000087, .000393] is inconclusive. The longer run gives a pair AUC
gain of .009014 [.004245, .013990] under the cap. Removing the cap
leaves little evidence of a predictive advantage in either schedule.

The hidden model uses a complete pairing across the two halves of
the spectrum under the cap. The L = 0 model projects the common
initializer and every proposed predictor to its closest rank-10 matrix
in Frobenius norm. Both optimize Q separately with backtracking.
The single step uses the selected .1 learning rate. The 12-step
sensitivity run uses rate 1. Neither procedure guarantees a globally
optimal predictive model.

## Derivation

At fixed Q, the data loss and the minimized terminal cost depend only
on Q. The same spectral shrinkage reaches that terminal minimum with
or without hidden maps, as described in [the transport study](TRANSPORT.md).
The remaining first-layer problem in Eq. (12) has positive penalties
and an exact constraint.

```math
\min_{P,Z,L}\;\tfrac\beta2\|P\|_F^2+
\tfrac\lambda2\|P-Q\|_F^2+\gamma(\|Z\|_*+\|L\|_*)
\quad\text{subject to }Q=PZ+LP .
```

### Exact observed-only minimum at fixed Q

With L = 0, project P onto the column space of Q. This preserves PZ = Q
and can only reduce both quadratic terms. Thus P may be taken to
have rank r = rank(Q). If r = 0 the zero solution is optimal.
Projecting Z onto the row space of P gives P⁺Q without increasing its
nuclear norm. Write the thin SVDs as P = Uₚ diag(x) Vₚᵀ and
Q = U diag(s) Vᵀ with descending positive singular values. Then
R = UₚᵀU is orthogonal. Nuclear norm duality with test matrix R gives

```math
\|P^+Q\|_* =
\|\operatorname{diag}(1/x) R \operatorname{diag}(s)\|_*
\ge \sum_{ij} R_{ij}^2 s_j/x_i \ge \sum_i s_i/x_i .
```

The last inequality follows by rearrangement since the squared entries
of R form a doubly stochastic matrix. Aligning both sets of singular
vectors attains equality and maximizes the Frobenius inner product of
P and Q at these singular values. The optimum reduces to one scalar
problem per sᵢ, namely the block below with a = sᵢ and b = 0.
Its unique positive minimizer increases with a, so ordering is preserved.
This proves a conditional minimum for L = 0. It does not minimize over Q.

### Two output modes from one base mode

For two orthogonal singular directions of Q with values a ≥ b > 0
define u± = (√a uᵢ ± √b uⱼ)/√(a+b) and likewise v±.
Use a single base mode of size x > 0.

```math
P=x u_+v_-^\top,\quad
Z=\frac{a+b}{2x}v_-v_+^\top,\quad
L=\frac{a+b}{2x}u_-u_+^\top.
```

The cross terms in PZ and LP cancel. Their sum is exactly
a uᵢvᵢᵀ + b uⱼvⱼᵀ. The nuclear norms add to (a+b)/x and the inner
product of P and Q is x(a−b). Minimize the resulting scalar expression.

```math
f(x) = \tfrac{\beta+\lambda}{2} x^2-\lambda(a-b)x
+\gamma(a+b)/x+\tfrac\lambda2(a^2+b^2).
```

Its derivative has one positive root. Newton iteration solves
x − h − g/x² = 0, with h = λ(a−b)/(λ+β) and g = γ(a+b)/(λ+β).
Starting from max(h, ∛g), iterates increase towards the root by
concavity of this equation's left side. The implementation uses
seven iterations. A zero block costs zero.

Costs add across disjoint singular directions. The solver optimizes
a bipartite assignment between the leading and trailing halves of
the spectrum. By default it discards pairs without positive savings
relative to two singletons. This includes the full L = 0 solution
among feasible choices. Pairing gives an **upper bound** on the
minimum with hidden maps. The assignment excludes pairings within
a half and more general factorizations.

On a smooth branch, derivatives of the optimized block cost with
respect to a and b are λ(a−x)+γ/x and λ(b+x)+γ/x. The algorithm
combines these with the terminal derivative and the data gradient,
then refits the maps on every proposed output. At ties, assignment
changes or zero singular values it uses a trial direction only. In
particular the optimal singleton cost scales as s to the power 2/3
near zero and the zero direction used there is not a finite right
derivative. Only strict objective decreases are accepted.

## Initialization, validation and population metrics

Development used only training and validation observations. Pilot
seeds 7600–7623 explored posterior scale, noise, mask thresholds,
independent regularization and transport fraction. The final start
uses the same [training mask](../experiments/synthetic/anchored.py) and [posterior](../experiments/synthetic/refine.py)
machinery as the previous solver. Fit independent ridge logistic
weights at .02. Average co-membership matrices at thresholds 0, 1, 2.
Use 1.9 times the masked cosine matrix with unit diagonal followed
by eigenvalue stabilization. Multiply the approximate posterior
(noise .175) by .45, transport .8 of the way toward the masked Gram,
and scale by 1.25. The initializer assumes isotropic Gaussian inputs.

The common (λ, γ, β, φ) = (.00005, .0014, .00015, 1) matches the
earlier progressive solver. The [validation grid](../results/spectral_dev.csv)
uses seeds 7700–7719 with one update at rates .1, 1, 4 and 16.
Shallow, progressive, and L = 0 models each minimize mean validation
ER minus AUC independently. All choose .1. The L = 0 control re-fits
its own predictor with both hidden maps disabled.

For teacher θ, fitted column w and Gaussian label noise of variance
.01, let ρ = wᵀθ / (‖w‖ √(‖θ‖²+.01)). Then population ER is
arccos(ρ)/π by the angle between the two separating hyperplanes in
augmented Gaussian space. For AUC, take two independent samples
and form the score difference, the first latent label score and the
negative second latent label score. Their correlations are ρ/√2,
ρ/√2 and 0. By symmetry odd sign products have zero expectation.
Expanding the three positive-sign indicators and using pairwise
Gaussian sign expectations 2 arcsin(correlation)/π gives a positive
orthant probability of 1/8 + arcsin(ρ/√2)/(2π). Divide by 1/4, the
probability of a positive and negative label, to obtain
AUC = 1/2 + 2 arcsin(ρ/√2)/π. A constant zero predictor gets .5 on both.
The archive reports task means. These diagnostics use the teacher
only after fitting.

## Usage and reproduction

The [solver](../htemtl/spectral_pair.py) accepts any PreparedTasks problem and
a feature-by-task starting predictor. Gaussian assumptions apply only
to the study's initializer and population metrics.

```python
from htemtl import PreparedTasks
from htemtl.spectral_pair import fit

p = PreparedTasks(X_train, y_train)
m, trace = fit(p, p.stl(), .02, .1, .01, steps=4)
scores = [x @ v for x, v in zip(X_test, m.W.T)]
```

Use steps=0 to compare representations of an existing predictor,
hidden=False for the L = 0 control and depth=1 for the shallow fit.
The optional half_rank setting changes the feasible set and can
project the initial predictor when hidden=False.

Run the [experiments](../experiments/synthetic/spectral_study.py) from the repository root.
Only the School command requires [external data](SCHOOL_CENTERED.md#reproduction).
The summary reads the committed CSVs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_spectral_pair
python -m experiments.synthetic.spectral_study --summary
python -m experiments.synthetic.spectral_study --develop -o rerun_dev.csv
python -m experiments.synthetic.spectral_study -o rerun_synthetic.csv
python -m experiments.synthetic.spectral_study --stress -o rerun_stress.csv
python -m experiments.synthetic.spectral_study --school data/school.mat -o rerun_school.csv
```
