# Can a hidden map transfer information outside the current task span?

An optional solver for the depth-two nuclear-norm model uses one
predictor as the base and a second predictor to propose an update.
It can use an arbitrary training-derived proposal. Its built-in
proposal assumes balanced, isotropic Gaussian tasks with binary
responses, as in the Section 6.2 simulation. The method uses no
rank cap, group labels, teacher coefficients or extra training
observations.

On 48 synthetic problems, the hidden map improves test AUC on all
48 comparisons against an observed-only transfer from the same base.
If we allow a direct restart at the proposed output, both approaches
predict about equally well. See [the comparison](#paired-confirmation).

## Reuse the solver

```python
from experiments.synthetic.bilateral import prepare, fit, lift

# Gaussian design only, X and Y shaped (T, n, d) and (T, n), signs ±1.
problem, base, target = prepare((X, Y), scale=1.6, sigma=.15)
model, trace, proposal, fraction = fit(problem, base, target)
control = fit(problem, base, target, hidden=False)[0]
predictions = [x @ w for x, w in zip(test_tasks, model.W.T)]
# To solve only the conditional map problem on two supplied predictors
result = lift(base, target, iterations=24)
print(result.bound, result.cost)
```

For other designs, give `fit` an existing `PreparedTasks` object and
two feature-by-task matrices computed without test observations.
The initial base must have full column rank and a condition number
below 10⁹. There is no rank constraint on subsequent weights. The
[implementation](../experiments/synthetic/bilateral.py) uses a low-rank `FactorMap` for each
hidden operator. `model.Z[0]` is a dense task matrix and `model.Z[1]`
is a `FactorMap`. As in the other optional solvers, use `model.W` for
prediction. The default solver in [htemtl.py](../htemtl/model.py) is unchanged.

## Conditional map problem

Given a base P with d rows and T columns and a proposed output Q,
consider the convex problem

```math
\min_{Z,L}\ \|Z\|_*+\|L\|_*\qquad PZ+LP=Q.
```

At fixed P and Q these are the only variable terms of the objective
after terminal shrinkage. With L disabled, the closest feasible output
in Frobenius norm is PP⁺Q. Its Z is uniquely determined by P⁺Q.
With L enabled we can realize Q exactly, including its component
orthogonal to P. An elementary choice sets Z = P⁺Q and L = (Q−PZ)P⁺.
We use this feasible pair to initialize the search below.

Write P = USVᵀ (thin SVD), J = QV, A = UᵀJ, B = VᵀZV. Only LU affects
the constraint, so replacing L by LUUᵀ can only decrease the nuclear
norm. Then LU = UX + (I−UUᵀ)JS⁻¹. Obtain a thin QR factorization NR
of the residual, where N has orthonormal columns. The columns of the residual are orthogonal to U. Thus the
singular values of LU equal those of D formed by stacking X over R,
even if the QR has redundant rows. The reduced problem is

```math
\min_{B,D}\ \|B\|_*+\|D\|_*,
\quad SB+XS=A,\qquad D=\begin{bmatrix}X\\ R\end{bmatrix}.
```

This removes the need for dense hidden operators. After a thin factorization, all inner
iterations use matrices of at most 2T by T. In Douglas–Rachford
splitting the first proximal step soft-thresholds the singular values
of B and D with a common threshold equal to the initial nuclear sum
divided by 2T. Call this proximal point H, and the current iterate Y.
Project 2H−Y onto the affine constraints to obtain F, then update
Y ← Y + F − H. To project, restore the lower rows R and correct each
pair (Bᵢⱼ, Xᵢⱼ) along (sᵢ, sⱼ) by the residual divided by sᵢ²+sⱼ².
Keep the lowest cost among the initial pair and all feasible F.

The dual lower bound uses test matrices H₁,H₂ satisfying

```math
\|SH_1\|_{op}\le1,\qquad
\left\|\begin{bmatrix}H_1 S\\ H_2\end{bmatrix}\right\|_{op}\le1.
```

By nuclear norm duality, ⟨A,H₁⟩+⟨R,H₂⟩ bounds the cost from below.
Project Y−H onto the normal space of the affine constraints and
divide both dual matrices by the larger of the two spectral norms.
Keep the best lower bound including zero. The bound applies only
to the fixed transfer, not the entire nonconvex fit. In the L = 0
control, cost and bound refer to the projected output.

## Fitting and controls

Start at Z₁ = I, L₁ = 0 and W₁ = P. Backtrack from the fitted map
proposal toward this identity until the original depth-two objective
decreases. The terminal layer is solved spectrally for every trial.
With the accepted first maps fixed, take a gradient step on all of W₁
with its own backtracking. The new W₁ is free to move outside the
initial span in both arms. There is no penalty for deviation from Q.
A rejected update leaves the old state intact. The trace starts at
the identity solution. All comparisons use φ = 1 and (λ, γ, β) =
(.00005, .0014, .00015). The main transfer uses 24 inner iterations
and one base step at rate .1. The observed-only map step is closed
form. Both use the same initial base, target and base update budget.

The proposal adapts the [earlier posterior](../experiments/synthetic/refine.py) method.
It uses float32 for the two large design multiplications and float64
for the small covariance and probability computations. Nine iterations
with identity task covariance replace independent logistic L-BFGS for
the initial directions. Multiply these directions by .35 to form P.
Build the average training [co-membership mask](../experiments/synthetic/anchored.py) over
thresholds −1, 0, 1 from their cosines. Multiply masked cosines by the
selected scale, reset the diagonal to one and clip eigenvalues as in
`refine.stabilize`. Run 12 coupled iterations at the selected noise
level σ. Move 80% toward the [masked Gram target](TRANSPORT.md) and
multiply by .5625 to obtain Q.

Pilot validation on seeds 8850–8865 explored the independent iteration
count, mask thresholds and covariance scale. The [final grid](../results/bilateral_dev.csv)
uses seeds 9000–9019. Minimize mean validation ER minus AUC for Q
itself over scales 1.6, 1.7, 1.8 and σ in {.15, .20}. The winner
is (1.6, .15). Independently tune the observed-only model over these
six proposals and base rates .1, 1, 4, 16. It selects (1.8, .20, 4).
The two validation-only pilot examples 8801 and 8802 checked the
solver before the grid search.

## Paired confirmation

The [archived rows](../results/bilateral.csv) use seeds 9100–9147 of the
[Section 6.2 generator](../experiments/synthetic/synthetic.py). Each seed supplies 20 tasks
with 200 training and 100 test examples per task. The per-seed
validation split is unused. ER pools all test examples. AUC averages
task-wise ROC areas. Pair AUC ranks all 190 off-diagonal task pairs
by the average absolute value of the forward and reverse entries of
the actual Z matrix, using the planted partition for evaluation only.
[Population metrics](SPECTRAL_PAIR.md#initialization-validation-and-population-metrics)
integrate out test inputs and noise. Teacher vectors enter those two
diagnostics only after fitting.

- **Previous** runs the [spectral solver](../htemtl/spectral_pair.py) with its
  original initializer and .1 learning rate on the same problems.
- **Independent** and **target** report P and Q before fitting the maps.
- **Residual** uses the elementary feasible pair without the splitting
  iterations. Its update of P still uses the original objective.
- **Bilateral**, **observed** and **observed tuned** compare the
  proposed method to both versions of the refitted L = 0 control.
- **Direct observed** and **direct hidden** use Q as the initial
  output in the spectral solver, bypassing the transfer from P. Each
  solves for its own base and makes one output update at rate .1.
- **Long** uses 12 base steps at rate 1 for both main transfer arms.
  This tests a changed step size as well as a longer schedule.

| Arm | ER | AUC | Population ER | Population AUC | First Z pair AUC | Last Z pair AUC |
|---|---:|---:|---:|---:|---:|---:|
| Previous | .186188 | .899295 | .188451 | .897866 | .863937 | .970474 |
| Independent | .234396 | .851176 | .235294 | .849623 | — | — |
| Target | .185646 | .899309 | .188594 | .897775 | — | — |
| Residual | .185656 | .899314 | .188583 | .897784 | .925960 | .972080 |
| Bilateral | .185740 | .899318 | .188590 | .897778 | .916227 | .972107 |
| Observed | .201302 | .885481 | .202817 | .883986 | .925960 | .956059 |
| Observed tuned | .199333 | .886924 | .201018 | .885777 | .925148 | .933524 |
| Direct observed | .185698 | .899308 | .188597 | .897772 | .979968 | .972247 |
| Direct hidden | .185698 | .899307 | .188597 | .897772 | .868619 | .972247 |
| Long bilateral | .186323 | .898884 | .188995 | .897386 | .916227 | .953658 |
| Long observed | .196271 | .890085 | .197840 | .888837 | .925960 | .946101 |

**Transfer from the same base.** The bilateral arm beats the matched
observed arm on 47/48 ER and 48/48 AUC comparisons. The mean ER
reduction is .015563 (paired 95% interval .013240 to .017885), and the
AUC increase is .013837 (.012225 to .015423). The terminal pair AUC
increases by .016049 (.010282 to .022525), with 39 strict wins. First
pair AUC is lower. The observed transfer misses about 20.29% of the
target's Frobenius norm before backtracking. The bilateral transfer
reconstructs Q to numerical precision. All 48 main bilateral proposals
are accepted in full, versus 22 observed proposals. Independently tuning
the observed arm reduces the AUC advantage to .012394. For the longer
schedule the matched bilateral AUC advantage is .008799, with 45 wins.

**Changing the starting point.** The direct observed arm reaches almost
identical ER and AUC to bilateral, and has lower training objective on
all 48 problems. The proposed Q is already highly predictive. The
result supports L for a short map transfer from an independent starting
base. It provides little evidence for a predictive advantage if we can
initialize directly at Q. The [paper](https://doi.org/10.3233/FAIA230392)
reports .2042 ER and .8868 AUC for pHTEMTL. Both bilateral and direct
observed clear those means on these new draws with the Gaussian
proposal. This comparison uses a different optimization schedule.

**Conditional cost.** At the same P and Q the 24 splitting iterations
reduce the mean nuclear sum from 31.16639 to 26.42392. Per-problem
relative savings average 15.23% and range from 13.79% to 16.81%.
The remaining gap (feasible cost minus dual bound divided by feasible
cost) averages 2.20% and never exceeds 2.48%. With a subsequent base
update the mean training objective falls from .772043 to .767202,
with all 48 lower than residual. The two arms have nearly equal test
metrics. The simple residual lift has slightly better population metrics.

**Timing.** Median single-thread process CPU time from raw arrays
through model assembly is .20909 s for previous and .15178 s for
bilateral (1.38×, 44/48 faster). Order alternates after a discarded
warm-up. This compares complete pipelines, including the changed
posterior computation. Generation, evaluation and the development
search are excluded. Host load varied. The paired test AUC difference
of .000023 (−.000336 to .000392) and ER reduction of .000448
(−.000406 to .001313) are inconclusive. Both population metrics
slightly favor the previous solver.

## Reproduction

The [study](../experiments/synthetic/bilateral_study.py) uses a single BLAS thread. The summary
reads the archived CSVs and generates percentile intervals from 20,000
paired resamples of complete synthetic problems (seed 9100). Intervals
are descriptive, without adjustment for multiple comparisons. To rerun
the experiment, write the two regenerated CSVs to distinct new paths.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_bilateral
python -m experiments.synthetic.bilateral_study --summary
python -m experiments.synthetic.bilateral_study --develop rerun_dev.csv
python -m experiments.synthetic.bilateral_study --confirm rerun_dev.csv -o rerun.csv
```
