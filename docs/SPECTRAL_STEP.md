# A matched update from a strong joint initialization

[Optimizer](../htemtl/spectral_step.py) · [Study](../experiments/synthetic/spectral_step_study.py) ·
[Tests](../tests/test_spectral_step.py) · [Confirmation](../results/spectral_step.csv)

On 64 new synthetic problems, one preconditioned update from the
[Gaussian initializer](ISOMETRIC.md) lowers mean test error from
.190906 to .190203. A refit without hidden maps is very close at
.190516. The clearer benefit of hidden maps is a lower cost of
representing the fitted predictor at fixed output.

## Fit once or compare a grid

```python
from experiments.synthetic.isometric import prepare
from htemtl.spectral_step import DirectStep

# Balanced, signed Gaussian tasks only for this particular initializer.
problem, _, Q = prepare((X_train, y_train))
path = DirectStep(problem, Q)
hp = dict(lam=.018, gamma=.252, beta=.027, radius=.07, damping=.1)
model, trace, radius = path.fit(**hp)
control, _, _ = path.fit(**hp, hidden=False)
scores = [x @ w for x, w in zip(X_test, model.W.T)]

# Vary the settings at a common start and keep results in input order.
grid = [(.018, .252, .027, r, d) for r in (.03, .07) for d in (.1, 1.)]
for setting, (trial, losses, accepted) in zip(grid, path.sweep(grid)):
    print(setting, losses, accepted)
```

The optimizer takes any compatible prepared problem and a nonzero
feature-by-task matrix Q. Use a fresh path in each training fold.
The Gaussian initializer and numerical settings above target the
[Section 6.2 simulation](../experiments/synthetic/synthetic.py). A caller supplying a different
design should validate its initialization and penalties separately.

## Update and safeguards

Both arms start from the **same output Q**. The maps are profiled
separately in each arm using [spectral pairing](SPECTRAL_PAIR.md)
at depth two, with φ = 1. The observed-only first-layer cost is the
conditional minimum at fixed Q. The hidden solver additionally
considers feasible pairs of singular modes. It can decline any pair.
There is no base or output rank limit. The terminal penalty minimum
is the same in both arms. Any difference in the profiled update thus
comes from the first layer.

Let Q have thin SVD U diag(s) Vᵀ. For the objective gradient G on
the selected smooth branch, decompose

```math
g = \mathrm{diag}(U^\top G V),\qquad
B = G-U\,\mathrm{diag}(g)V^\top,\qquad
D = U\,\mathrm{diag}(g)V^\top + d B .
```

This damps rotations and motions outside the current singular spaces
by d in (0,1]. The singular-value part includes the gradient of the
profiled penalty. B comes entirely from the data loss. The two
components are orthogonal, so the inner product of G and D is
‖g‖² + d‖B‖². For radius r, try the following step.

```math
t = r\,\|Q\|_F / \|D\|_F,\qquad
Q' = Q - U\,\mathrm{diag}(\min(s,tg)) V^\top - t d B .
```

The elementwise minimum prevents overshooting zero along the old
singular directions. It leaves the off-diagonal component free.
For a weak singleton mode the first-layer cost scales as s^(2/3)
near zero. Its steep derivative can otherwise reverse a weak mode
in a single step. This safeguard also applies to the observed-only
control. The algorithm recomputes the SVD and maps at each trial
output, accepting only strict decreases of the full profiled
objective. It halves r after a rejection for up to 16 trials.
The reported radius is the one used before clipping. A returned
radius of zero means no update. At repeated singular values or
assignment ties the chosen decomposition supplies a trial direction.
This is an early-stopped method without a convergence claim.

## Validation

Exploratory training and validation on seeds 9600–9604 and 9610–9633
examined stronger penalties, longer schedules, spectral updates and
damping. The [selection sweep](../results/spectral_step_dev.csv) then used
seeds 9640–9655. For each arm minimize mean validation ER minus
macro AUC over 36 candidates. Multiply the previous penalties
(.00005, .0014, .00015) by 30, 60 or 180. Further multiply λ by
1 or 2. Try damping .1 or 1 and radius .03, .07 or .15.
Each arm separately and the equal-weight average across arms
selected the same point (180, 2, .1, .07). The validation ER / AUC
were .190563 / .894992 with hidden maps and .190281 / .894914
without. All confirmation settings were frozen before testing.

## Paired results

Each seed 9700–9763 gives 20 tasks, each with 200 training and 100
test examples. Confirmation validation rows are unused. Test ER
pools examples. AUC averages over tasks. Pair AUC ranks all 190
unordered task pairs by the symmetrized absolute terminal Z entries.
The teacher and planted groups enter only the population and pair
diagnostics. The simulation draws, initialization and fitting schedule
differ from [Jin et al., Table 1](https://doi.org/10.3233/FAIA230392),
which gives .2042 / .8868 for pHTEMTL. The common initializer alone
already clears these references.

| Arm | Test ER | Test AUC | Population ER | Population AUC | Pair AUC |
|---|---:|---:|---:|---:|---:|
| Q alone | .190906 | .895899 | .189669 | .896622 | — |
| Previous frame solver | .190906 | .895914 | .189665 | .896626 | .975991 |
| Previous direct restart | .190930 | .895900 | .189671 | .896620 | .976804 |
| Previous shallow restart | .190930 | .895903 | .189671 | .896620 | .976799 |
| New update | .190203 | .896083 | .189476 | .896802 | .977587 |
| New update, L = 0 | .190516 | .896063 | .189492 | .896788 | .977249 |
| No safeguard | .190328 | .895984 | .189563 | .896722 | .977592 |
| No safeguard, L = 0 | .190656 | .895685 | .189830 | .896473 | .977249 |
| Five updates | .192008 | .894239 | .191241 | .895032 | .970387 |
| Five updates, L = 0 | .190672 | .895832 | .189722 | .896558 | .975771 |

The previous frame solver uses its independent base and Q from
the same training run. Prior direct and shallow restarts take
one Euclidean step at rate .1 from Q. Those three rows use the
earlier penalties. Comparing objective magnitudes across penalty
choices would be misleading.

Against the frame solver, ER fell by .000703 [.000102, .001313]
and AUC rose by .000170 [.000015, .000329]. Both improved on 38/64
problems each. The pair AUC gain .001596 [−.003276, .006507] is
inconclusive. Intervals here and below are descriptive 95% paired
percentile intervals from 20,000 resamples of entire problems with
seed 9700, without multiplicity correction.

### What changes when L is removed?

- With one safeguarded update, both arms accepted radius .07 on
  every problem. Enabling L lowered mean ER by .000313 [−.000047,
  .000672] and increased mean AUC by .000020 [−.000047, .000091].
  Pair AUC changed by .000338 [−.000614, .001376]. These are small,
  uncertain differences.
- At the **same fitted output** as the new hidden model, the best
  observed-only representation has mean objective 12.624435 versus
  12.407751 with hidden maps. The latter is lower on 64/64 problems.
  Every output has rank 20. Hidden base rank ranges from 10 to 15,
  averaging 12.72, versus 20 without L. Profiling L = 0 at the same
  output is distinct from refitting its predictor, which gives mean
  objective 12.699827.
- Without the safeguard, L raises AUC on 50/64 problems by a mean
  .000299 [.000187, .000410]. Protecting weak directions closes much
  of this gap. With five safeguarded steps the hidden model reduces its
  mean objective to 10.567774 but loses .001593 AUC against L = 0.
  The predictive benefit depends on optimization and stopping. A
  general advantage of hidden maps or greater depth remains unproven.

## Computational cost

[Frame timings and scores](../results/spectral_step_frame.csv) alternate order on
the same 64 problems after a discarded warm-up. The new solver uses
less fitting CPU on 57/64 problems, with median 3.27 vs 4.47 ms.
Including the common Gaussian preparation yields 21.76 vs 24.47 ms
at the median but 43.83 vs 40.82 ms at the mean. Only 36/64 combined
times improve. Preparation costs varied on the shared host.

[Grid timings](../results/spectral_step_time.csv) isolate fitting from an existing
Q on seeds 9800–9811. Each run fits 36 settings with and without L.
The reference constructs a fresh DirectStep per fit. The batched
version shares one starting SVD and data gradient, caches initial
profiles by penalty triple within a batch of 12 and evaluates the
first logistic trials in one forward pass per equal-size task group.
Backtracking stays independent. Other loss types retain the scalar
evaluation. Timing uses single-thread process CPU, alternating order
after a warm-up, excluding preparation, scoring and result checks.

Median time was .3700 s separately and .1576 s batched. The median
paired speedup was 2.41× with all 12 comparisons faster. All 864
predictor matrices and accepted radii agreed exactly in this run.
The largest training trace discrepancy was below 7.11e−15. Other
BLAS implementations and near ties may produce different rounding.

## Reproduction

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_spectral_step
python -m experiments.synthetic.spectral_step_study
python -m experiments.synthetic.spectral_step_study --run new_step_results
```

The first study command verifies the archives and prints the paired
summaries. The second writes four CSV files to a new directory and
checks that validation choices match before confirmation.
