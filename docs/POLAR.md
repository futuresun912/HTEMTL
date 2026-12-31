# A faster conditional solver and a test of initialization sensitivity

The [two-sided transfer](BILATERAL.md) can use a polar decomposition
to initialize its splitting algorithm. At fixed predictors this reduces
the gap to a dual lower bound and saves time. A separate switch changes
how the predictor is proposed on isotropic Gaussian tasks. The
predictive gains in this study come mostly from the proposal.

## Usage

```python
from experiments.synthetic.bilateral import prepare, fit, lift

# For the balanced Gaussian simulation, X is T x n x d and Y is T x n.
task, p, q = prepare((X, Y), refresh=True)
model, trace, proposal, fraction = fit(task, p, q, accelerated=True, iterations=12)
scores = [x @ w for x, w in zip(test_tasks, model.W.T)]

# To solve only the fixed-endpoint problem, use any training-derived P, Q.
pair = lift(p, q, accelerated=True, iterations=24)
print(pair.cost, pair.bound, pair.iterations)
```

The two switches are independent and default to false. Use `fit`
on your own prepared tasks with a full-column-rank base and a target
of the same shape. For the measured problems, 12 iterations offer a
good balance of cost and speed. Use 24 when the smaller certificate
gap matters. The certificate applies **only to the map problem with
fixed P and Q**, before backtracking and the update of the base.
The accelerated scheme can perform worse on different spectra.
With `hidden=False` we retain the direct least-squares solve.
With zero iterations both solvers return the same residual lift.

## Conditional optimization

Use the reduced variables of [BILATERAL.md](BILATERAL.md#conditional-map-problem).
The target is to minimize the sum of nuclear norms of B and D under
the constraints SB + XS = A and D = [X; R]. Start from B = 0 and
D₀ = [A S⁻¹; R]. Let G be the polar factor of D₀ computed as the
product of the thin left and transposed right singular vector matrices.
Partition G into upper and lower row blocks G₁ and G₂. Put

```math
H=G_1 S^{-1}, \qquad c=\max(1,\|S H\|_{op}).
```

Then (H/c, G₂/c) is dual feasible because the two constrained operators
are SH/c and G/c. Its lower bound is the nuclear norm of D₀ divided
by c since the inner product of G with D₀ equals that nuclear norm.
A scaled isometry P has c = 1 up to roundoff and needs no splitting
iterations. In general, start the splitting state at
(τSH, D₀ + τG). The displacement uses the full normal vector.
Only the lower bound uses the rescaled dual. Keep the better feasible
cost from the residual and pure left initializations.

Each iteration takes the same two singular-value thresholding steps
and affine projection as before. Use four times the original threshold
and multiply the splitting residual by 1.6. Every eight steps and
at the final step, let B̂ be the proximal output for B and evaluate
this feasible candidate

```math
B=\widehat B, \qquad D=[(A-S\widehat B)S^{-1};R].
```

This keeps the small singular directions removed by the proximal step
out of B. The affine projection still determines the splitting update.
Check the same projected dual bound as before and retain the strongest
bound. At 24 steps, the original iteration loop requires 48 proximal
and 96 monitoring SVDs. The accelerated loop uses 48 proximal and 12
monitoring SVDs plus two extra initial decompositions. The method
keeps only thin factors for the hidden map.

## Fixed P and Q

The [paired experiment](../results/polar.csv) uses 32 new [Section 6.2](../experiments/synthetic/synthetic.py)
draws, seeds 9300–9331. Each has 20 tasks with 200 training examples
and 100 test examples per task. All four rows use the same original
[Gaussian proposal](BILATERAL.md#fitting-and-controls), depth two,
φ = 1, (λ, γ, β) = (.00005, .0014, .00015), one base update at rate .1
and no rank constraint. All proposals are accepted in full. The
per-problem relative gap is (cost − bound) / cost. The cost covers
the two first-layer nuclear norms at fixed P and Q. The objective
includes the subsequent update of P.

| Solver | Mean cost | Mean bound | Mean gap | Max gap | Mean objective | Median fit, ms |
|---|---:|---:|---:|---:|---:|---:|
| Previous, 24 | 26.26335 | 25.68467 | 2.2060% | 2.5051% | .760657 | 37.98 |
| Polar, 6 | 26.20066 | 25.58636 | 2.3439% | 2.9026% | .760448 | 12.22 |
| Polar, 12 | 26.13669 | 26.04631 | .3450% | .4764% | .760394 | 17.66 |
| Polar, 24 | 26.13544 | 26.12654 | .0339% | .0750% | .760385 | 26.33 |

The 12-step version lowers conditional cost on all 32 draws, lowers
the final objective on 31, and runs faster on 30. Six steps improve
the feasible cost but leave a looser average bound. Compared with the
old solver, the 24-step polar version changes test ER by +.000063 and
test AUC by +.000005. Both paired intervals include zero.

## Refreshing the Gaussian proposal

The optional `refresh` setting keeps the independent base P, mask,
scale, noise and total number of coupled posterior iterations unchanged.
It updates the masked covariance after iterations 5 through 11,
instead of 5, 8 and 11. This changes Q. Training-only solver pilots
used seeds 9200–9203. Validation pilots on 9200–9211 compared refresh
frequency, shifts in covariance within and between estimated groups,
and the amount of transport. We retained the more frequent update
with the existing transport setting and no extra shift. We used no
teacher information or confirmation-set labels to select the method.

| Method | Test ER | Test AUC | Population ER | Population AUC | Last Z pair AUC |
|---|---:|---:|---:|---:|---:|
| Previous, 24 | .189547 | .896454 | .188907 | .897491 | .987687 |
| Polar, 24 | .189609 | .896460 | .188907 | .897490 | .987682 |
| Refresh + polar, 24 | .189156 | .896769 | .188490 | .897879 | .988414 |

ER pools all examples and AUC averages tasks. The population metrics
integrate out fresh inputs and noise. Grouping uses the actual terminal
Z on the 190 unordered pairs. The teacher is used for evaluation
only, as in the [spectral comparison](SPECTRAL_PAIR.md).
Refresh + polar improves test AUC over the previous solver on 24/32
draws with a mean gain of .000314 (95% paired interval .000129 to
.000515). The ER reduction is .000391 (−.000063 to .000828).
The mean objective rises from .760657 to .776127. Changing the
proposal improves these predictive averages at the expense of the
training objective. All three means clear the pHTEMTL reference
.2042 / .8868 in [Table 1](https://doi.org/10.3233/FAIA230392)
with an additional Gaussian initializer and different draws.

## How sensitive is the hidden-map gain to the starting point?

With the refreshed Q, compare both models starting from the same P.
For the intermediate cases replace P with (1−a)P + aQ normalized
back to the original Frobenius norm. This controls the overall scale.
For each a, the observed-only model uses the best Frobenius projection
onto the base span, the same backtracking and its own unrestricted
base step. The mismatch is the relative Frobenius norm lost by that
projection before backtracking. The restart instead uses the
[spectral solver](../htemtl/spectral_pair.py) to re-fit each representation
directly at Q and make one output update at rate .1.

| Starting point | Observed mismatch | Hidden ER / AUC | Observed ER / AUC | Hidden wins ER / AUC |
|---|---:|---|---|---|
| Independent | 20.90% | .189156 / .896769 | .204734 / .882921 | 32 / 32 |
| a = .5 | 7.37% | .189109 / .896781 | .191328 / .895641 | 24 / 27 |
| a = .9 | 1.35% | .189203 / .896769 | .189359 / .896788 | 15 / 17 |
| Restart at Q | — | .189156 / .896782 | .189156 / .896782 | 0 / 0 |

The mean test AUC advantage is .013847 [.012245, .015492] at the
independent start, .001140 [.000757, .001530] halfway, and −.000019
[−.000115, .000078] near the target. Both test metrics tie on every
direct restart. The hidden map helps most when the starting span
excludes a sizable component of the training-derived target and
the base has a limited update budget. These results offer little
support for a general predictive advantage across initializations.

## Complete fits from raw arrays

A [separate replay](../results/polar_time.csv) of the same problems includes the
training proposal, map solver, base update and model assembly. Each
alternative uses the refreshed proposal. The comparison uses the
current signed-batch implementation throughout. Binary tasks now write
directly into a preallocated array, removing a temporary copy of the
largest batch in both methods.

| Solver and proposal | ER | AUC | Mean gap | Median CPU, ms | Faster than previous / 32 |
|---|---:|---:|---:|---:|---:|
| Previous, 24 | .189547 | .896454 | 2.2060% | 78.19 | — |
| Refresh + polar, 6 | .189172 | .896775 | 2.3260% | 58.12 | 27 |
| Refresh + polar, 12 | .189141 | .896769 | .3402% | 58.59 | 28 |
| Refresh + polar, 24 | .189156 | .896769 | .0323% | 74.71 | 21 |

Both timing runs use one BLAS thread, an excluded warm-up and a
rotating order. The first measures fitting from a common preparation,
the replay measures each method separately from raw training data.
Generation and scoring are excluded. Process CPU times depend on
host load. The replay checks both 24-step arms against their archived
metrics, conditional cost, bound and final objective. Repeated draws
provide no additional independent evidence. All intervals above
are descriptive 95% percentile intervals from 20,000 paired resamples
of the 32 complete synthetic problems with seed 9300 and no adjustment
for multiple comparisons.

## Reproduction

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_polar tests.test_bilateral
python -m experiments.synthetic.polar_study --summary results/polar.csv
python -m experiments.synthetic.polar_study --check results/polar_time.csv
python -m experiments.synthetic.polar_study -o rerun.csv
python -m experiments.synthetic.polar_study --timing rerun_time.csv --reference rerun.csv
```
