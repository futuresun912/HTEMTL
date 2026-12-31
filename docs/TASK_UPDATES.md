# Can the hidden map help from an independent logistic start?

On 20 new synthetic problems the two-layer model improved AUC over its
matched L = 0 control in 19 runs. The result depends on the starting point
and the early stopping budget. With the stronger [posterior initialization](REFINE.md)
the same update hurt prediction. The existing posterior pipeline remains
the stronger predictor in these trials.

## Confirmation on synthetic data

All methods use the same Section 6.2 problems (seeds 60–79), with 200
training, 100 validation and 100 test examples per task. Each entry below
comes from [the individual draws](../results/task_updates.csv). ER pools examples,
AUC averages task ROC areas with midranks, and pair AUC scores the
symmetrized absolute final Z against known task groups. For independent
weights and the initializer, pair AUC uses absolute cosine affinity.
Planted groups and weights never enter the optimizer or tuning.

| Method | ER ↓ | AUC ↑ | Pair AUC ↑ |
|---|---:|---:|---:|
| Table 1 HTEMTL | .20760 | .89060 | — |
| Table 1 pHTEMTL | .20420 | .88680 | — |
| Independent logistic start | .23985 | .84613 | .86628 |
| New HTEMTL | .20040 ± .00935 | .88792 ± .00737 | .85962 |
| New pHTEMTL | .20028 ± .00952 | .88801 ± .00741 | .85949 |
| New pHTEMTL, L = 0 | .20363 ± .01009 | .88289 ± .00835 | .83303 |
| New HTEMTL, mixing off | .23983 | .84613 | .80628 |
| New pHTEMTL, mixing off | .23978 | .84610 | .80638 |
| v2 posterior only | .19230 | .89578 | .91447 |
| v2 HTEMTL | .19243 | .89556 | .92242 |
| v2 pHTEMTL | .19255 | .89521 | .91403 |
| v2 pHTEMTL, L = 0 | .19213 | .89517 | .91090 |

The ± terms are sample SDs. Means for the new progressive arm clear
both paper references. The shallow arm falls short of the AUC reference
by .00268. Paper values are numerical references on different draws.

Enabling the hidden map decreased ER by .00335 on average (12/20
strict wins) and increased AUC by .00511 (19/20). The paired 95%
bootstrap intervals for these gains are [.00113, .00560] and
[.00344, .00703]. The paired resampling uses 20,000 draws of whole
problems, seed 1800, with no multiplicity correction. The grouping score
improves over the matched L = 0 arm, but remains below the starting
cosine score. Moving from shallow to progressive gives only .00009
higher AUC and .00013 lower ER. The ER gain interval includes zero.
The no-mixing controls show that signed transfer accounts for most of
the improvement over independent training.

### Sensitivity to the starting weights

After locking and running the primary comparison, we applied the identical
update rule to the v2 posterior weights, recomputing graph and curvature
there without changing hyperparameters. The original records were
identical on rerun. These exploratory controls reuse the same problems.

| Posterior start | ER ↓ | AUC ↑ |
|---|---:|---:|
| Before updates | .19230 | .89578 |
| New HTEMTL | .20743 | .87740 |
| New pHTEMTL | .20355 | .88122 |
| New pHTEMTL, L = 0 | .19578 | .89116 |

Every arm in this check lowers its training objective. None improves the
posterior's held-out mean. The hidden advantage reverses here. This
limits the interpretation to a particular optimizer and starting state.

## Update rule

[task_updates.py](../experiments/synthetic/task_updates.py) is an optional search strategy for
the profiled Eqs. (9) and (12). The general solver is unchanged. The
new search uses training-derived gradients, a task graph and logistic
curvature. No graph penalty enters objective evaluation.

1. Fit independent logistic predictors with ridge .01. Use this W
   for the shallow predictor and for W₁ of the two-layer model.
   The latter starts with Z₁ = I and L₁ = 0, so the initial scores match.
   Set λ = .0005, γ = .00004, β = .00015 and φ = 1. As in the general
   solver, solve the last layer analytically at each evaluation.
2. Compute a soft neighborhood graph from absolute cosines, allowing
   direct and two-hop connections. Shrink a signed covariance estimate
   toward the identity, invert it and use off-diagonal partial regression
   coefficients to mix normalized negative gradients. Each task uses its
   own inverse logistic Hessian with diagonal damping .02, scaled to unit
   average eigenvalue. Two rounds of gradient sharing produce the
   direction D. Zero transfer strength removes those messages.
3. For a shallow fit, try D directly on W. For a progressive fit let
   W⁺ be the pseudoinverse and set ΔZ = W⁺D and
   ΔL = (D − WΔZ)W⁺. For full column rank W, WΔZ + ΔLW = D.
   WΔZ stays within the current column span. ΔLW supplies the part
   outside it. The matched control keeps the same ΔZ and sets ΔL = 0.
   Both arms then take a gradient step on W₁ with their respective maps.
   This allows the control to move its initial span too. The shallow
   terminal solution alone cannot distinguish enabling L from setting
   it to zero.
4. Halve each trial step until the exact objective decreases, retaining
   the current point on failure. Both arms have independent backtracking
   and the same cap. All primary progressive arms accepted both steps.
   The algorithm is deliberately early-stopped. The results do not imply
   an advantage at convergence or a unique role for L under other
   parameterizations.

Development used only training and validation rows from seeds 1800–1809
for the search direction, graph settings, damping and step sizes. For
the final strength grid 1.2, 1.5, 1.8 the progressive validation AUCs
were .88420, .88526 and .88514. Strength 1.5 gave the highest AUC in
all three arms, including L = 0. It was fixed for confirmation. The v2
baseline retains its own validation search on every confirmation seed.

## Runtime and reproduction

Use the standard project environment. The experiment needs no data files.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_task_updates
python -m experiments.synthetic.task_updates --development
python -m experiments.synthetic.task_updates --summary
python -m experiments.synthetic.task_updates --out rerun.csv --time-out rerun_time.csv
python -m experiments.synthetic.task_updates --summary --out rerun.csv --time-out rerun_time.csv
```

The [CPU times](../results/task_updates_time.csv) alternate pipeline order over the
20 seeds. Median time was .13332 s for the fixed search and .25032 s
for v2, a 1.88× ratio. This comparison includes the starting weights,
training and primary controls in each pipeline. It excludes generation,
test scoring and the added posterior sensitivity experiment. V2 also
performs per-problem validation and has a different candidate and control
count. The ratio reflects those choices. Shared CPU load affects timings.
The new path stores one dense feature Hessian per task and requires full
column rank for the split. For wide problems or dependent tasks, use
the [general solver](../htemtl/model.py).
