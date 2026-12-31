# Anchored updates from the stronger posterior

A large update tuned for independent logistic weights previously hurt
prediction from a stronger [posterior start](TASK_UPDATES.md). This
optional optimizer limits changes in the current task span and outside
it separately. On 20 new synthetic problems it improves prediction over
the [v2 pipeline](REFINE.md). The improvement over a matched no-hidden
fit is small and is less clear when that control is tuned separately.

## Predictions and grouping

Each task uses 200 training, 100 validation and 100 test observations
from the original generator. The [confirmation records](../results/anchored.csv)
use seeds 100–119. ER pools decisions. AUC averages task ROC areas.
Grouping uses distinct unordered task pairs, excluding the diagonal.
The Z columns score symmetrized absolute coefficients. The last column
scores absolute cosine similarity of the predictive columns of W.
True group assignments enter only these diagnostics. For controls with
no Z the CSV repeats the cosine statistic in the two pair columns.


| Pipeline | ER ↓ | AUC ↑ | First Z | Terminal Z | Cosine of W |
|---|---:|---:|---:|---:|---:|
| posterior | 0.192550 | 0.894740 | — | — | 0.914209 |
| alternate | 0.190875 | 0.895828 | — | — | 0.924087 |
| average | 0.191650 | 0.895590 | — | — | 0.919422 |
| proposal | 0.190475 | 0.896041 | — | — | 0.933303 |
| v2-HTEMTL | 0.192725 | 0.894113 | 0.911794 | 0.911794 | 0.907464 |
| v2-pHTEMTL | 0.193800 | 0.893857 | 0.919529 | 0.925381 | 0.907121 |
| v2-pHTEMTL-L0 | 0.193875 | 0.893957 | 0.921558 | 0.922860 | 0.906351 |
| HTEMTL | 0.190575 | 0.896013 | 0.859576 | 0.859576 | 0.933172 |
| pHTEMTL | 0.190675 | 0.896018 | 0.702496 | 0.853691 | 0.933271 |
| pHTEMTL-L0 | 0.191850 | 0.895685 | 0.702496 | 0.853814 | 0.933140 |
| pHTEMTL-L0-selected | 0.191400 | 0.895755 | 0.702496 | 0.827852 | 0.932632 |

Both anchored fits have lower mean ER and higher mean AUC than the
Table 1 references for HTEMTL (.20760, .89060) and pHTEMTL (.20420,
.88680). The posterior alone also clears those numbers. The data
draws differ from the paper, so these are numerical comparisons.

For pHTEMTL, grouping AUC on W increases from .91421 at initialization
to .93327, nearly identical to the proposal and matched L = 0 fits.
The terminal Z improves on the first Z within the model, yet falls below
v2 (.85369 versus .92538). Predictive accuracy and recovery of the
group structure through Z therefore give different rankings.
## What changes the result?

Paired benefits are positive for lower ER and higher AUC. The intervals
resample 20 whole synthetic problems 20,000 times with seed 2200. They
are descriptive 95% percentile intervals without a multiple-testing
adjustment. Win counts compare each metric strictly on the same draws.

| pHTEMTL compared with | ER reduction [interval] | AUC gain [interval] | ER / AUC wins |
|---|---|---|---|
| Original posterior | .001875 [.000475, .003125] | .001279 [.000385, .002137] | 15 / 14 |
| v2 pHTEMTL | .003125 [.001450, .004825] | .002161 [.000948, .003360] | 16 / 16 |
| Matched L = 0 | .001175 [.000075, .002350] | .000333 [.000043, .000626] | 15 / 13 |
| Separately tuned L = 0 | .000725 [−.000325, .001825] | .000263 [−.000055, .000577] | 10 / 13 |
| New shallow fit | −.000100 [−.000325, .000125] | .000006 [−.000041, .000052] | 4 / 11 |
| Direct proposal | −.000200 [−.000475, .000075] | −.000023 [−.000072, .000026] | 5 / 9 |

The matched L = 0 result supports a modest benefit from the orthogonal
correction under this update rule. Both intervals span zero against
the separately tuned L = 0 fit. The direct proposal already achieves
the same predictive quality. The observed gains mainly reflect the
training-derived graph and update directions. There is little evidence
for additional benefits from depth or the last gradient step.

## Method and controls

1. Start from the v2 posterior W. Independently estimate a task graph from
   the training-only logistic ridge fit. Given its task cosine c, use
   the log density ratio for two zero-mean Gaussian working scales
   (.28 versus .068). Merge the block pair with the largest summed
   cross-block evidence while that sum exceeds a cutoff. Average the
   co-membership matrices at cutoffs .5, 1.5 and 2.5 to obtain M. No
   cluster count or planted membership is supplied.
2. Form an alternative covariance from 1.9 times the elementwise product
   of M and the ridge cosine matrix. Reset its diagonal to one and apply
   v2 stabilization. One extra posterior fit with this covariance yields
   A. Report A and the simple mean of W and A as controls.
3. Estimate a transfer direction from two changes of inverse covariance,
   each after adding an identity and removing the diagonal of the
   difference. The changes compare the old and new prior covariance,
   then the W cosine matrix before and after masking with M. Multiply W
   by their sum and apply the same damped inverse logistic Hessians as
   [task_updates.py](../experiments/synthetic/task_updates.py) before projecting into the column
   span of W.
4. Mix that projection with the in-span part of A − W in proportions
   .65 and .35 after normalizing each to the norm of W. Multiply by
   .085 to obtain T. The remaining orthogonal part of A − W is scaled
   to .035 times the norm of W to obtain N. The direct proposal is
   W + T + N. The shallow optimizer can update its predictor directly.
   The progressive optimizer starts at W₁ = W, Z₁ = I and L₁ = 0.
   Its proposed maps are 1.25(I + W⁺T) and 1.25NW⁺, where W⁺ is the
   pseudoinverse. The common scale affects the training objective
   while preserving score order. Setting L = 0 removes N. Both arms
   can subsequently move W₁.
5. Backtrack the map step, then the gradient step on W₁, requiring exact
   profiled objective decrease. The shallow arm uses the same scaled
   proposal, followed by a gradient step on W. As in the prior experiment,
   λ = .0005, γ = .00004, β = .00015 and φ = 1. Both steps were
   accepted on all draws. The fits are early-stopped.

Development used training and validation only on seeds 2200–2213.
Exploratory comparisons covered graph construction, curvature and
alternative directions. The replayable final grid tests mixture weights
0 and .35, span radii .065 and .085, outer radii 0, .035, .055 and
.085, and learning rates .2 and 1. Select highest mean validation AUC
separately for nonzero and zero outer radii. The resulting rates are
.2 for the full method and 1 for the separately tuned control. The
matched control keeps .2. Their respective validation AUCs are .89861,
.89821 and .89818. The new settings are fixed across confirmation
problems. V2 retains its per-problem validation search.

## Reproduction

Use the standard dependencies from the repository root. The optimizer
assumes signed binary labels, a balanced Gaussian design, and full
column rank at the posterior start.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_anchored
python -m experiments.synthetic.anchored --development
python -m experiments.synthetic.anchored --summary
python -m experiments.synthetic.anchored --out check.csv --time-out timing.csv
python -m experiments.synthetic.anchored --summary --out check.csv --time-out timing.csv
```

[Median CPU times](../results/anchored_time.csv) were .299 s for v2 and .307 s
for the anchored pipeline. The timing order alternates by seed. Both
include initialization and their own controls, excluding data generation
and test scoring. The new method computes an additional posterior and
uses dense per-task Hessians. V2 searches multiple schedules. These
measurements do not show a speedup. The original timings were retained
when adding the W cosine diagnostic on a repeat run.
