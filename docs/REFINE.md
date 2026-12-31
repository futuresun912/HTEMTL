# Synthetic confirmation with a task covariance warm start

The revised pipeline improves both held-out prediction metrics and task-pair
recovery relative to the earlier graph warm start. **The initializer alone
has the strongest predictive means.** This experiment does not establish
that hidden tasks or additional layers cause the improvement.

## Protocol

We used validation-only pilots on seeds 940–949 to choose the optional
Gaussian-design initializer and four optimization schedules. We then
froze the candidates for 20 fresh synthetic problems, seeds 20–39.
The design follows Section 6.2. Each of the 20 tasks has 200 training,
100 validation and 100 test observations. Validation selects schedules
by minimizing ER minus AUC. No refit, shared examples between partitions,
test-based selection or true group labels enter training. We score the
symmetrized absolute affinity against known pair membership only after
model selection. Error rate pools all test examples. AUC averages over
tasks. The comparison uses the same splits for every model.

[Per-seed results](../results/refine.csv) include the original [v1 pipeline](../experiments/synthetic/subspace.py)
rerun on the new data. The following entries report mean ± sample SD.
Table 1 values are point references from the paper, with different
random draws. Both v1 and v2 achieve all four numerical targets on these
fresh trials. Only the paired comparisons isolate the change in software.

| Method | ER ↓ | AUC ↑ | Final pair AUC ↑ |
|---|---:|---:|---:|
| Paper HTEMTL | 0.20760 | 0.89060 | — |
| Paper pHTEMTL | 0.20420 | 0.88680 | — |
| STL with cosine affinity | 0.23453 ± 0.01298 | 0.85011 ± 0.01264 | 0.87040 |
| v1 initializer | 0.19030 ± 0.01113 | 0.89610 ± 0.00946 | 0.88221 |
| v1 HTEMTL | 0.19593 ± 0.01346 | 0.89148 ± 0.01081 | 0.87507 |
| v1 pHTEMTL | 0.19638 ± 0.01423 | 0.88990 ± 0.01060 | 0.86525 |
| v2 initializer | 0.18798 ± 0.01331 | 0.89803 ± 0.01035 | 0.91316 |
| v2 HTEMTL | 0.18900 ± 0.01372 | 0.89753 ± 0.01045 | 0.91084 |
| v2 pHTEMTL | 0.18943 ± 0.01366 | 0.89745 ± 0.01050 | 0.90698 |

The paired estimates below use 20,000 bootstrap resamples of entire trials
with a fixed seed. The intervals are descriptive 95% percentile intervals,
without adjustment for multiple comparisons. Positive changes favor v2.

| Comparison to v1 | ER reduction [interval] | AUC increase [interval] | Wins in ER / AUC |
|---|---:|---:|---:|
| HTEMTL | 0.00693 [0.00390, 0.01005] | 0.00605 [0.00480, 0.00721] | 16 / 20 |
| pHTEMTL | 0.00695 [0.00340, 0.01030] | 0.00755 [0.00608, 0.00894] | 15 / 20 |

## What changed

1. The initializer estimates signed task similarities from logistic STL on
   the training partition. It keeps direct neighbors and pairs that share
   a neighbor. The sign and magnitude still come from each pair's cosine.
   It scales retained off-diagonal correlations by 1.85, clips covariance
   eigenvalues below 0.02 and renormalizes the diagonal.
2. For each of three cosine thresholds (0.18, 0.20 and 0.22), a vector
   approximate message passing routine estimates task weights under a
   Gaussian prior with that covariance and a probit observation model.
   It uses 16 updates, noise scale 0.2 and a training-only second moment
   update restricted to the initial covariance support above 0.01.
   We average the estimated means and multiply by 0.45 for the logistic
   solver. This step is specific to the iid Gaussian benchmark. It is a
   heuristic with no guarantee of posterior accuracy on other designs.
3. HTEMTL starts at these weights and takes up to four gradient steps on
   the profiled Eq. (9). Multiplying each gradient on the right by the
   mean positive-definite task covariance defines a descent direction
   after negation. Armijo backtracking enforces decrease. The original
   objective and the analytic solution for the terminal Z and L remain
   unchanged.
4. Two-layer pHTEMTL uses a shallow fit and the existing Eq. (12) solver
   with φ = 1 and a two- or eight-step budget. The schedules are listed
   in [refine.py](../experiments/synthetic/refine.py). These are early-stopped fits. Their proximity
   to the initializer is relevant to interpretation.

## Controls

The same hyperparameters and budgets are used for each selected model
and its controls. The L0 control disables the hidden matrix. The I control
uses the identity preconditioner in the shallow steps while keeping the
same posterior initializer.

| Matched control | ER ↓ | AUC ↑ | Final pair AUC ↑ |
|---|---:|---:|---:|
| HTEMTL, L = 0 | 0.18900 | 0.89753 | 0.91084 |
| pHTEMTL, L = 0 | 0.18928 | 0.89750 | 0.90502 |
| HTEMTL, identity | 0.18843 | 0.89752 | 0.87250 |
| pHTEMTL, identity | 0.18953 | 0.89742 | 0.86652 |

Exact terminal profiling makes the shallow L0 predictor identical.
For pHTEMTL the interval for AUC change from enabling L spans zero
(−0.00021 to 0.00012). The first and last progressive pair AUCs are
0.90679 and 0.90698. Preconditioning improved mean grouping scores
relative to the identity control while prediction scores were similar.
The initializer alone exceeds both final predictors in AUC, by 0.00050
and 0.00057 on average. Claims of independent predictive gains from
hidden transfer or depth would go beyond these measurements.

## Secondary checks

We also ran the frozen candidate on the original ten seeds 0–9. The
[paired records](../results/refine_secondary.csv) reuse the previous
[subspace.csv](../results/subspace.csv) at n = 200. The 100- and 150-example
checks use nested prefixes of each task's training observations and
retrain both pipelines. Validation and test data are unchanged. These
are repeated measurements on earlier problems and should remain separate
from the fresh 20-seed confirmation.

| Training examples per task | Model | v1 ER | v2 ER | v1 AUC | v2 AUC |
|---:|---|---:|---:|---:|---:|
| 100 | HTEMTL | 0.277850 | 0.273950 | 0.798591 | 0.802713 |
| 100 | pHTEMTL | 0.281450 | 0.275700 | 0.793747 | 0.802618 |
| 150 | HTEMTL | 0.233400 | 0.227150 | 0.852920 | 0.859825 |
| 150 | pHTEMTL | 0.235550 | 0.227250 | 0.849956 | 0.858892 |
| 200 | HTEMTL | 0.201850 | 0.196550 | 0.884876 | 0.890573 |
| 200 | pHTEMTL | 0.202850 | 0.197200 | 0.881919 | 0.889924 |

Both methods improve on v1 at each sample size. On seeds 0–9 the
shallow n = 200 AUC rounds to the paper's 0.8906, but the unrounded
estimate is about 0.000027 below the printed reference.

## Timing and reproduction

[Per-trial CPU measurements](../results/refine_time.csv) include data generation,
candidate selection, fitted controls and scoring. With one BLAS thread
per worker, the median over the 20 confirmation seeds was 0.868 s for
v1 and 0.345 s for v2, a 2.51× ratio. Each pipeline ran its own search
and diagnostics. The ratio includes differences in iteration budgets and
candidate counts. An earlier run, before fold reuse and batched ranking,
measured 1.90×. The ratio does not measure a single algebraic operation or
the original MATLAB package. Shared CPU load affects timing.

From the repository root with the dependencies in requirements.txt
installed, run the following.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m unittest -v tests.test_refine
python3 -m experiments.synthetic.refine --jobs 2
python3 -m experiments.synthetic.refine_secondary --jobs 2
python3 -m experiments.synthetic.summarize_refine
```

The first script checks covariance conditioning, task permutation, label
sign equivariance, profiled objective descent and the L0 equivalence.
The experiment scripts overwrite their CSV outputs in the current
directory. The summary script reads the committed files beside it.
Scores were byte-identical across three primary runs on the test host.
