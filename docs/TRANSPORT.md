# Recovering the terminal task graph with spectral shrinkage

A training-derived graph and a validation-calibrated shrinkage threshold
improve recovery of the planted groups through the **actual terminal Z**.
The optional solver targets the Gaussian [synthetic design](../experiments/synthetic/synthetic.py)
in Section 6.2. On 24 new problems, pHTEMTL reaches **.95638** pair AUC
on that map, up from **.85577** with [anchored updates](ANCHORED.md).
Mean prediction changes little. The new solver uses two approximate
posterior calculations instead of four and avoids dense per-task Hessians.

## Confirmation

The [per-problem scores](../results/transport_scores.csv) use seeds 200–223 with the
unchanged 200 / 100 / 100 train, validation and test samples per task.
v2 uses the validation split in each draw as before. Both later solvers
have frozen schedules. ER pools classification errors and AUC averages
task ROC areas on test examples. The last three columns are AUCs for
ranking pairs from the same group above other pairs. Scores are the
symmetrized absolute coefficients of the model's maps or absolute
predictor cosines. Each problem contributes 190 distinct unordered
off-diagonal pairs. Planted labels enter only the final diagnostics.

| Method | ER ↓ | AUC ↑ | First Z | Terminal Z | Cosine of W |
|---|---:|---:|---:|---:|---:|
| Start | .192000 | .892454 | — | — | .904308 |
| Alternate posterior | .190375 | .894542 | — | — | .924544 |
| Direct proposal | .190604 | .894699 | — | — | .953982 |
| v2 HTEMTL | .191333 | .892847 | .917185 | .917185 | .905897 |
| v2 pHTEMTL | .190813 | .892543 | .903278 | .907664 | .903803 |
| v4 HTEMTL | .190292 | .894769 | .857273 | .857273 | .934175 |
| v4 pHTEMTL | .190333 | .894768 | .707863 | .855766 | .934073 |
| HTEMTL | .190604 | .894718 | .957351 | .957351 | .953880 |
| pHTEMTL | .190479 | .894688 | .684905 | .956383 | .953286 |
| pHTEMTL, matched L = 0 | .190583 | .894297 | .684905 | .957467 | .953607 |
| pHTEMTL, separately tuned L = 0 | .190583 | .894297 | .684905 | .957467 | .953607 |
| pHTEMTL, small γ/λ | .190479 | .894685 | .684905 | .915084 | .953286 |

Both new fits have lower mean ER and higher mean AUC than their
respective Table 1 references (.20760 / .89060 and .20420 / .88680).
The initializer also clears these values. Different draws and the new
optimizer limit this comparison. Figure 2 in the paper presents averaged
matrices. The quantitative pair metric here averages per-draw AUCs.

### Which differences are supported?

Positive numbers favor the new pHTEMTL. Brackets give descriptive 95%
percentile bootstrap intervals from resampling whole paired problems
20,000 times with RNG seed 2700. There is no multiplicity adjustment.

| Comparator | ER reduction | AUC gain | Terminal Z pair AUC gain |
|---|---:|---:|---:|
| v2 pHTEMTL | .00033 [−.00156, .00238] | .00215 [.00101, .00328] | .04872 [.02346, .07503] |
| v4 pHTEMTL | −.00015 [−.00127, .00102] | −.00008 [−.00056, .00042] | .10062 [.08109, .12075] |
| L = 0, both schedules | .00010 [−.00092, .00113] | .00039 [.00010, .00067] | −.00108 [−.00358, .00113] |
| Small γ/λ | .00000 [.00000, .00000] | .000003 [.000000, .000008] | .04130 [.02420, .05985] |
| New HTEMTL | .00013 [−.00017, .00042] | −.00003 [−.00016, .00008] | −.00097 [−.00285, .00083] |
| Direct proposal | .00013 [−.00017, .00040] | −.00001 [−.00015, .00011] | — |

The new first map performs worse than v4's. Inside pHTEMTL the second
map gains .27148 [.22598, .31842] in pair AUC and wins in all 24 draws.
Its first map is a change of basis
for the proposed update, while its terminal map is the conditional
optimum for a reconstruction penalty. The shallow model also achieves
strong grouping. The L = 0 comparison supports a small predictive AUC
gain under this particular update, with inconclusive differences in ER
and grouping. Better recovery of the task graph does not consistently
yield better predictions. The direct proposal accounts for most
predictive performance and there is little evidence of a depth advantage.

## What the solver changes

1. Fit independent logistic ridge models on the training set. The start
   W uses one [posterior](../experiments/synthetic/refine.py) with two-hop affinity threshold .20.
   For the alternate posterior A, estimate the [v4 mask](../experiments/synthetic/anchored.py) M
   by averaging three training-only co-membership matrices. Use v4's
   stabilized covariance from 1.9 times the masked ridge cosines. Both
   posterior means are scaled by .45. No group count is supplied.
2. Set G = AᵀA and H = G ⊙ M. Each co-membership matrix is positive
   semidefinite with unit diagonal, so H is a valid Gram with unchanged
   column energies. The nearest predictor to A in Frobenius norm with
   Gram H is A times the positive symmetric matrix
   G⁻¹ᐟ² (G¹ᐟ² H G¹ᐟ²)¹ᐟ² G⁻¹ᐟ². The implementation uses task-sized
   eigendecompositions and thin SVD. Move .8 of the way to that predictor
   for the direct proposal. This reduces residual cross-group inner
   products without directly altering any reported Z.
3. Let T be the proposal scaled by 1.25. For the progressive model the
   candidate maps are Z₁ = W⁺T and L₁ = (T − WZ₁)W⁺. Full column rank
   gives WZ₁ + L₁W = T. Disabling L removes the out-of-span component
   and moves all terminal mass to Z. Store L as two thin factors and
   use QR to evaluate the nuclear norm in task dimensions. Start at
   (I, 0), backtrack the move toward the candidate and then backtrack
   a gradient step on W₁. The shallow fit moves directly toward T
   before taking its gradient step.
4. Require decrease of the profiled Eq. (9) or (12) at each step.
   Use λ = .00005, β = .00015, γ = .0014 and φ = 1 throughout. The
   terminal shrinkage on a squared singular value s² is
   max(0, 1 − (γ/λ)/s²), zero for s = 0. Split the retained coefficient
   equally between the Z and L singular directions when hidden tasks
   are active. The small-ratio control repeats both steps with γ/λ = .08
   throughout. The reported maps come from the returned models.
   This early-stopped procedure makes no convergence claim.

### Validation choices

The [development records](../results/transport_dev.csv) give the final grids for
seeds 2700–2715. Preliminary comparisons of posterior starts, masks,
covariance scales and transport fractions used subsets of the same
development draws. All choices used training or validation observations.

For the shrinkage grid, use a fixed half-transport proposal scaled by
1.25. Estimate signed transfer hᵢⱼ by averaging validation labels for
task i times the predictions from the unit-length column j. For isotropic
Gaussian inputs the expected score reflects alignment with task i.
Score each candidate terminal Z by the inner product of its strict
upper triangle with that of (h + hᵀ)/2, divided by the norm of the
former. This uses validation labels without planted group information.
The largest mean alignment is 2.31464 at γ/λ = 28. It is 1.47791
at .08. Alignment is a signed transfer score, with no AUC interpretation.

With this ratio fixed, choose transport fraction and step size by
minimizing validation mean ER minus AUC separately for pHTEMTL and
L = 0. Both select (.8, .2) from {0, .5, .8, 1} × {.2, 2}. The two
control rows coincide and count as a single comparison. HTEMTL uses
the full progressive schedule. Training on confirmation draws uses no
validation observations in the new solver.

## Efficiency and reproduction

On the same 24 problems, a [single progressive fit](../results/transport_fit_time.csv)
takes **.08394 s** mean process CPU time versus **.19386 s** for v4,
a **2.31×** ratio of means. Both timings include training from raw arrays
through model assembly. The execution order alternates across seeds.
The [complete comparison suites](../results/transport_time.csv) take .17458 s
for this version, .34649 s for v4 and .34833 s for v2. The suites
have different control counts and selection costs. These single-thread
measurements exclude data generation, test diagnostics and file I/O.
Absolute times depend on the machine and BLAS library.

Run from the repository root with the repository's Python requirements.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest tests.test_transport
python -m experiments.synthetic.transport --develop
python -m experiments.synthetic.transport
python -m experiments.synthetic.transport --time-fits
python -m experiments.synthetic.transport --summary
```

Only the summary command is needed to analyze the included CSVs.
The three preceding commands write new CSVs to the working directory. Add `--folder .` to the summary command to inspect these files. For a single fit use
`model, trace = transport.fit((x, y))`, with a tasks × samples × features
array x and signed labels y. The solver assumes Gaussian covariates,
balanced sample counts, and numerically independent predictor columns.
Use `deep=False` for HTEMTL or `hidden=False` to disable hidden maps.
`model.Z[-1]` is the task map. Multiply feature maps directly via
`model.L[i] @ weights` or use `.dense()` for small examples. The
general [solver](../htemtl/model.py) remains available for other designs.
