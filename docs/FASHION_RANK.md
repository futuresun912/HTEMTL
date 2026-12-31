# Fashion-MNIST with a shared shallow fit

This optional study asks if one shallow fit can serve as both HTEMTL and
the starting point for pHTEMTL. Both models use the same regularization.
The [previous partial-whitening study](FASHION.md#partial-whitening-without-pooled-labels)
used separate shallow fits. The [supervised transfer study](FASHION.md#supervised-transfer-results)
uses additional class information and remains a separate comparison.

## Fixed protocol

- Keep the 45 binary tasks, 900 distinct training images, and validation
  and test IDs from [the image protocol](IMAGES.md). A task has 10 training
  images and 100 validation and 100 test images per class. Held-out IDs
  are split globally by class before any reuse across tasks.
- Compute the same per-image signed gradient histograms, horizontal
  reflection pooling, Gaussian kernel with temperature 7 and partial
  whitening by the eigenvalues to power .48. The projection takes
  only training descriptors to estimate its center and axes. It uses
  176 components instead of the earlier 128. The feature fit receives
  no binary labels, pair identities or ten-class targets. The dimension
  differs from the paper. Each task is centered and scaled on its own
  training data.
- Fit STL at four penalties, selecting by validation ER minus AUC. The
  grouped models always start from STL at β = .1, regardless of the
  validation choice. Run 35 optimizer steps at most per grouped stage.
  Both depths use (λ, γ, β) = (.25, .25, .025). Fit the shallow model once.
  Its output is also the starting point for both progressive fits.
  To disable the hidden map, transfer all terminal spectral mass to Z.
  This keeps the initial product identical up to floating-point roundoff.
- Development used the official training file only. Seeds 3981–3984 draw
  training rows from its first 44,000 images and validation rows from
  the remaining 16,000. Exploratory pilots varied KPCA rank (32–448),
  whitening, gradient histograms and spectral shrinkage. These pilots
  were used to narrow the search, without an exhaustive rank grid.
  The [final comparison](../results/fashion_rank_dev.csv) evaluates 12 shared
  penalty triples at the fixed rank. The selected setting maximized
  mean validation macro AUC over both depths and four draws.
  Development scores reflect reuse of those draws for selection.
- The confirmatory protocol was fixed before evaluation. Seeds 0–9
  and 60–69 repeat the two earlier panels. Seeds 100–109 add a third
  panel. All three use the same source files, so images can recur.
  No test scores enter selection. The implementation applies the
  projection to held-out descriptors independently by row.

## Results and limits

[Held-out means](../results/fashion_rank.csv) shown as ER / macro AUC

| Model | Seeds 0–9 | Seeds 60–69 | Seeds 100–109 | All 30 |
|---|---|---|---|---|
| STL | .14360 / .95939 | .13984 / .96170 | .13967 / .96069 | .14104 / .96059 |
| HTEMTL | .03582 / .98956 | .03498 / .99025 | .03627 / .98954 | .03569 / .98979 |
| pHTEMTL | .03407 / .99007 | .03341 / .99062 | .03501 / .98995 | .03416 / .99022 |
| pHTEMTL, L = 0 | .03407 / .99006 | .03338 / .99063 | .03502 / .98995 | .03416 / .99021 |

Both grouped methods clear Table 1's ER references (.0699 and .0710)
in all panels. HTEMTL also clears its .9865 AUC reference. pHTEMTL
clears .9905 only on seeds 60–69 and misses it by .00028 across all 30.

Relative to [the previous 128-component study](../results/fashion_whiten.csv)
on the first 20 splits, HTEMTL improves AUC 20 times and ER 10 times.
For pHTEMTL these counts are 17 and 16. The change includes the rank,
regularization and optimization budget. STL deteriorates in both metrics
on all 20 paired draws. For context, the earlier unwhitened STL achieved
.06124 / .98194 on seeds 0–9. The supervised transfer pipeline remains
stronger for prediction.

A common shallow fit now controls for initialization and penalties
when assessing depth. Relative to this fit, pHTEMTL improves ER in
28 of 30 draws and AUC in 29 of 30. Both comparisons count strict wins.
The deeper model also has an additional optimization stage. Its gains
are shared by the L = 0 control. Enabling the hidden term wins just 12
of 30 ER and 14 of 30 AUC comparisons with this control, with absolute
mean differences below .00001. These data support the progressive
pipeline in this configuration, with little evidence for an independent
contribution from L.

## Timing

[Paired process CPU times](../results/fashion_rank_time.csv) use seeds 0–5,
alternating the two workflows' order with one BLAS thread. Median fitting
time including the STL sweep and the progressive fit and its control fell from
.540 to .473 seconds. Median runtime including feature preparation went
from 1.589 to 1.555 seconds, with four wins in six draws. The two
pipelines are close in total cost on this shared host. Reusing a shallow
fit and reducing the iteration cap offsets some cost of the larger input.

Both timings exclude loading, the common one-time encoding of held-out
images, data splitting and final evaluation. The main accuracy CSV
repeats its own timing measurements on all four model rows for a seed.
Count these columns once per seed.

## Reproduction

Use the standard project environment and the Fashion-MNIST files described
in [IMAGES.md](IMAGES.md). Run from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_fashion_rank
python -m experiments.images.fashion_rank data/fashion --development -o rerun_development.csv
python -m experiments.images.fashion_rank data/fashion -o rerun_rank.csv
python -m experiments.images.fashion_rank_time data/fashion -o rerun_time.csv
```
