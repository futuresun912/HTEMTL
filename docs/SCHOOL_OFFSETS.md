# Shrinking local intercepts on School

The [centered study](SCHOOL_CENTERED.md) reduced overall errors but
increased progressive RMSE for schools with at most 50 training students.
This follow-up asks whether partial pooling of the noisy school averages
can help. It is an optional change to prediction. The HTEMTL objective,
slopes and maps are unchanged.

## Training-only correction

Estimate a common ridge slope b on the training rows after centering
within schools (penalty .001). Set rᵢⱼ = yᵢⱼ − xᵢⱼᵀb and let aᵢ be
the mean residual of school i. For K schools with training sizes nᵢ,
estimate the noise and between-school variance by moments.

```math
s^2=\frac{\sum_{ij}(r_{ij}-a_i)^2}{\sum_i n_i-K},\qquad
v_i=\frac{s^2}{n_i},\qquad
\tau^2=\max\{0,\mathrm{Var}_{K-1}(a)-\bar v\}.
```

Take the weighted mean c of the aᵢ with weights 1/(τ² + vᵢ). Shift
school i's local intercept by (c − aᵢ)vᵢ/(τ² + vᵢ). Zero within-school
variance leaves offsets unchanged. Small samples receive more shrinkage
when τ² is positive. This is a plug-in estimate. It assumes a common
noise variance and ignores uncertainty in the common slope. Use aligned
training lists in the same school order as the fitted model.

```python
from experiments.school.school_offsets import offset_adjustment

# Continue the training example in SCHOOL_CENTERED.md.
shift = offset_adjustment(training, fold)
pred = [x @ a + b for x, a, b in zip(X_test, slopes.T, offsets + shift)]
```

## Results on 20 additional permutations

Use the same School data and per-school 75% training fraction as before.
Seeds 340–359 differ from those in the centered study, though students
can recur. To keep the comparison inexpensive, use fixed settings
from the most frequent inner-validation choices on seeds 310–319.
The previous method uses (λ, γ, β) of (1, 1, .1) for HTEMTL and
(.3, .5, .05) for pHTEMTL. The local and corrected methods use
(1.5, 2, .05). These follow-up results describe repeated splits of
the same population. They should be read separately from ten-fold
selection on each draw.

Each entry is the mean of the student-pooled RMSE / MAE per split
in exam points. Wins compare shrinkage to the local intercept.

| Model | Previous | Local | Shrunk | RMSE / MAE wins |
|---|---|---|---|---|
| HTEMTL | 10.10975 / 7.99419 | 10.09877 / 7.96390 | 10.08982 / 7.96355 | 17 / 11 |
| pHTEMTL | 10.11036 / 7.99726 | 10.10149 / 7.96858 | 10.09260 / 7.96660 | 18 / 12 |
| pHTEMTL, L = 0 | — | 10.10151 / 7.96830 | 10.09263 / 7.96632 | 18 / 12 |
| Pooled ridge | — | 10.11716 / 7.97301 | 10.10759 / 7.96710 | 17 / 15 |

For small schools (≤50 training pupils), HTEMTL RMSE changes from
10.20514 to 10.18036, below the previous 10.19971. Progressive RMSE
changes from 10.22504 to 10.20120, still above the previous 10.18712.
Pooled ridge with shrinkage reaches 10.15321 in this subgroup.
For medium schools (51–100) MAE increases by .00635 and .00550 for
the two grouped models. A single correction therefore does not help
every subgroup or metric. The hidden-map control remains competitive.

The median cost of the adjustment was 8.51 ms per split with one BLAS
thread, including the common slope. Compute it once and reuse across
models. The [800 aggregate records](../results/school_offsets.csv) repeat the
cost for each shrunk model and size bin. No pupil records are included.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest tests.test_school_offsets
python -m experiments.school.school_offsets data/school.mat -o rerun_offsets.csv
```
