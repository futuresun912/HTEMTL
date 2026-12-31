# Fitting binary tasks with different sample counts

[Solver](../htemtl/model.py) · [Tests](../tests/test_uneven.py) ·
[Benchmark](../experiments/benchmarks/uneven.py) · [Measurements](../results/uneven.csv)

The default classification solver now groups small tasks of nearby lengths
for the logistic loss and gradient. This reduces Python calls when many
tasks have distinct sample counts. The same code runs for ordinary fits,
independent logistic starts and compact progressive fits. No new settings
are required.

## Computation and limits

For each task, store the signed rows $-y_i x_i$ with $y_i$ in $\{-1,1\}$.
Combine neighboring lengths only if the longest has at most 9/8 as many
rows as the shortest and the combined block has at most 65,536 feature
entries. A group of equal lengths can exceed that limit without padding.
Write each signed row once, fill spare rows with zeros and set their
signed margins to negative infinity before evaluating the logistic loss.
Both the loss and derivative vanish at those margins. Each task retains
its original denominator and its original position in the output.

The extra signed rows cost at most 12.5% per task. Mixed blocks also
store row masks and counts. Curvature and line-search calculations see
unpadded views of the same storage. The optimizer and stopping criteria
are unchanged. Different floating-point reductions may change individual
steps, particularly near convergence.

## Complete fits

Each layout uses eight simulation seeds (14000–14007), 80 tasks with
24 features and a shared rank-three teacher. Compare the previous
equal-length batching with the current implementation on the same
training data. Both fit depth-two pHTEMTL with hidden tasks, compact maps
and at most 15 iterations per stage. Timings include preparation, the
logistic start, both fitting stages and final map assembly. Generation
and evaluation are outside the timer.

| Training rows per task | Blocks before → after | Extra signed rows | CPU ms before → after | Paired speedup | Faster seeds |
|---|---:|---:|---:|---:|---:|
| 40 to 119 | 80 → 9 | 338 / 6,360 | 90.23 → 52.77 | 1.75× | 8/8 |
| Odd counts from 1 to 159 | 80 → 24 | 332 / 6,400 | 95.72 → 71.80 | 1.39× | 8/8 |
| 80 for every task | 1 → 1 | 0 / 6,400 | 48.96 → 46.85 | 1.01× | 5/8 |

After a discarded warm-up, alternate execution order for five paired
repetitions. Use the median process CPU time for each method and seed.
The table gives the median of those times and the median of within-seed
ratios. Equal lengths show no consistent benefit.

On 100 fresh query rows per task, the maximum absolute score difference
was 4.48 × 10⁻¹¹. None of the 192,000 threshold decisions changed. The
largest training objective gap was 5.83 × 10⁻¹³. All final stages reached
the iteration cap. These checks establish numerical agreement for the
measured runs. They provide no evidence of improved prediction accuracy.

## Reproduce

From the repository root, run the tests, summarize the archived results
or use the final command to repeat the fits in a new CSV.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest tests.test_uneven
python -m experiments.benchmarks.uneven
python -m experiments.benchmarks.uneven -o repeat_uneven.csv
```
