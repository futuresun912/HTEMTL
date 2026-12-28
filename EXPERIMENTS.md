# Earlier experiments

[Current results and usage](README.md)

## School and Fashion-MNIST

- [Fashion-MNIST](FASHION_KERNEL.md). Mixed gradient scales and a
  common training origin improve ER on 10/10 draws and AUC on 9/10
  for both models. Without pooled class labels, HTEMTL reaches
  .032311 ER / .990413 AUC and pHTEMTL .031300 / .990989. Both clear
  their reference means. Median split CPU time increases 32%.
  Disabling hidden maps gives essentially the same progressive mean.
  The [batch predictor](FASHION_KERNEL.md#fit-once-and-score-new-images)
  fits directly from training images and binary labels.
- [School](SCHOOL_CENTERED.md). Local intercepts, compression and a
  smaller optimization budget reduce ten-fold selection and refit
  time from 5.208 to 2.675 seconds. Progressive RMSE / MAE improves
  from 10.01499 / 7.93398 to 10.00179 / 7.90331. Errors increase in
  small schools. [Shrinking local means](SCHOOL_OFFSETS.md) reduces
  that gap on 20 further splits with fixed settings.
- [SharedWideTasks](SHARED_WIDE.md) uses one training basis across
  all tasks. At the default tolerance, median training is 3.14×
  faster on Fashion-MNIST and 10.70× on CIFAR-10 in an additional
  wide one-vs-rest test. ER and top-1 accuracy agree on every pair.

## Earlier updates

- [Terminal task groups](TRANSPORT.md). On 24 new synthetic draws,
  the final pHTEMTL task map improves pair AUC from .85577 to .95638.
  A single progressive fit uses .084 s versus .194 s mean CPU time.
  ER / predictive AUC is .19048 / .89469, close to the earlier
  .19033 / .89477. The hidden update gains .00039 AUC over its
  matched ablation. A consistent advantage of depth remains unresolved.
- [Fashion-MNIST](FASHION_EDGES.md). Keep centered gradients for
  predictive quality. On ten new paired draws, progressive ER / AUC
  is .03324 / .990462, just below the .9905 AUC reference before
  rounding. Unfiltered gradients save time but lower mean AUC.
- [SharedTasks](SHARED.md). When tasks share a design, pass dense
  matrices to the Octave wrapper or use the Python class. At equal
  caps, combined shallow and progressive fitting ran 1.51× faster
  on Emotions and 2.18× faster on Yeast with identical ER and AUC.

## Earlier image and synthetic fits

- [Anchored updates](ANCHORED.md) test the hidden map under the stronger
  posterior initialization on 20 new synthetic draws. Progressive ER / AUC
  improves from .19380 / .89386 to .19068 / .89602. The AUC increase
  over a matched L = 0 control is .00033. The interval includes zero
  against a separately tuned control. The last Z recovers groups less
  accurately, even though prediction improves.
- [Shared shallow fitting](FASHION_RANK.md) uses the same penalties at
  both depths and learns the feature map from training images alone.
  On 30 Fashion-MNIST splits progressive fitting improves AUC on 29, but
  setting L = 0 yields nearly the same mean. AUC .99022 is .00028 below
  the published progressive reference. A separate [normalization
  check](FASHION_NORMALIZE.md) on ten additional draws yields .990376
  AUC, with slightly higher ER and CPU cost than its paired baseline.
- [WideTasks](WIDE.md) reduces wide problems to training coordinates and
  returns compact maps. Including preparation, it runs 2.24–13.38 times
  as fast as the previous compact implementation on the four synthetic
  workloads tested. Both wide and compact fits are available from Octave.
