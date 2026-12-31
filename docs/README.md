# HTEMTL experiments

[Home](../README.md) · [Implementation guide](guide.md) · [Earlier results](EXPERIMENTS.md) · [CSV files](../results/)

Run the commands in these notes from the repository root using `python -m`.
Download data only for the studies you want to reproduce. Keep raw files in
`data/` and send new outputs to a separate directory such as `rerun/`.
The package installed by `pip install .` contains only the solver code.
The studies and tests use the source checkout.

## Synthetic tasks and hidden maps

- [Testing hidden maps from the same strong predictor](SPECTRAL_RAY.md)
- [Anchored updates from the stronger posterior](ANCHORED.md)
- [Can a hidden map transfer information outside the current task span?](BILATERAL.md)
- [Faster transfer within the initial task span](ISOMETRIC.md)
- [A faster conditional solver and a test of initialization sensitivity](POLAR.md)
- [Synthetic confirmation with a task covariance warm start](REFINE.md)
- [When can a hidden map help at depth two?](SPECTRAL_PAIR.md)
- [A matched update from a strong joint initialization](SPECTRAL_STEP.md)
- [Can the hidden map help from an independent logistic start?](TASK_UPDATES.md)
- [Recovering the terminal task graph with spectral shrinkage](TRANSPORT.md)

## School regression

- [Training and scoring a single calibrated model](SCHOOL_FIT.md)
- [School validation memory and spectral timings](SCHOOL_PERFORMANCE.md)
- [Student weighting, calibration and matched hidden-map controls](SCHOOL_UPDATE.md)
- [Faster School cross-validation and gradient evaluation](SCHOOL_SPEED.md)
- [School hidden-map control](SCHOOL_ABLATION.md)
- [Centered regression on the School dataset](SCHOOL_CENTERED.md)
- [Training-only cohort effects on School](SCHOOL_COHORTS.md)
- [Partial pooling of school slopes](SCHOOL_CONSENSUS.md)
- [Shrinking local intercepts on School](SCHOOL_OFFSETS.md)
- [Batched School cross-validation](SCHOOL_PATH.md)
- [A one-direction solver for School and a hidden-map control](SCHOOL_RANK_ONE.md)

## Image classification

- [Signed gradients on CIFAR-10](CIFAR_SIGNED.md)
- [Fashion-MNIST with signed gradients and kernel PCA](FASHION.md)
- [Gradients from original Fashion-MNIST pixels](FASHION_EDGES.md)
- [Faster mixed-gradient features for Fashion-MNIST](FASHION_FAST.md)
- [Fashion-MNIST with two gradient scales and a shared origin](FASHION_KERNEL.md)
- [Centering the signed gradient descriptors](FASHION_NORMALIZE.md)
- [Fashion-MNIST with a shared shallow fit](FASHION_RANK.md)
- [Image and attribute prediction](IMAGES.md)

## Matrix solvers

- [Faster classification fits](OPTIMIZATION.md)
- [Faster fitting for tasks with different sample counts](PERFORMANCE.md)
- [One design matrix for fully observed tasks](SHARED.md)
- [Row-space fitting for a shared wide design](SHARED_WIDE.md)
- [Orthogonal reduction for wide feature matrices](WIDE.md)
