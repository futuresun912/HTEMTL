# Image and attribute prediction

All reported splits use new random draws. Class counts and task sizes follow Section 6.3. The original split identifiers were unavailable. These experiments use training-only PCA and a fixed dimension for each dataset. The retained variance can differ from the paper.

## Reproduce

Use the dependencies in [requirements.txt](../requirements.txt). Keep the raw files in a separate, local data directory.

- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion) uses all four standard gzip files (train and t10k images and labels).
- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) uses `data_batch_1` and `test_batch` from the Python distribution. Both files must pass SHA-256 verification before loading.
- [Animals with Attributes 2](https://cvml.ista.ac.at/AwA2/) uses `AwA2-features.zip` and `AwA2-base.zip` intact. [awa.py](../experiments/images/awa.py) reads the ResNet101 features and obtains the 85 binary targets from the class-attribute table. The experiments measure attribute prediction on new images of known species. They do not evaluate zero-shot transfer to unseen species.

Run the commands from the repository root. Default CSV outputs are written to the working directory. Archived files stay in `results/`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m unittest -v
python3 -m experiments.images.image_experiment fashion data/fashion
python3 -m experiments.images.image_experiment cifar data/cifar-10-batches-py
python3 -m experiments.images.image_experiment awa data/awa
python3 -m experiments.images.descriptors fashion data/fashion
python3 -m experiments.images.descriptors cifar data/cifar-10-batches-py
python3 -m experiments.images.ablation cifar data/cifar-10-batches-py
python3 -m experiments.images.ablation awa data/awa
```

## Protocol

| Dataset | Tasks | Train / validation / test per class and task | PCA dimensions |
|---|---:|---|---:|
| Fashion-MNIST | 45 pairs | 10 / 100 / 100 | 128 |
| CIFAR-10 | 45 pairs | 100 / 400 / 400 | 210 |
| AwA2 | 85 binary attributes | 50 / 100 / 100 | 467 |

- Each trial uses disjoint training, validation and test image IDs across all tasks. An evaluation image may occur in several tasks within the same partition. We draw from the official training files for fitting and split the official test pool into validation and final evaluation partitions. The image results therefore describe the paper's binary tasks, outside the standard 10-class leaderboard protocols.
- The 45 pairs draw disjoint training examples per opponent. Fashion-MNIST resamples 900 training images per trial. CIFAR-10 uses a fixed training pool of 9,000 from the first batch, randomly reassigning them across opponents for every trial. This lets all ten trials reuse one training PCA. Both datasets use per-image mean subtraction and contrast normalization. Fashion-MNIST also divides the principal scores by eigenvalues raised to 0.2.
- AwA2 first permutes all images into 25% / 37.5% / 37.5% pools, then draws balanced tasks from each pool. PCA is fitted on the distinct images used in training. Sharing species across partitions makes this a different problem from species-disjoint evaluation.
- Center each binary task at the midpoint of its two training means, divide by its training root mean square after centering, then add a constant. The [experiment code](../experiments/images/image_experiment.py) sets a 50-step limit. STL searches β in {0.01, 0.1} for Fashion-MNIST and {0.1, 1} otherwise. The two HTEMTL candidates per dataset start from the last STL grid point. Progressive models start from each corresponding fitted shallow model and use φ = 1.
- For each method separately, minimize validation ER minus validation macro AUC. Evaluate once on the test partition after selection. All tables summarize seeds 0–9. The standard deviations are sample deviations. ER pools all task errors and AUC is the mean of the per-task rank-based ROC AUCs. Repeated draws can share images. The deviations describe split variability.

## Results

| Dataset | Model | Table 1 ER / AUC | ER ↓ | AUC ↑ |
|---|---|---|---:|---:|
| [Fashion-MNIST](../results/fashion.csv) | HTEMTL | .0699 / .9865 | .05504 ± .00287 | .97398 ± .00197 |
| | pHTEMTL | .0710 / .9905 | .05532 ± .00360 | .97343 ± .00218 |
| [CIFAR-10](../results/cifar.csv) | HTEMTL | .2284 / .8878 | .23879 ± .00222 | .83228 ± .00183 |
| | pHTEMTL | .2234 / .8880 | .23362 ± .00313 | .83828 ± .00257 |
| [AwA2](../results/awa.csv) | HTEMTL | .1397 / .7436 | .11006 ± .00318 | .94739 ± .00338 |
| | pHTEMTL | .1316 / .7619 | .11962 ± .00465 | .93987 ± .00438 |

The two models exceed both AwA2 means and reduce Fashion-MNIST error. Fashion-MNIST AUC and all four CIFAR-10 numbers miss their targets. The large AwA2 AUC difference warrants caution given the evaluation and sampling details above and the reference AUC implementation discussed in [README](guide.md).

### Optional descriptor extension

[descriptors.py](../experiments/images/descriptors.py) replaces pixels with deterministic gradient histograms and pooled intensities for grayscale images, or gradient histograms, pooled color and hue histograms for RGB. PCA is still trained on the training images. The labels, split IDs, dimensions, tuning grids and training budgets are unchanged. These numbers measure an additional feature transformation.

| Data | Representation | STL ER / AUC | HTEMTL ER / AUC | pHTEMTL ER / AUC |
|---|---|---|---|---|
| Fashion-MNIST | Pixels | .06223 / .97043 | .05504 / .97398 | .05532 / .97343 |
| [Fashion-MNIST](../results/fashion_descriptors.csv) | Descriptors | .04787 / .98013 | .04689 / .98037 | .04717 / .97920 |
| CIFAR-10 | Pixels | .25202 / .81836 | .23879 / .83228 | .23362 / .83828 |
| [CIFAR-10](../results/cifar_descriptors.csv) | Descriptors | .16021 / .90781 | .14442 / .92213 | .14213 / .92409 |

The descriptor extension exceeds the CIFAR-10 paper targets. Its single-task baseline also improves substantially. Fashion-MNIST AUC remains below both targets.

## Matched ablations

The main CSVs include independently tuned L = 0 baselines. For a controlled comparison, [ablation.py](../experiments/images/ablation.py) also fixes (λ, γ, β) to (.3, .2, .1) for CIFAR-10 and (.1, .1, .1) for AwA2. These settings were the repeated validation choices for the full model. We use the same shallow predictor and redistribute its terminal spectral mass to Z for the L = 0 start. The two shallow rows are equal by construction, as predicted by the analytical solution. Each deeper model starts from that shallow solution. All depths are reported. Test results do not select a depth.

| Dataset | Depth | Full ER / AUC | L = 0 ER / AUC | Lower ER with L |
|---|---:|---|---|---:|
| [CIFAR-10](../results/cifar_ablation.csv) | 1 | .23879 / .83228 | .23879 / .83228 | 0/10 |
| | 2 | .23362 / .83828 | .23632 / .83451 | 10/10 |
| | 3 | .23400 / .83751 | .23625 / .83459 | 10/10 |
| | 4 | .23453 / .83709 | .23599 / .83461 | 9/10 |
| [AwA2](../results/awa_ablation.csv) | 1 | .11006 / .94739 | .11006 / .94739 | 0/10 |
| | 2 | .11962 / .93987 | .12270 / .93755 | 10/10 |
| | 3 | .12231 / .93804 | .12255 / .93792 | 7/10 |
| | 4 | .12365 / .93697 | .12403 / .93689 | 7/10 |

With two layers, enabling L reduces average error by 0.269 and 0.308 percentage points on CIFAR-10 and AwA2 respectively. The effects are small but have the same direction across the ten splits. Depth two improves on depth one for CIFAR-10. AwA2 favors the shallow model, and its STL baseline (.11403 ER / .94427 AUC) also outperforms the two-layer model. The evidence supports a benefit from the hidden term in these matched two-layer fits, without establishing that extra depth helps in general.
