# HTEMTL

[Grouped Multi-Task Learning with Hidden Tasks Enhancement](https://doi.org/10.3233/FAIA230392) · ECAI 2023

Fit related classification or regression tasks with a shared feature space.
This independent NumPy/SciPy implementation supports HTEMTL (`depth=1`)
and progressive HTEMTL (`depth=2` or higher).

## Quick start

From the repository root, use Python 3.10 or later and run
`python -m pip install -r requirements.txt`.

```python
from htemtl import fit, metrics
from experiments.synthetic.synthetic import synthetic

train, validation, test, _ = synthetic(seed=0)
model = fit(*train, depth=2, hidden=True, max_iter=20)
print(metrics(*validation, model.W))  # error rate and macro AUC
```

For your own data, pass one design matrix and one target vector per task.
Use `hidden=False` for the observed-only control. For regression, set
`regression=True` in both calls.

## Experiments

| Question | Start here |
| --- | --- |
| How do I train one School predictor? | [Fit and predict](docs/SCHOOL_FIT.md) · [Calibration and controls](docs/SCHOOL_UPDATE.md) |
| When do hidden tasks help? | [Synthetic comparisons](docs/SPECTRAL_RAY.md) · [School ablation](docs/SCHOOL_ABLATION.md) |
| How do I reproduce the image experiments? | [Data and protocols](docs/IMAGES.md) · [CIFAR-10](docs/CIFAR_SIGNED.md) · [Fashion-MNIST](docs/FASHION_FAST.md) |
| What affects training time? | [Classification](docs/OPTIMIZATION.md) · [Unequal task sizes](docs/PERFORMANCE.md) · [School validation](docs/SCHOOL_PERFORMANCE.md) |

On School, selecting and refitting just HTEMTL or pHTEMTL was 3.98× or
1.87× faster at the paired median than selecting all five models and
refitting the requested one. The full comparison showed no consistent
speedup. [See all runs](docs/SCHOOL_FIT.md) and the [implementation guide](docs/guide.md).

## Repository layout

| Location | Contents |
| --- | --- |
| [htemtl/](htemtl/) | Model API and numerical solvers |
| [experiments/](experiments/) | Dataset preparation, comparisons and benchmarks |
| [results/](results/) | Archived measurements in CSV format |
| [docs/](docs/README.md) | Methods, results and reproduction instructions |
| [matlab/](matlab/) | MATLAB and GNU Octave interface |
| [tests/](tests/) | Numerical and regression tests |

Run `python -m unittest discover -s tests` from the repository root.
For MATLAB or Octave run `addpath(fullfile(pwd, 'matlab')); test_bridge`.
To use the core package outside the checkout, run `python -m pip install .`.

## Citation

```bibtex
@inproceedings{jin2023grouped,
  author    = {Jiachun Jin and Jiankun Wang and Lu Sun and Jie Zheng and Mineichi Kudo},
  title     = {Grouped Multi-Task Learning with Hidden Tasks Enhancement},
  booktitle = {ECAI 2023, 26th European Conference on Artificial Intelligence},
  series    = {Frontiers in Artificial Intelligence and Applications},
  volume    = {372},
  pages     = {1164--1171},
  publisher = {IOS Press},
  year      = {2023},
  doi       = {10.3233/FAIA230392}
}
```
