"""Compare complete classification fits with exact and nearby-size batches."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import expit

from experiments import RESULTS
from htemtl.model import PreparedTasks, _Loss


class _Exact(_Loss):
    """Previous exact-size batches, with the same optimizer and initial fit."""

    def _binary_batches(self, groups, xs, ys):
        self.batches = []
        for n, idx in groups.items():
            a = np.empty((len(idx), n, self.shape[0]))
            for row, i in enumerate(idx):
                np.multiply(xs[i], -ys[i][:, None], out=a[row])
            self.batches.append((np.asarray(idx), a, n))

    def __call__(self, w):
        value, grad = 0., np.empty_like(w)
        for idx, a, n in self.batches:
            z = a @ w[:, idx].T[..., None]
            value += np.logaddexp(0., z).sum() / n
            grad[:, idx] = (a.transpose(0, 2, 1) @ expit(z))[..., 0].T / n
        return value, grad


class _Reference(PreparedTasks):
    def __init__(self, x, y):
        self.loss = _Exact(x, y, False)


def trial(seed, layout, sizes):
    rng = np.random.default_rng(seed)
    x = [rng.normal(size=(n, 24)) for n in rng.permutation(sizes)]
    teacher = rng.normal(size=(24, 3)) @ rng.normal(size=(3, len(x))) / np.sqrt(72.)
    y = [a @ w + rng.normal(size=len(a)) > 0 for a, w in zip(x, teacher.T)]
    query = rng.normal(size=(len(x), 100, 24))
    elapsed = np.empty((2, 5))
    models = [None, None]
    for j in range(-1, 5):
        for i in ((1, 0) if (seed+j) % 2 else (0, 1)):
            start = process_time()
            fold = (_Reference, PreparedTasks)[i](x, y)
            models[i] = fold.fit(depth=2, max_iter=15, compact=True)
            dt = process_time() - start
            if j >= 0:
                elapsed[i, j] = dt
            if i:
                rows = sum(len(idx)*a.shape[1] for idx, a, _, _ in fold.loss._blocks)
                blocks = len(fold.loss._blocks)
            del fold
    old, new = models
    scores = [np.einsum("tnd,dt->tn", query, m.W) for m in models]
    gap = np.max(abs(scores[0] - scores[1]))
    np.testing.assert_allclose(*scores, atol=1.e-7, rtol=1.e-7)
    before, after = np.median(elapsed, axis=1)
    return dict(layout=layout, seed=seed, groups=len(set(sizes)), blocks=blocks,
                rows=sum(sizes), padded_rows=rows, old_s=before, new_s=after,
                speedup=before/after, gap=gap, objective_gap=abs(old.objective-new.objective),
                changed=np.count_nonzero((scores[0] >= 0) != (scores[1] >= 0)),
                old_iterations=old.nit, new_iterations=new.nit)


CASES = dict(uneven=list(range(40, 120)), spread=list(range(1, 160, 2)), equal=[80]*80)


def run(path):
    with path.open("x", newline="") as f:
        for name, sizes in CASES.items():
            for seed in range(14000, 14008):
                row = trial(seed, name, sizes)
                if not f.tell():
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()


def report(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for name in CASES:
        group = [r for r in rows if r["layout"] == name]
        ratios = [float(r["speedup"]) for r in group]
        print(name, f'{np.median(ratios):.2f}x', sum(s > 1 for s in ratios),
              'faster of', len(group), 'max score gap', max(float(r["gap"]) for r in group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", type=Path, help="repeat fits and save a new CSV file")
    args = parser.parse_args()
    if args.o:
        run(args.o)
    report(args.o or RESULTS / "uneven.csv")
