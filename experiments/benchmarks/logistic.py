"""Compare complete classification fits using the previous and current kernels."""
import argparse
import csv
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.special import expit

from experiments import RESULTS
from htemtl import model

SEEDS = range(15000, 15008)
CASES = ("shared", "separate", "uneven", "small")


def _reference(z, axis=None, *, gradient=True):
    """The original logaddexp and expit computation on signed margins."""
    value = np.logaddexp(0., z).sum(axis=axis)
    if gradient:
        expit(z, out=z)
    return value


def _problem(seed, layout):
    rng = np.random.default_rng(seed)
    d = 24
    sizes = {"shared": [1536]*24, "separate": [1024]*16,
             "uneven": np.arange(128, 168), "small": [24]*8}[layout]
    teacher = rng.normal(size=(d, 3)) @ rng.normal(size=(3, len(sizes))) / np.sqrt(3*d)
    query = rng.normal(size=(256, d))
    if layout == "shared":
        x = rng.normal(size=(sizes[0], d))
        y = x @ teacher + rng.normal(size=(len(x), len(sizes))) > 0
        return model.SharedTasks, x, y, query
    x = [rng.normal(size=(n, d)) for n in rng.permutation(sizes)]
    y = [a @ w + rng.normal(size=len(a)) > 0 for a, w in zip(x, teacher.T)]
    return model.PreparedTasks, x, y, query


def trial(seed, layout):
    prepare, x, y, query = _problem(seed, layout)
    times = np.empty((2, 5))
    fitted = [None, None]
    kernels = (_reference, model._logistic)
    for j in range(-1, times.shape[1]):
        for i in ((1, 0) if (seed+j) % 2 else (0, 1)):
            with patch.object(model, "_logistic", kernels[i]):
                start = process_time()
                fitted[i] = prepare(x, y).fit(depth=2, max_iter=15, compact=True)
                elapsed = process_time() - start
            if j >= 0:
                times[i, j] = elapsed
    a, b = [query @ m.W for m in fitted]
    np.testing.assert_allclose(a, b, atol=1.e-7, rtol=1.e-7)
    old, new = np.median(times, axis=1)
    return dict(seed=seed, layout=layout, old_s=old, new_s=new, speedup=old/new,
                predictions=a.size, max_gap=np.max(abs(a-b)),
                changes=np.count_nonzero((a >= 0) != (b >= 0)),
                objective_gap=abs(fitted[0].objective-fitted[1].objective),
                old_iterations=fitted[0].nit, new_iterations=fitted[1].nit)


def run(path):
    with path.open("x", newline="") as f:
        for case in CASES:
            for seed in SEEDS:
                row = trial(seed, case)
                if not f.tell():
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()


def report(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for case in CASES:
        group = [r for r in rows if r["layout"] == case]
        if sorted(int(r["seed"]) for r in group) != list(SEEDS):
            raise ValueError(f"Missing or duplicate seeds for {case}")
        old, new, ratio = [np.median([float(r[k]) for r in group])
                           for k in ("old_s", "new_s", "speedup")]
        wins = sum(float(r["speedup"]) > 1 for r in group)
        print(case, f"{old*1000:.2f} to {new*1000:.2f} ms, {ratio:.2f}x,",
              f"{wins}/{len(group)} faster")
    print(sum(int(r["changes"]) for r in rows), "changed decisions out of",
          sum(int(r["predictions"]) for r in rows))
    for key in ("max_gap", "objective_gap"):
        print(key, max(float(r[key]) for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", type=Path, help="run all fits and create a new CSV")
    args = parser.parse_args()
    if args.o:
        run(args.o)
    report(args.o or RESULTS / "logistic.csv")
