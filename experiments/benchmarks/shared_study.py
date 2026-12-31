"""Compare aligned and per-task solvers on two public multi-label datasets."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat

from htemtl.model import PreparedTasks, SharedTasks, metrics


def inputs(x, y):
    return [x] * y.shape[1], list(y.T)


def measure(x, y, seed):
    train, test = np.split(np.random.default_rng(seed).permutation(len(x)), [4*len(x)//5])
    sd = x[train].std(axis=0)
    sd[sd == 0] = 1.
    features = np.column_stack(((x - x[train].mean(axis=0)) / sd, np.ones(len(x))))
    a, b = features[train], y[train]
    evaluation = inputs(features[test], y[test])
    separate = inputs(a, b)
    methods = ("separate", "shared")
    if seed % 2:
        methods = methods[::-1]
    records, predictions = {}, {}
    for method in methods:
        start = process_time()
        fit = PreparedTasks(*separate) if method == "separate" else SharedTasks(a, b)
        prep = process_time() - start
        size = (a.size * b.shape[1] if method == "separate" else a.size + b.size) * 8
        shallow = fit.fit(max_iter=40, compact=True)
        progressive = fit.fit(max_iter=40, depth=2, init=shallow, compact=True)
        elapsed = process_time() - start
        for depth, model in enumerate((shallow, progressive), 1):
            er, auc = metrics(*evaluation, model.W)
            predictions[method, depth] = features[test] @ model.W
            records[method, depth] = dict(seed=seed, method=method, depth=depth,
                                          stored_loss_bytes=size, prep_cpu_s=prep,
                                          both_depths_cpu_s=elapsed, er=er, auc=auc,
                                          objective=model.objective, steps=model.nit,
                                          converged=int(model.converged))
    for (method, depth), fields in records.items():
        delta = predictions["shared", depth] - predictions["separate", depth]
        yield dict(**fields, max_score_diff=np.max(np.abs(delta)))


def study(folder):
    for name in ("emotions", "yeast"):
        raw = loadmat(folder / (name + ".mat"))
        x, y = raw["data"], raw["target"].T
        list(measure(x, y, 3199))
        for seed in range(3200, 3210):
            for row in measure(x, y, seed):
                yield dict(dataset=name, **row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("w", newline="") as out:
        for i, row in enumerate(study(args.folder)):
            if i == 0:
                writer = csv.DictWriter(out, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            out.flush()
