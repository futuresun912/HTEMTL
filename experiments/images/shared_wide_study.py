"""Compare compact full-space and row-space fits on one-vs-rest image tasks."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from htemtl.model import SharedTasks, metrics
from experiments.images.image_experiment import load_images
from htemtl.wide import SharedWideTasks


def examples(pool, count, rng):
    pixels, labels = pool
    idx = np.concatenate([rng.choice(np.flatnonzero(labels == i), count, replace=False)
                          for i in range(10)])
    # Per-image normalization, with an explicit constant as the last column.
    x = pixels[idx].astype(float)
    x -= x.mean(axis=1, keepdims=True)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.)
    return np.column_stack((x, np.ones(len(x)))), labels[idx, None] == np.arange(10)


def compare(pools, seed, gtol):
    rng = np.random.default_rng(seed)
    x, y = examples(pools[0], 15, rng)
    test, target = examples(pools[1], 100, rng)
    models = {}
    for mode in (("full", "row") if seed % 2 else ("row", "full")):
        start = process_time()
        if mode == "full":
            method = SharedTasks(x, y, gtol=gtol)
            options = dict(compact=True)
        else:
            method = SharedWideTasks(x, y, gtol=gtol)
            options = {}
        prep = process_time() - start
        model = method.fit(.03, .003, .01, depth=2, max_iter=15, **options)
        total = process_time() - start
        scores = test @ model.W
        er, auc = metrics([test]*10, list(target.T), model.W)
        acc = np.mean(np.argmax(scores, axis=1) == np.argmax(target, axis=1))
        row = dict(seed=seed, mode=mode, rows=len(x), features=x.shape[1],
                   prep_cpu_s=prep, train_cpu_s=total, objective=model.objective,
                   last_steps=model.nit, converged=int(model.converged),
                   er=er, auc=auc, top1=acc)
        models[mode] = row, scores
    delta = np.abs(models["row"][1] - models["full"][1])
    for row, _ in models.values():
        yield dict(**row, max_abs_score_delta=delta.max())


def study(folder, gtol):
    for dataset in ("fashion", "cifar"):
        pools = load_images(folder, dataset)
        list(compare(pools, 8699, gtol))
        for seed in range(8700, 8710):
            for result in compare(pools, seed, gtol):
                yield dict(dataset=dataset, **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="directory with Fashion IDX and CIFAR-10 files")
    p.add_argument("-o", type=Path, required=True)
    p.add_argument("--gtol", type=float, default=1.e-6)
    args = p.parse_args()
    with args.o.open("w", newline="") as f:
        for i, row in enumerate(study(args.folder, args.gtol)):
            if i == 0:
                out = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                out.writeheader()
            out.writerow(row)
            f.flush()
