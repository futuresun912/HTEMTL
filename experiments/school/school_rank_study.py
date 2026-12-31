"""Compare full and one-direction pHTEMTL with matched School controls."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments.school.school import fold, load_school
from experiments.school.school_centered import WithinSchool, no_hidden
from experiments.school.school_offsets import offset_adjustment
from experiments.school.school_rank_one import fit_rank_one, first_order, weighted_tasks
from experiments.school.school_sizes import summarize


HP = (1.5, 2., .05)


def errors(data, test, shift, model):
    a, b = data.raw_parameters(model.W)
    return [x @ v + z - y for x, y, v, z in zip(*test, a.T, b+shift, strict=True)]


def develop(path):
    training, _ = load_school(path, 500)
    for i in range(10):
        train, val = fold(training, i)
        data = WithinSchool(*train)
        shift = offset_adjustment(train, data)
        for power in (0., .5, 1.):
            tasks = weighted_tasks(train, data, power)
            model = fit_rank_one(tasks, data.pooled(.001)[:, 0], *HP)
            residual = np.concatenate(errors(data, val, shift, model))
            yield dict(seed=500, fold=i, power=power,
                       val_rmse=np.sqrt(np.mean(residual**2)), val_mae=np.abs(residual).mean())


def compare(path, seed):
    training, test = load_school(path, seed)
    start = process_time()
    data = WithinSchool(*training)
    shift = offset_adjustment(training, data)
    prepare = process_time() - start
    sizes = np.array(list(map(len, training[1])))
    methods = ("standard", "long", "long-L0", "one", "one-L0", "weighted")
    i = seed % len(methods)
    records, fitted = {}, {}
    for method in methods[i:] + methods[:i]:
        t = process_time()
        hidden = not method.endswith("-L0")
        tasks = data.tasks
        rank_one = method in ("one", "one-L0", "weighted")
        if rank_one:
            if method == "weighted":
                tasks = weighted_tasks(training, data)
            model = fit_rank_one(tasks, data.pooled(.001)[:, 0], *HP, hidden=hidden)
        else:
            h = tasks.fit(*HP, init=tasks.stl(beta=.1), max_iter=18, compact=True)
            model = tasks.fit(*HP, depth=2, compact=True, hidden=hidden,
                              init=h if hidden else no_hidden(h),
                              max_iter=18 if method == "standard" else 120)
        elapsed = process_time() - t
        np.testing.assert_allclose(model.W, model.reconstruct(), atol=1.e-10)
        singular = np.linalg.svd(model.W, compute_uv=False)
        records[method] = dict(seed=seed, method=method, prepare_s=prepare,
                               fit_s=elapsed, steps=model.nit, objective=model.objective,
                               top=singular[0], tail=np.linalg.norm(singular[1:]),
                               subgradient=first_order(tasks, model, *HP, hidden=hidden)
                               if rank_one else "")
        fitted[method] = errors(data, test, shift, model)
    ref = np.concatenate(fitted["one"])
    for method in methods:
        delta = np.concatenate(fitted[method])-ref
        for row in summarize(sizes, fitted[method]):
            yield dict(**records[method], max_diff_to_one=np.abs(delta).max(), **row)


def study(path):
    # Discard one warm-up. Rotate through all six orders twice.
    list(compare(path, 509))
    for seed in range(510, 522):
        yield from compare(path, seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--development", action="store_true")
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    fn = develop if args.development else study
    with args.o.open("w", newline="") as stream:
        for i, row in enumerate(fn(args.path)):
            if not i:
                writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
