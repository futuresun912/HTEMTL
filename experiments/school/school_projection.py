"""Matched-cost audit of training-subspace reduction on School development folds."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments.school.school import fold, load_school
from experiments.school.school_centered import WithinSchool, candidates, scores


def compare(training, validation, order):
    outputs = {}
    for compress in ((True, False) if order % 2 else (False, True)):
        t = process_time()
        data = WithinSchool(*training, compress=compress)
        fits = {(m, hp): w for m, hp, w in candidates(data, controls=False)}
        elapsed = process_time() - t
        outputs[compress] = data, fits, elapsed
    dense, first, base = outputs[False]
    reduced, second, new = outputs[True]
    for (model, hp), w in first.items():
        a = dense.raw_parameters(w)
        b = reduced.raw_parameters(second[model, hp])
        delta = max(np.max(np.abs(x @ (u-v) + p-q))
                    for x, u, v, p, q in zip(validation[0], a[0].T, b[0].T, a[1], b[1]))
        yield dict(fold=order, model=model, lam=hp[0], gamma=hp[1], beta=hp[2],
                   full_dim=dense.tasks.loss.shape[0], compressed_dim=reduced.tasks.loss.shape[0],
                   full_cpu_s=base, compressed_cpu_s=new,
                   full_val_rmse=scores(dense, validation, w)[0],
                   compressed_val_rmse=scores(reduced, validation, second[model, hp])[0],
                   max_abs_score_change=delta)


def study(path):
    training, _ = load_school(path, 300)
    list(compare(*fold(training, 0), 0))
    for i in range(10):
        yield from compare(*fold(training, i), i)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    with args.o.open("w", newline="") as stream:
        for i, row in enumerate(study(args.path)):
            if not i:
                writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
