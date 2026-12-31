"""Pair repeated row scaling and reusing the centered regression moments."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments.school.school import load_school
from experiments.school.school_centered import WithinSchool
from experiments.school.school_rank_one import fit_rank_one, weighted_tasks


def compare(path, seed):
    tr, te = load_school(path, seed)
    data = WithinSchool(*tr)
    start = data.pooled(.001)[:, 0]
    rows = {}
    for method in ("rebuild", "cached")[::1 if seed % 2 else -1]:
        begin = process_time()
        tasks = data.reweighted(.5) if method == "cached" else weighted_tasks(tr, data, .5)
        prepared = process_time()
        model = fit_rank_one(tasks, start)
        stop = process_time()
        w, b = data.raw_parameters(model.W)
        scores = np.concatenate([a @ v + z for a, v, z in zip(te[0], w.T, b, strict=True)])
        rows[method] = (prepared-begin, stop-begin, model, scores)
    old, new = rows["rebuild"], rows["cached"]
    return dict(seed=seed, rebuild_s=old[0], cached_s=new[0],
                rebuild_with_fit_s=old[1], cached_with_fit_s=new[1],
                original_steps=old[2].nit, cached_steps=new[2].nit,
                objective_gap=abs(old[2].objective-new[2].objective),
                max_abs_prediction_gap=np.max(np.abs(old[3]-new[3])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    compare(args.path, 509)
    with args.o.open("x", newline="") as f:
        for seed in range(510, 522):
            row = compare(args.path, seed)
            if not f.tell():
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
