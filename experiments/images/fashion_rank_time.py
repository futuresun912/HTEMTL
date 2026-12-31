"""Alternate paired full-pipeline CPU timings with a common held-out encoder."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments.images.fashion_features import encode
from experiments.images.fashion_rank import RANK, embedding, fit_all
from experiments.images.fashion_whiten import models
from experiments.images.image_experiment import load_images, pairs, tasks


def study(folder, seeds=range(6)):
    (x, y), (z, w) = load_images(folder, 'fashion')
    held = encode(z)
    for i, seed in enumerate(seeds):
        tr, va, te = pairs(y, w, 10, 100, np.random.default_rng(seed))
        jobs = [(128, models), (RANK, fit_all)]
        if i % 2:
            jobs.reverse()
        for order, (rank, solver) in enumerate(jobs):
            tic = process_time()
            a, b = embedding(encode(x[tr.ravel()]), held, rank=rank)
            train, valid, _ = tasks([a.reshape(*tr.shape, -1), b[va], b[te]])
            split = process_time()
            list(solver(train, valid))
            end = process_time()
            yield seed, order, rank, split-tic, end-split, end-tic


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('-o', type=Path, default=Path('fashion_rank_time.csv'))
    args = parser.parse_args()
    with args.o.open('w', newline='') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['seed', 'order', 'rank', 'feature_cpu_s', 'all_models_cpu_s', 'total_cpu_s'])
        writer.writerows(study(args.folder))
