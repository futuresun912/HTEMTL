"""Independent comparison of shared and size-specific cohort penalties."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments.school.school import load_school
from experiments.school.school_cohorts import fit_school_cohorts
from experiments.school.school_consensus_study import errors
from experiments.school.school_path import select_path
from experiments.school.school_size_path import select_size_path, fit_size_path
from experiments.school.school_sizes import summarize


def compare(path, seed):
    train, test = load_school(path, seed)
    n = np.asarray(list(map(len, train[1])))
    fits = {}
    order = ('shared', 'size')
    for key in order[::-1] if seed % 2 else order:
        t0 = process_time()
        if key == 'shared':
            (eta, common), _ = select_path(train)
            alphas = (common,)*3
            t1 = process_time()
            m, a, b = fit_school_cohorts(*train, eta=eta, alpha=common)
        else:
            (eta, alphas), _ = select_size_path(train)
            t1 = process_time()
            m, a, b = fit_size_path(*train, eta=eta, alphas=alphas)
        total = process_time()-t0
        if not m.converged:
            raise ArithmeticError("Unconverged final fit")
        fits[key] = eta, alphas, t1-t0, total, a, b
    if fits['shared'][0] != fits['size'][0]:
        raise ArithmeticError("Mismatched slope penalty")
    for key in order:
        eta, alpha, cv, total, a, b = fits[key]
        for row in summarize(n, errors(test, a, b)):
            yield dict(seed=seed, model=key, eta=eta, small_alpha=alpha[0],
                       medium_alpha=alpha[1], large_alpha=alpha[2],
                       cv_s=cv, total_s=total, **row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('-o', type=Path, required=True)
    args = parser.parse_args()
    list(compare(args.path, 679))  # discarded warm-up
    with args.o.open('w', newline='') as f:
        for seed in range(680, 700):
            for row in compare(args.path, seed):
                if not f.tell():
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
