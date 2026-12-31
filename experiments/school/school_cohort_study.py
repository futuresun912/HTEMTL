"""Nested comparison of School consensus and constrained cohort correction."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments.school.school import load_school
from experiments.school.school_cohorts import (PENALTIES, _folds, _score, _sums,
                            fit_school_cohorts, select_cohorts)
from experiments.school.school_consensus import fit_school_consensus
from experiments.school.school_consensus_study import GRID, errors, select_eta
from experiments.school.school_sizes import summarize


def compare(path, seed):
    train, test = load_school(path, seed)
    sizes = np.array(list(map(len, train[1])))
    fits = {}
    order = ('consensus', 'cohorts')
    for name in order[::-1] if seed % 2 else order:
        t0 = process_time()
        if name == 'consensus':
            eta, means = select_eta(train)
            alpha = np.inf
            t1 = process_time()
            m, a, b = fit_school_consensus(*train, eta=eta)
            score = means[eta]
        else:
            (eta, alpha), grid = select_cohorts(train)
            t1 = process_time()
            m, a, b = fit_school_cohorts(*train, eta=eta, alpha=alpha)
            score = grid.min()
        t2 = process_time()
        fits[name] = (eta, alpha, score, m.converged, t1-t0, t2-t0, a, b)
    # The off column must reproduce all nine original validation scores.
    off_delta = np.abs(grid[:, 0] - np.array([means[k] for k in GRID])).max()
    if not np.isfinite(off_delta) or off_delta > 1.e-10:
        raise ArithmeticError("Inconsistent baseline and joint selection")
    for name in order:
        eta, alpha, score, done, cv, total, a, b = fits[name]
        for row in summarize(sizes, errors(test, a, b)):
            yield dict(seed=seed, method=name, eta=eta, alpha=alpha,
                       cv_rmse=score, off_delta=off_delta, converged=done,
                       cv_s=cv, total_s=total, **row)


def study(path):
    list(compare(path, 609))
    for seed in range(610, 630):
        yield from compare(path, seed)


def timing(path):
    """Time only correction and scoring, excluding the shared model and inputs."""
    train, _ = load_school(path, 600)
    for i, (x, y, xv, yv, task) in enumerate(_folds(*train)):
        _, a, b = fit_school_consensus(x, y, eta=1.)
        stats = _sums(x, y)
        cohort = xv[:, :3].argmax(axis=1)
        error = np.einsum('nd,nd->n', xv, a.T[task]) + b[task] - yv

        def score(penalties):
            return _score(stats, a, b, error, task, cohort, penalties)

        def scalar():
            return np.array([score([v])[0] for v in PENALTIES])

        delta = np.abs(scalar() - score(PENALTIES)).max()
        if not np.isfinite(delta) or delta > 1.e-10:
            raise ArithmeticError("Scoring mismatch")
        runs = [('scalar', scalar), ('batched', lambda: score(PENALTIES))]
        times = {}
        for name, fn in runs[::-1] if i % 2 else runs:
            t0 = process_time()
            for _ in range(20):
                fn()
            times[name] = (process_time() - t0)/20
        yield dict(fold=i, scalar_s=times['scalar'], batched_s=times['batched'],
                   max_change=delta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('-o', '--output', type=Path, required=True)
    parser.add_argument('--timing', action='store_true')
    args = parser.parse_args()
    run = timing if args.timing else study
    with args.output.open('w', newline='') as f:
        for row in run(args.path):
            if not f.tell():
                out = csv.DictWriter(f, fieldnames=row, lineterminator='\n')
                out.writeheader()
            out.writerow(row)
            f.flush()
