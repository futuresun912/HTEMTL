"""Paired evaluation of slope shrinkage and the alternating solver on School."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments.school.school import load_school, fold
from experiments.school.school_centered import WithinSchool
from experiments.school.school_consensus import fit_consensus, pooled_shift
from experiments.school.school_offsets import offset_adjustment
from experiments.school.school_rank_one import fit_rank_one
from experiments.school.school_sizes import summarize


def errors(test, slopes, intercepts):
    return [x @ a + c - y for x, y, a, c in zip(*test, slopes.T, intercepts, strict=True)]


GRID = (0., .05, .2, .5, 1., 2., 4., 10., 50.)


def validation(train):
    for i in range(10):
        inner, valid = fold(train, i)
        data = WithinSchool(*inner)
        start = data.pooled(.001)[:, 0]
        problem = data.reweighted(.5)
        shift = pooled_shift(data, start)
        for eta in GRID:
            m = fit_consensus(problem, start, eta=eta)
            a, b = data.raw_parameters(m.W)
            e = np.concatenate(errors(valid, a, b + shift))
            yield dict(fold=i, eta=eta, rmse=np.mean(e*e)**.5, mae=np.abs(e).mean())


def development(path):
    train, _ = load_school(path, 600)
    yield from validation(train)


def select_eta(train):
    """Return the training-only tenfold RMSE minimizer and all mean errors."""
    scores = {eta: [] for eta in GRID}
    for row in validation(train):
        scores[row['eta']].append(row['rmse'])
    means = {k: np.mean(v) for k, v in scores.items()}
    return min(means, key=means.get), means


def nested(path):
    from experiments.school.school_consensus import fit_school_consensus

    for seed in range(610, 630):
        train, test = load_school(path, seed)
        t0 = process_time()
        eta, cv = select_eta(train)
        t1 = process_time()
        m, a, b = fit_school_consensus(*train, eta=eta)
        elapsed = process_time() - t0
        e = np.concatenate(errors(test, a, b))
        yield dict(seed=seed, eta=eta, rmse=np.mean(e*e)**.5, mae=np.abs(e).mean(),
                   converged=m.converged, cv_s=t1 - t0, total_s=elapsed,
                   **{f'cv_rmse_{k:g}': v for k, v in cv.items()})


def compare(path, seed):
    train, test = load_school(path, seed)
    methods = [('v8', 0.), ('alternating', 0.), ('consensus', 1.)]
    idx = seed % len(methods)
    fits = {}
    for name, eta in methods[idx:] + methods[:idx]:
        t0 = process_time()
        data = WithinSchool(*train)
        start = data.pooled(.001)[:, 0]
        problem = data.reweighted(.5)
        t1 = process_time()
        if name == 'v8':
            m = fit_rank_one(problem, start)
        else:
            m = fit_consensus(problem, start, eta=eta)
        t2 = process_time()
        a, b = data.raw_parameters(m.W)
        b += offset_adjustment(train, data) if name == 'v8' else pooled_shift(data, start)
        total = process_time() - t0
        fits[name] = (m, errors(test, a, b), t2 - t1, total)
    baseline = np.concatenate(fits['v8'][1])
    for name, eta in methods:
        m, e, fit, total = fits[name]
        delta = np.abs(np.concatenate(e) - baseline).max()
        spread = np.linalg.norm(m.W - m.W.mean(axis=1, keepdims=True))
        for row in summarize(data.sizes, e):
            yield dict(seed=seed, method=name, eta=eta, **row, objective=m.objective,
                       spread=spread, nit=m.nit, converged=m.converged,
                       max_prediction_change=delta, solver_s=fit, total_s=total)


def study(path):
    list(compare(path, 609))  # Discard warm-up.
    for seed in range(610, 630):
        yield from compare(path, seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('-o', '--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--development', action='store_true')
    mode.add_argument('--nested', action='store_true')
    args = parser.parse_args()
    run = development if args.development else nested if args.nested else study
    with args.output.open('w', newline='') as f:
        for r in run(args.path):
            if not f.tell():
                writer = csv.DictWriter(f, fieldnames=r, lineterminator='\n')
                writer.writeheader()
            writer.writerow(r)
            f.flush()
