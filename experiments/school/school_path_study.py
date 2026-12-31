"""Paired tenfold School selection times and held-out cohort checks."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments.school.school import load_school
from experiments.school.school_cohorts import fit_school_cohorts, select_cohorts
from experiments.school.school_consensus_study import GRID, errors
from experiments.school.school_path import select_path
from experiments.school.school_sizes import summarize


def _run(train, selector):
    t0 = process_time()
    (eta, alpha), scores = selector(train)
    t1 = process_time()
    model, slopes, offsets = fit_school_cohorts(*train, eta=eta, alpha=alpha)
    total = process_time()-t0
    if not model.converged:
        raise ArithmeticError("Final fit did not converge")
    return (eta, alpha), scores, t1-t0, total, slopes, offsets


def compare(path, seed):
    train, test = load_school(path, seed)
    sizes = np.asarray(list(map(len, train[1])))
    order = [('reference', select_cohorts), ('path', select_path)]
    fits = {k: _run(train, solver) for k, solver in (order[::-1] if seed % 2 else order)}
    hp, ref, t, total, a, b = fits['reference']
    chosen, grid, s, full, u, v = fits['path']
    if hp != chosen:
        raise ArithmeticError("Selected settings differ")
    np.testing.assert_allclose(ref, grid, rtol=0., atol=1.e-8)
    np.testing.assert_array_equal(a, u)
    np.testing.assert_array_equal(b, v)

    # Independent training-only selection within the disabled column.
    eta = GRID[ref[:, 0].argmin()]
    base, w, c = fit_school_cohorts(*train, eta=eta, alpha=np.inf)
    if not base.converged:
        raise ArithmeticError("Uncorrected final fit did not converge")
    new, old = errors(test, u, v), errors(test, w, c)
    max_gap = np.max(np.abs(np.concatenate(new) - np.concatenate(errors(test, a, b))))
    if max_gap != 0.:
        raise ArithmeticError("Predictions differ")
    timing = dict(seed=seed, first=next(iter(fits)), eta=chosen[0], alpha=chosen[1],
                  reference_cv_s=t, path_cv_s=s, reference_total_s=total,
                  path_total_s=full, speedup=total/full, cv_max_delta=np.max(np.abs(grid-ref)),
                  test_max_delta=max_gap)
    result = []
    for name, params, residual in (('consensus', (eta, np.inf), old), ('cohorts', hp, new)):
        for row in summarize(sizes, residual):
            result.append(dict(seed=seed, model=name, eta=params[0], alpha=params[1], **row))
    return timing, result


def study(path, timings, results):
    compare(path, 649)
    with timings.open('w', newline='') as tf, results.open('w', newline='') as rf:
        for seed in range(650, 670):
            pair, entries = compare(path, seed)
            if seed == 650:
                out = csv.DictWriter(tf, fieldnames=pair, lineterminator='\n')
                err = csv.DictWriter(rf, fieldnames=entries[0], lineterminator='\n')
                out.writeheader()
                err.writeheader()
            out.writerow(pair)
            err.writerows(entries)
            tf.flush()
            rf.flush()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', type=Path)
    p.add_argument('--timings', required=True, type=Path)
    p.add_argument('--results', required=True, type=Path)
    args = p.parse_args()
    study(args.path, args.timings, args.results)
