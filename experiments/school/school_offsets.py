"""A training-only random-intercept correction for small School tasks."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from htemtl.model import _prepare
from experiments.school.school import load_school, candidates as previous, transform
from experiments.school.school_centered import ABLATION, WithinSchool, candidates
from experiments.school.school_sizes import summarize


def offset_adjustment(training, prepared, beta=.001):
    """Estimate the shrinkage of local score means around a common regression.

    Method-of-moments variance estimates use only the training fold.
    The returned shift is added in raw exam score units to the intercept.
    """
    xs, ys = _prepare(*training, regression=True)
    sizes = np.asarray(list(map(len, ys)))
    if len(sizes) != len(prepared.ymean) or len(sizes) < 2 or sizes.sum() <= len(sizes):
        raise ValueError("Expected multiple aligned schools with within-school replication")
    slopes, _ = prepared.raw_parameters(prepared.pooled(beta))
    slope = slopes[:, 0]
    # A single common slope keeps the prior invariant to feature translations.
    residual = [b - a @ slope for a, b in zip(xs, ys)]
    school_means = np.array([r.mean() for r in residual])
    noise = sum(np.sum((r - r.mean())**2) for r in residual) / (sizes.sum() - len(sizes))
    between = max(0., np.var(school_means, ddof=1) - noise * np.mean(1./sizes))
    if noise == 0:
        return np.zeros_like(school_means)
    sampling = noise / sizes
    weights = 1. / (between + sampling)
    center = np.average(school_means, weights=weights)
    return (center - school_means) * sampling / (between + sampling)


def compare(path, seed):
    training, test = load_school(path, seed)
    sizes = np.asarray(list(map(len, training[1])))
    # Frozen at the modal inner-CV settings of the previous paired study.
    old = {"HTEMTL": (1., 1., .1), "pHTEMTL": (.3, .5, .05)}
    previous_config = dict(old, STL=(0., 0., .1))
    hp = (1.5, 2., .05)
    selected = {key: {hp} for key in ("HTEMTL", "pHTEMTL", ABLATION)}
    selected["pooled"] = {(0., 0., .001)}
    tr, te, sy = transform(training, test, partial=.6)
    for name, _, w in previous(tr, previous_config):
        if name not in old:
            continue
        errors = [sy*(a @ v-b) for a, b, v in zip(*te, w.T, strict=True)]
        for r in summarize(sizes, errors):
            yield dict(seed=seed, model=name, offset="v5", adjust_cpu_s="", **r)
    prepared = WithinSchool(*training)
    start = process_time()
    shift = offset_adjustment(training, prepared)
    elapsed = process_time() - start
    for name, _, w in candidates(prepared, selected=selected):
        slopes, intercepts = prepared.raw_parameters(w)
        errors = [a @ v + c - b for a, b, v, c in zip(*test, slopes.T, intercepts, strict=True)]
        adjusted = [e + z for e, z in zip(errors, shift, strict=True)]
        for mode, residual in (("local", errors), ("shrunk", adjusted)):
            for r in summarize(sizes, residual):
                yield dict(seed=seed, model=name, offset=mode,
                           adjust_cpu_s=elapsed if mode == "shrunk" else "", **r)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    with args.o.open("w", newline="") as f:
        for seed in range(340, 360):
            for row in compare(args.path, seed):
                if not f.tell():
                    out = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    out.writeheader()
                out.writerow(row)
            f.flush()
