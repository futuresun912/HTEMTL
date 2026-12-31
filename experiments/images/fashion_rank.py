"""Rank selection with no pooled class labels in the image representation."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
from time import process_time

import numpy as np

from experiments.images.fashion_features import encode, project
from htemtl.model import PreparedTasks, metrics
from experiments.images.image_experiment import load_images, pairs, tasks


RANK = 176
PENALTY = (.25, .25, .025)
STEPS = 35
SEEDS = (*range(10), *range(60, 70), *range(100, 110))
FIELDS = ['seed', 'model', 'rank', 'lambda', 'gamma', 'beta',
          'val_er', 'val_auc', 'er', 'auc', 'feature_cpu_s', 'all_models_cpu_s']


def embedding(train, other, rank=RANK):
    """Same signed gradients and KPCA scaling as the partial-whitening study."""
    return project(train, other, d=rank, temperature=7., whitening=.48)


def fit_pair(problem, initial, penalty, control=False):
    shallow = problem.fit(*penalty, init=initial, max_iter=STEPS)
    yield 'HTEMTL', shallow.W
    deep = problem.fit(*penalty, depth=2, init=shallow, max_iter=STEPS)
    yield 'pHTEMTL', deep.W
    if control:
        # Shallow Z and L have equal spectral mass. Keep the same product
        # while transferring all the mass to the observed-task map.
        start = replace(shallow, Z=(2*shallow.Z[0],), L=(np.zeros_like(shallow.L[0]),))
        ablated = problem.fit(*penalty, depth=2, hidden=False, init=start, max_iter=STEPS)
        yield 'pHTEMTL-L0', ablated.W


def fit_all(train, valid):
    problem = PreparedTasks(*train)
    betas = (.01, .1, 1., 10.)
    starts = [problem.stl(beta=beta, max_iter=50) for beta in betas]
    scores = [metrics(*valid, w) for w in starts]
    i = min(range(len(scores)), key=lambda j: scores[j][0]-scores[j][1])
    yield 'STL', starts[i], (0., 0., betas[i])
    for name, weights in fit_pair(problem, starts[1], PENALTY, control=True):
        yield name, weights, PENALTY


def evaluate(folder, seeds=SEEDS):
    (x, y), (z, w) = load_images(folder, 'fashion')
    held = encode(z)
    for seed in seeds:
        tr, va, te = pairs(y, w, 10, 100, np.random.default_rng(seed))
        start = process_time()
        a, b = embedding(encode(x[tr.ravel()]), held)
        train, valid, test = tasks([a.reshape(*tr.shape, -1), b[va], b[te]])
        prepared = process_time() - start
        start = process_time()
        fits = list(fit_all(train, valid))
        elapsed = process_time() - start
        for name, weights, hp in fits:
            yield [seed, name, RANK, *hp, *metrics(*valid, weights), *metrics(*test, weights),
                   prepared, elapsed]


def development(folder):
    """Replay the last regularization comparison on the official training file."""
    (x, y), _ = load_images(folder, 'fashion')
    for seed in range(3981, 3985):
        tr, va, _ = pairs(y[:44000], y[44000:], 10, 100, np.random.default_rng(seed))
        ids, inverse = np.unique(va, return_inverse=True)
        a, b = embedding(encode(x[tr.ravel()]), encode(x[44000:][ids]))
        train, valid = tasks([a.reshape(*tr.shape, -1), b[inverse.reshape(va.shape)]])
        problem = PreparedTasks(*train)
        warm = problem.stl(.1, max_iter=50)
        for hp in ((.1,.1,.1), (.1,.1,.05), (.1,.1,.2), (.1,.1,.025),
                   (.2,.2,.05), (.15,.15,.1), (.1,.2,.1), (.1,.3,.1),
                   (.25,.25,.025), (.3,.3,.1), (.3,.3,.01), (.06,.08,.1)):
            for name, w in fit_pair(problem, warm, hp):
                yield [seed, name, RANK, *hp, *metrics(*valid, w)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--development', action='store_true')
    parser.add_argument('-o', type=Path)
    args = parser.parse_args()
    stem = 'fashion_rank_dev' if args.development else 'fashion_rank'
    rows = development(args.folder) if args.development else evaluate(args.folder)
    with (args.o or Path(stem + '.csv')).open('w', newline='') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(FIELDS[:8] if args.development else FIELDS)
        for row in rows:
            writer.writerow(row)
            out.flush()
