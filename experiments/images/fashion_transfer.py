"""Supervised feature transfer using the shared ten Fashion-MNIST class IDs."""
import argparse
import csv
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from experiments.images.fashion_features import encode
from htemtl.model import fit, metrics, stl
from experiments.images.image_experiment import benchmark, load_images, pairs, tasks


def _kernel(train, other, temperature):
    # exp(-t/2 ||x-y||^2). Accumulate the exponent in descriptor precision.
    norms = (train*train).sum(1)
    gram = other @ train.T
    gram -= .5 * ((other*other).sum(1, keepdims=True) + norms)
    gram *= temperature
    np.exp(gram, out=gram)
    return gram


def score_features(train, labels, other, temperature=6., reg=.5):
    """One-hot kernel ridge. Return exact leave-one-out and new-row scores."""
    if reg <= 0 or temperature <= 0:
        raise ValueError('Expected positive regularization and inverse bandwidth')
    labels = np.asarray(labels)
    if (labels.shape != (len(train),) or labels.dtype.kind not in 'iu'
            or np.any((labels < 0) | (labels >= 10))):
        raise ValueError('Expected one class ID from 0 to 9 for every training row')
    y = np.eye(10)[labels]
    a = _kernel(train, train, temperature).astype(float)
    a.flat[::len(a)+1] += reg
    factor = cho_factor(a, lower=True)
    alpha = cho_solve(factor, y)
    # With A = L L^T, diag(A^-1) equals squared column norms of L^-1.
    inv = solve_triangular(factor[0], np.eye(len(a)), lower=True)
    diagonal = np.einsum('ij,ij->j', inv, inv)
    leave_one_out = y - alpha / diagonal[:, None]
    held = _kernel(train, other, temperature) @ alpha
    return leave_one_out, held


def direct(data):
    """Compare raw class scores for each binary pair, with no downstream fit."""
    x, y = data
    eye = np.eye(10)
    w = np.column_stack([eye[i] - eye[j] for i, j in combinations(range(10), 2)])
    return metrics(x, y, w)


def pair_rows(scores):
    return scores, np.tile(np.repeat([1., -1.], scores.shape[1] // 2), (45, 1))


def development(folder):
    """Separate training-pool split for bandwidth and regularization selection."""
    (x, y), _ = load_images(folder, 'fashion')
    tr, va, _ = pairs(y[:45000], y[45000:], 10, 100, np.random.default_rng(142906))
    ids, inverse = np.unique(va, return_inverse=True)
    train = encode(x[tr.ravel()])
    validation = encode(x[45000:][ids])
    for t in (1., 3., 6., 10., 15.):
        for reg in (.01, .1, .5, 2.):
            a, b = score_features(train, y[tr.ravel()], validation, t, reg)
            scores = b[inverse.reshape(va.shape)]
            tr_data, va_data = tasks([a.reshape(45, 20, 10), scores])
            warm = stl(*tr_data, beta=.1, max_iter=50)
            h = fit(*tr_data, .1, .1, .01, init=warm, max_iter=50)
            p = fit(*tr_data, .1, .1, .01, init=h, depth=2, max_iter=50)
            yield (t, reg, *direct(pair_rows(scores)), *metrics(*va_data, h.W),
                   *metrics(*va_data, p.W))


def evaluate(folder, trials=10):
    """Evaluate one fixed transfer map family using the original sampling code."""
    (x, y), (z, w) = load_images(folder, 'fashion')
    held = encode(z)
    for seed in range(trials):
        tr, va, te = pairs(y, w, 10, 100, np.random.default_rng(seed))
        # Only the exact 900 task examples and their class IDs enter KRR.
        # A class ID here follows from the public pair identity and label sign.
        indices = tr.ravel()
        a, b = score_features(encode(x[indices]), y[indices], held)
        rows = benchmark(tasks([a.reshape(45, 20, 10), b[va], b[te]]), 'fashion')
        va_raw = direct(pair_rows(b[va]))
        te_raw = direct(pair_rows(b[te]))
        yield [seed, 'Pooled-KRR', 0., 0., 0., *va_raw, *te_raw]
        yield from ([seed, *row] for row in rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--trials', type=int, default=10)
    parser.add_argument('--out', type=Path, default=Path('fashion_transfer.csv'))
    parser.add_argument('--development', action='store_true',
                        help='Print validation results from the training pool and exit')
    args = parser.parse_args()
    if args.development:
        output = csv.writer(sys.stdout)
        output.writerow(['temperature', 'ridge', 'krr_er', 'krr_auc',
                         'h_er', 'h_auc', 'p_er', 'p_auc'])
        output.writerows(development(args.folder))
        raise SystemExit(0)
    with args.out.open('w', newline='') as f:
        output = csv.writer(f)
        output.writerow(['seed', 'model', 'lambda', 'gamma', 'beta', 'val_er',
                         'val_auc', 'er', 'auc'])
        for row in evaluate(args.folder, args.trials):
            output.writerow(row)
            f.flush()
            print(row[0], row[1], flush=True)
