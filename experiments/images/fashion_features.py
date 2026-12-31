"""Signed gradient histograms with reflection pooling and training-only KPCA."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter

from htemtl.model import fit, metrics, stl
from experiments.images.image_experiment import benchmark, load_images, pairs, tasks


def _block(raw):
    """Linear orientation interpolation, then separable Gaussian spatial pooling."""
    n = len(raw)
    gray = raw.reshape(n, 28, 28).astype(np.float32) / 255.
    gray /= gray.std(axis=(1, 2), keepdims=True).clip(min=.05)
    smooth = gaussian_filter(gray, (0, .55, .55))
    dy, dx = np.gradient(smooth, axis=(1, 2))
    strength = np.hypot(dy, dx)
    bins = 16
    angle = np.arctan2(dy, dx) * (bins / (2 * np.pi))
    left = np.floor(angle).astype(np.int32)
    votes = np.zeros((n * 28 * 28, bins), dtype=np.float32)
    idx = np.arange(len(votes))
    votes[idx, left.ravel() % bins] = ((left + 1 - angle) * strength).ravel()
    votes[idx, (left.ravel() + 1) % bins] = ((angle - left) * strength).ravel()

    pos = np.arange(28, dtype=np.float32)
    centers = pos[::2] + .5
    cells = np.exp(-.5 * ((centers[:, None] - pos) / .8)**2)
    cells /= cells.sum(axis=1, keepdims=True)
    vertical = cells @ votes.reshape(n, 28, 28 * bins)
    hist = cells @ vertical.reshape(n, 14, 28, bins)
    hist = np.sqrt(hist / (hist.sum(axis=-1, keepdims=True) + .03))

    # Horizontal reflection maps theta to pi - theta. Keeping just one
    # half of the symmetric result removes a redundant copy of each bin.
    flip = hist[:, :, :6:-1, :][..., (bins // 2 - np.arange(bins)) % bins]
    f = (hist[:, :, :7, :] + flip).reshape(n, -1)
    return f / np.linalg.norm(f, axis=1, keepdims=True).clip(min=1.e-6)


def encode(raw):
    """Per-image features. Batches have no shared fitted quantities."""
    if raw.ndim != 2 or raw.shape[1] != 784 or not len(raw):
        raise ValueError("Expected a nonempty array of flattened 28x28 images")
    return np.vstack([_block(raw[i:i+128]) for i in range(0, len(raw), 128)])


def _kernel(x, train, temperature):
    # Include the exact norm even if a constant image has zero gradient.
    q = (x*x).sum(1)[:, None]
    k = x @ train.T
    k -= .5 * (q + (train*train).sum(1))
    k *= temperature
    return np.exp(k, out=k)


def _projection(train, d=128, temperature=10., *, whitening=0.):
    """Gaussian kernel PCA on unit descriptors, centered at training mean."""
    if (not 0 <= whitening <= .5 or not 0 < d < len(train)
            or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("Require a positive bandwidth, valid rank and whitening in [0, .5]")

    gram = _kernel(train, train, temperature)
    mean = gram.mean(0)
    gram -= mean
    gram -= gram.mean(1, keepdims=True)
    eig, axes = eigh(gram, subset_by_index=(len(train) - d, len(train) - 1))
    if eig[0] <= 0:
        raise ValueError("Insufficient training rank for KPCA")
    basis = axes / np.sqrt(eig)
    if whitening:
        # Full whitening uses another inverse square root. Use a power
        # on training eigenvalues only, shared by train and unseen rows.
        basis /= eig**whitening
    return gram @ basis, mean, basis


def project(train, other, d=128, temperature=10., *, whitening=0.):
    """Fit centered RBF kernel PCA on train and score independent rows."""
    embedded, mean, basis = _projection(train, d, temperature, whitening=whitening)
    cross = _kernel(other, train, temperature)
    cross -= mean
    cross -= cross.mean(1, keepdims=True)
    return embedded, cross @ basis


def evaluate(folder, trials=10):
    (x, y), (z, w) = load_images(folder, 'fashion')
    held = encode(z)
    for seed in range(trials):
        tr, va, te = pairs(y, w, 10, 100, np.random.default_rng(seed))
        a, b = project(encode(x[tr.ravel()]), held)
        runs = benchmark(tasks([a.reshape(45, 20, 128), b[va], b[te]]), 'fashion')
        yield from ([seed, *row] for row in runs)


def development(folder):
    """Replay the final bandwidth comparison using only the training file."""
    (x, y), _ = load_images(folder, 'fashion')
    tr, va, _ = pairs(y[15000:], y[:15000], 10, 100, np.random.default_rng(2728))
    ids, inverse = np.unique(va, return_inverse=True)
    left = encode(x[15000:][tr.ravel()])
    right = encode(x[ids])
    for temperature in (3., 6., 10., 14.):
        a, b = project(left, right, temperature=temperature)
        train, validation = tasks([a.reshape(45, 20, 128), b[inverse.reshape(va.shape)]])
        warm = stl(*train, beta=.1, max_iter=50)
        for beta in (.1, .01):
            h = fit(*train, .1, .1, beta, max_iter=50, init=warm)
            p = fit(*train, .1, .1, beta, depth=2, max_iter=50, init=h)
            yield (temperature, beta, *metrics(*validation, h.W),
                   *metrics(*validation, p.W))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--trials', type=int, default=10)
    parser.add_argument('--out', type=Path, default=Path('fashion_features.csv'))
    parser.add_argument('--development', action='store_true',
                        help='Print training-pool validation results and exit')
    args = parser.parse_args()
    if args.development:
        writer = csv.writer(sys.stdout)
        writer.writerow(['temperature', 'beta', 'h_er', 'h_auc', 'p_er', 'p_auc'])
        writer.writerows(development(args.folder))
        raise SystemExit(0)
    with args.out.open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['seed', 'model', 'lambda', 'gamma', 'beta', 'val_er', 'val_auc',
                      'er', 'auc'])
        for row in evaluate(args.folder, args.trials):
            out.writerow(row)
            f.flush()
            print(row[0], row[1], flush=True)
