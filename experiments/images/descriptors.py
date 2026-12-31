"""Optional fixed image descriptors. This is a separate feature experiment."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import time

import numpy as np
from scipy.ndimage import gaussian_filter

from experiments.images.image_experiment import benchmark, load_images, pca, pairs, tasks


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-6)


def _pool(x, bins, size):
    n, h, w = x.shape
    a = np.floor(x).astype(np.int32)
    offset = np.arange(n*(h//size)*(w//size), dtype=np.int32).reshape(n, h//size, w//size)
    cell = offset.repeat(size, axis=1).repeat(size, axis=2) * bins

    def histogram(mag):
        def add(j, weights):
            idx = (cell + (a+j) % bins).ravel()
            return np.bincount(idx, weights.ravel(), minlength=offset.size*bins)
        frac = x - a
        votes = add(0, mag*(1.-frac)) + add(1, mag*frac)
        votes = votes.reshape(n, -1, bins).astype(np.float32)
        votes = np.sqrt(votes / (votes.sum(axis=2, keepdims=True)+.15))
        return _unit(votes.reshape(n, -1))
    return histogram


def descriptor(raw, color):
    n = len(raw)
    size = 32 if color else 28
    x = raw.reshape(n, -1, size, size).astype(np.float32)/255.
    gray = x.mean(axis=1)
    smooth = gaussian_filter(gray, sigma=(0, .65, .65))
    dy, dx = np.gradient(smooth, axis=(1, 2))
    angle = np.arctan2(dy, dx) * (9 / np.pi)
    hog = _pool(angle, 9, 4)(np.hypot(dy, dx))
    if not color:
        gray -= gray.mean(axis=(1, 2), keepdims=True)
        pixel = gray.reshape(n, 14, 2, 14, 2).mean(axis=(2, 4))
        return np.hstack([hog, .7*_unit(pixel.reshape(n, -1))])
    # Local RGB averages and a hue histogram weighted by chroma.
    avg = x.reshape(n, 3, 8, 4, 8, 4).mean(axis=(3, 5))
    avg -= avg.mean(axis=(1, 2, 3), keepdims=True)
    u = 2*x[:, 0] - x[:, 1] - x[:, 2]
    v = np.sqrt(np.float32(3.))*(x[:, 1] - x[:, 2])
    hue = _pool(np.arctan2(v, u)*(4/np.pi), 8, 8)(np.hypot(u, v))
    return np.hstack([hog, .22*_unit(avg.reshape(n, -1)), .45*hue])


def encode(raw, color):
    return np.vstack([descriptor(raw[i:i+128], color) for i in range(0, len(raw), 128)])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=['cifar', 'fashion'])
    parser.add_argument('folder', type=Path)
    parser.add_argument('--trials', type=int, default=10)
    args = parser.parse_args()
    name = args.name
    color = name == 'cifar'
    n, m, d = (100, 400, 210) if color else (10, 100, 128)
    (x, y), (z, w) = load_images(args.folder, name)
    z = encode(z, color)
    if color:
        rng = np.random.default_rng(17)
        ids = np.concatenate([rng.choice(np.flatnonzero(y == c), 900, replace=False)
                              for c in range(10)])
        y = y[ids]
        a, b, _ = pca(encode(x[ids], True), z, d)
    with open(f'{name}_descriptors.csv', 'w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['seed', 'model', 'lambda', 'gamma', 'beta', 'val_er', 'val_auc',
                      'er', 'auc'])
        for seed in range(args.trials):
            start = time.perf_counter()
            tr, va, te = pairs(y, w, n, m, np.random.default_rng(seed))
            if color:
                training = a[tr]
            else:
                a, b, _ = pca(encode(x[tr.ravel()], False), z, d)
                training = a.reshape(len(tr), 2*n, d)
            rows = benchmark(tasks([training, b[va], b[te]]), name)
            out.writerows([[seed] + row for row in rows])
            f.flush()
            print(name, seed, round(time.perf_counter()-start, 2),
                  np.round([row[-2:] for row in rows], 5), flush=True)


if __name__ == '__main__':
    main()
