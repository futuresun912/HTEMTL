"""Training-only normalization pilots and a new ten-draw confirmation."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments.images.fashion_features import encode
from experiments.images.fashion_rank import embedding, fit_all, fit_pair, PENALTY
from htemtl.model import metrics, PreparedTasks
from experiments.images.image_experiment import load_images, pairs, tasks


def norm(a):
    return np.linalg.norm(a, axis=1, keepdims=True).clip(min=1.e-6)


def project_center(train, other, power=.8):
    """Remove the gradient mean. Shrink radii toward the training RMS."""
    mu = train.mean(0)
    rms = np.sqrt(np.mean(norm(train - mu)**2))

    def transform(x):
        centered = x - mu
        return centered * (rms / norm(centered))**power

    return embedding(transform(train), transform(other))


def variants(train, other):
    a, b = embedding(train, other)
    yield 'plain', a, b
    target = np.median(norm(a))
    for p in (-.4, .25, .6, 1):
        yield 'power'+str(p), a*(target/norm(a))**p, b*(target/norm(b))**p
    for q in (.5, .8):
        cap = np.quantile(norm(a), q)
        yield 'clip'+str(q), a*np.minimum(1, cap/norm(a)), b*np.minimum(1, cap/norm(b))
    for p in (.4, .8):
        yield 'center'+str(p), *project_center(train, other, p)
    for p in (.15, .3):
        factor = np.maximum(np.std(train, axis=0), .002)**(-p)
        scale = np.sqrt(np.mean(norm(train*factor)**2))
        yield 'diag'+str(p), *embedding(train*factor/scale, other*factor/scale)


def development(folder):
    (x, y), _ = load_images(folder, 'fashion')
    for seed in range(5100, 5105):
        tr, va, _ = pairs(y[:44000], y[44000:], 10, 100, np.random.default_rng(seed))
        ids, inverse = np.unique(va, return_inverse=True)
        for label, a, b in variants(encode(x[tr.ravel()]), encode(x[44000:][ids])):
            train, valid = tasks([a.reshape(*tr.shape, -1), b[inverse.reshape(va.shape)]])
            problem = PreparedTasks(*train)
            models = fit_pair(problem, problem.stl(.1, 50), PENALTY)
            yield [seed, label, *(v for _, w in models for v in metrics(*valid, w))]


def confirm(folder):
    (x, y), (z, w) = load_images(folder, 'fashion')
    held = encode(z)
    for seed in range(180, 190):
        tr, va, te = pairs(y, w, 10, 100, np.random.default_rng(seed))
        features = encode(x[tr.ravel()])
        methods = [('plain', embedding), ('center0.8', project_center)]
        if seed % 2:
            methods.reverse()
        for label, project in methods:
            start = process_time()
            a, b = project(features, held)
            train, valid, test = tasks([a.reshape(*tr.shape, -1), b[va], b[te]])
            models = list(fit_all(train, valid))
            elapsed = process_time() - start
            for name, weights, _ in models:
                yield [seed, label, name, *metrics(*test, weights), elapsed]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--development', action='store_true')
    parser.add_argument('-o', type=Path)
    args = parser.parse_args()
    if args.development:
        fields = ['seed', 'variant', 'h_val_er', 'h_val_auc', 'p_val_er', 'p_val_auc']
        output = 'fashion_normalize_dev.csv'
        rows = development(args.folder)
    else:
        fields = ['seed', 'variant', 'model', 'er', 'auc', 'pipeline_cpu_s']
        output = 'fashion_normalize.csv'
        rows = confirm(args.folder)
    with (args.o or Path(output)).open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(fields)
        for row in rows:
            writer.writerow(row)
            f.flush()
