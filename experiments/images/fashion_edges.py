"""Fashion-MNIST with signed gradients taken directly on the original pixels."""
import argparse
import csv
import gzip
from pathlib import Path
from time import process_time

import numpy as np

from experiments.images.fashion_features import encode
from experiments.images.fashion_normalize import norm, project_center
from experiments.images.fashion_rank import PENALTY, fit_all, fit_pair
from htemtl.model import PreparedTasks, metrics
from experiments.images.image_experiment import load_images, pairs, tasks


def raw_edges(raw):
    """Pool unfiltered signed gradients. Fit no statistics across images."""
    if raw.ndim != 2 or raw.shape[1] != 784 or not len(raw):
        raise ValueError("Expected a nonempty matrix of 28x28 images")
    pos = np.arange(28, dtype=np.float32)
    offset = pos[::2, None] + .5 - pos
    cells = np.exp(-.5 * (offset / .8)**2)
    cells /= cells.sum(axis=1, keepdims=True)
    # Reflection takes theta to pi - theta on the 16-bin circle.
    reflected = (8 - np.arange(16)) % 16
    out = np.empty((len(raw), 14*7*16), np.float32)
    for start in range(0, len(raw), 64):
        block = raw[start:start+64]
        n = len(block)
        gray = block.reshape(n, 28, 28).astype(np.float32) / 255.
        gray /= gray.std(axis=(1, 2), keepdims=True).clip(min=.05)
        dy, dx = np.gradient(gray, axis=(1, 2))
        mag = np.sqrt(dy*dy + dx*dx).ravel()
        angle = np.arctan2(dy, dx).ravel() * (8 / np.pi)
        left = np.floor(angle)
        fraction = angle - left
        # Keep votes in float32. Flatten the bin addresses to scatter
        # both weights without building a dense pixel-by-angle mask.
        base = np.arange(n*784, dtype=np.int32) * 16
        left = left.astype(np.int32)
        votes = np.zeros(n*784*16, dtype=np.float32)
        votes[base + (left % 16)] = (1 - fraction) * mag
        votes[base + ((left + 1) % 16)] = fraction * mag
        pooled = cells @ votes.reshape(n, 28, 28*16)
        hist = cells @ pooled.reshape(n, 14, 28, 16)
        hist /= hist.sum(axis=-1, keepdims=True) + .03
        np.sqrt(hist, out=hist)
        folded = hist[:, :, :7] + np.take(hist[:, :, :6:-1], reflected, axis=-1)
        features = folded.reshape(n, -1)
        out[start:start+n] = features / norm(features)
    return out


ENCODERS = (('centered', encode), ('raw_edges', raw_edges))


def development(folder):
    """Compare two fixed encoders on the official training file only."""
    with gzip.open(folder / 'train-images-idx3-ubyte.gz', 'rb') as f:
        x = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)
    with gzip.open(folder / 'train-labels-idx1-ubyte.gz', 'rb') as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    for seed in range(6300, 6304):
        tr, va, _ = pairs(y[:44000], y[44000:], 10, 100, np.random.default_rng(seed))
        ids, inverse = np.unique(va, return_inverse=True)
        for label, encoder in ENCODERS:
            a, b = project_center(encoder(x[tr.ravel()]), encoder(x[44000:][ids]))
            train, valid = tasks([a.reshape(*tr.shape, -1), b[inverse.reshape(va.shape)]])
            problem = PreparedTasks(*train)
            fits = fit_pair(problem, problem.stl(.1, 50), PENALTY)
            yield [seed, label, *(v for _, w in fits for v in metrics(*valid, w))]


def selected_tasks(sampled, held, shape, va, te):
    """Project only held-out IDs that are actually used, preserving task order."""
    ids, inverse = np.unique(np.stack((va, te)), return_inverse=True)
    iv, it = inverse.reshape(2, *va.shape)
    a, b = project_center(sampled, held[ids])
    return tasks([a.reshape(*shape, -1), b[iv], b[it]])


def confirm(folder, seeds=range(200, 210)):
    """Matched seeds and alternating order, with separate one-time encoding cost."""
    (x, y), (z, w) = load_images(folder, 'fashion')
    held = {}
    for label, encoder in ENCODERS:
        start = process_time()
        features = encoder(z)
        held[label] = features, process_time() - start
    for seed in seeds:
        tr, va, te = pairs(y, w, 10, 100, np.random.default_rng(seed))
        for label, encoder in (ENCODERS[::-1] if seed % 2 else ENCODERS):
            features, once = held[label]
            start = process_time()
            sampled = encoder(x[tr.ravel()])
            encoded = process_time() - start
            if label == 'raw_edges':
                train, valid, test = selected_tasks(sampled, features, tr.shape, va, te)
            else:
                a, b = project_center(sampled, features)
                train, valid, test = tasks([a.reshape(*tr.shape, -1), b[va], b[te]])
            fits = list(fit_all(train, valid))
            elapsed = process_time() - start
            for name, weights, hp in fits:
                yield [seed, label, name, *hp, *metrics(*valid, weights),
                       *metrics(*test, weights), once, encoded, elapsed]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--development', action='store_true')
    parser.add_argument('-o', type=Path)
    args = parser.parse_args()
    if args.development:
        fields = ['seed', 'variant', 'h_val_er', 'h_val_auc', 'p_val_er', 'p_val_auc']
        output = 'fashion_edges_dev.csv'
        rows = development(args.folder)
    else:
        fields = ['seed', 'variant', 'model', 'lambda', 'gamma', 'beta',
                  'val_er', 'val_auc', 'er', 'auc', 'held_once_cpu_s',
                  'train_encoding_cpu_s', 'pipeline_cpu_s']
        output = 'fashion_edges.csv'
        rows = confirm(args.folder)
    with (args.o or Path(output)).open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(fields)
        for row in rows:
            writer.writerow(row)
            f.flush()
