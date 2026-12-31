"""Training-only kernel PCA with multiscale gradients and task mean shrinkage."""
import argparse
import csv
import gzip
from statistics import mean
from pathlib import Path
from time import process_time

import numpy as np

from experiments.images.fashion_edges import raw_edges
from experiments.images.fashion_features import encode, project
from experiments.images.fashion_normalize import norm, project_center
from experiments.images.fashion_rank import PENALTY, RANK, fit_all, fit_pair
from htemtl.model import PreparedTasks, metrics
from experiments.images.image_experiment import load_images, pairs, tasks


def fuse(smooth, raw):
    """Combine two reflection-pooled gradient maps without increasing width."""
    if smooth.ndim != 2 or smooth.shape != raw.shape or not smooth.size:
        raise ValueError("Expected two nonempty descriptor matrices of the same shape")
    both = smooth + raw
    return both / norm(both)


def multiscale(images):
    """Compose the two existing encoders without retaining two full matrices."""
    if images.ndim != 2 or images.shape[1] != 784 or not len(images):
        raise ValueError("Expected flattened 28x28 images")
    output = np.empty((len(images), 14*7*16), np.float32)
    for i in range(0, len(images), 128):
        block = images[i:i+128]
        output[i:i+len(block)] = fuse(encode(block), raw_edges(block))
    return output


def centered(train, held, temperature=6., rank=RANK):
    """The earlier radial normalization with an adjustable kernel bandwidth."""
    mean = train.mean(0)
    a = train - mean
    n = norm(a)
    target = np.sqrt(np.mean(n**2))
    a *= (target/n)**.8
    b = held - mean
    b *= (target/norm(b))**.8
    return project(a, b, d=rank, temperature=temperature, whitening=.48)


def shrink_tasks(train, *held, fraction):
    """Shrink the local task centroid toward the zero training KPCA mean.

    Rows in each task follow the balanced class ordering in image_experiment.
    The intercept and RMS scale are fitted once per task on the training rows.
    """
    if (train.ndim != 3 or not train.size or not 0 <= fraction <= 1
            or any(x.ndim != 3 or x.shape[::2] != train.shape[::2]
                   or not x.size or x.shape[1] % 2 for x in (train, *held))):
        raise ValueError("Expected aligned task blocks, even sample counts and a fraction in [0,1]")
    mean = train.mean(axis=1, keepdims=True) * fraction
    scale = np.sqrt(np.mean((train - mean)**2, axis=(1, 2), keepdims=True)).clip(min=1.e-12)
    out = []
    for block in (train, *held):
        t, n, d = block.shape
        x = np.ones((t, n, d + 1), dtype=float)
        x[:, :, :d] = (block - mean) / scale
        y = np.tile(np.repeat([1., -1.], n//2), (t, 1))
        out.append((x, y))
    return out


def development(folder):
    """Screen fixed candidates using only the official training files."""
    with gzip.open(folder / "train-images-idx3-ubyte.gz", "rb") as stream:
        x = np.frombuffer(stream.read(), np.uint8, offset=16).reshape(-1, 784)
    with gzip.open(folder / "train-labels-idx1-ubyte.gz", "rb") as stream:
        y = np.frombuffer(stream.read(), np.uint8, offset=8)
    smooth = encode(x[44000:])
    mixed = np.empty_like(smooth)
    for i in range(0, len(mixed), 128):
        sl = slice(i, i + 128)
        mixed[sl] = fuse(smooth[sl], raw_edges(x[44000:][sl]))
    for seed in range(7300, 7305):
        tr, va, _ = pairs(y[:44000], y[44000:], 10, 100, np.random.default_rng(seed))
        ids, inv = np.unique(va, return_inverse=True)
        one = encode(x[tr.ravel()])
        two = fuse(one, raw_edges(x[tr.ravel()]))
        for name, sampled, held, temp in (("smooth", one, smooth, 7.),
                                          ("mixed", two, mixed, 6.),
                                          ("mixed", two, mixed, 7.)):
            a, b = centered(sampled, held[ids], temp)
            for q in (1., .3, 0.):
                train, valid = shrink_tasks(a.reshape(*tr.shape, -1),
                                            b[inv.reshape(va.shape)], fraction=q)
                problem = PreparedTasks(*train)
                fits = fit_pair(problem, problem.stl(.1, 50), PENALTY)
                yield [seed, name, temp, q, *(v for _, w in fits for v in metrics(*valid, w))]


def write(path, fields, rows):
    with path.open('w', newline='') as stream:
        out = csv.writer(stream, lineterminator='\n')
        out.writerow(fields)
        for row in rows:
            out.writerow(row)
            stream.flush()


def prepare(sampled, held, shape, va, te, temperature, fraction):
    """Project each requested held-out ID once and restore original task order."""
    if (va.shape != te.shape or va.ndim != 2 or va.shape[0] != shape[0]
            or np.prod(shape) != len(sampled) or not va.size
            or any(not np.issubdtype(v.dtype, np.integer) or v.min() < 0
                   or v.max() >= len(held) for v in (va, te))):
        raise ValueError("Check training shape and held-out IDs")
    ids, inverse = np.unique(np.stack((va, te)), return_inverse=True)
    iv, it = inverse.reshape(2, *va.shape)
    a, b = centered(sampled, held[ids], temperature)
    return shrink_tasks(a.reshape(*shape, -1), b[iv], b[it], fraction=fraction)


DEV_FIELDS = ['seed', 'features', 'temperature', 'fraction',
              'h_val_er', 'h_val_auc', 'p_val_er', 'p_val_auc']
FIELDS = ['seed', 'pipeline', 'features', 'temperature', 'fraction', 'model',
          'lambda', 'gamma', 'beta', 'val_er', 'val_auc', 'er', 'auc',
          'held_once_cpu_s', 'prep_cpu_s', 'fit_cpu_s', 'pipeline_cpu_s']


# Chosen once using the development records before confirm() runs.
SELECTED = ('mixed', 6.0, 0.0)


def select_variant(rows):
    """Highest mean progressive validation AUC with ER at most the baseline's."""
    scores = {(feature, t, q): {} for feature, t in
              (("smooth", 7.), ("mixed", 6.), ("mixed", 7.)) for q in (1., .3, 0.)}
    seeds = set(range(7300, 7305))
    for row in rows:
        key = row['features'], float(row['temperature']), float(row['fraction'])
        seed = int(row['seed'])
        pair = float(row['p_val_er']), float(row['p_val_auc'])
        if (key not in scores or seed not in seeds or seed in scores[key]
                or not all(0 <= v <= 1 for v in pair)):
            raise ValueError("Invalid or duplicate development record")
        scores[key][seed] = pair
    if any(set(results) != seeds for results in scores.values()):
        raise ValueError("Incomplete development grid")
    averages = {k: tuple(map(mean, zip(*values.values()))) for k, values in scores.items()}
    limit = averages["smooth", 7., 1.][0]
    return max((k for k, (er, auc) in averages.items() if er <= limit),
               key=lambda k: averages[k][1])


def confirm(folder, seeds):
    """Alternate order within each split. The prior arm keeps the old projection."""
    (x, y), (z, w) = load_images(folder, "fashion")
    features, temp, q = SELECTED
    methods = {"previous": ("smooth", 7., 1.), "selected": (features, temp, q)}
    encoders = {"smooth": encode, "mixed": multiscale}
    cache = {}
    for name in dict.fromkeys(m[0] for m in methods.values()):
        start = process_time()
        held = encoders[name](z)
        cache[name] = held, process_time() - start
    for seed in seeds:
        tr, va, te = pairs(y, w, 10, 100, np.random.default_rng(seed))
        for label in (reversed(methods) if seed % 2 else methods):
            name, t, fraction = methods[label]
            held, once = cache[name]
            start = process_time()
            sampled = encoders[name](x[tr.ravel()])
            if label == "previous":
                a, b = project_center(sampled, held)
                train, valid, test = tasks([a.reshape(*tr.shape, -1), b[va], b[te]])
                del a, b
            else:
                train, valid, test = prepare(sampled, held, tr.shape, va, te, t, fraction)
            middle = process_time()
            fits = list(fit_all(train, valid))
            end = process_time()
            for model, w_fit, penalties in fits:
                yield [seed, label, name, t, fraction, model, *penalties,
                       *metrics(*valid, w_fit), *metrics(*test, w_fit),
                       once, middle - start, end - middle, end - start]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("-o", required=True, type=Path)
    args = parser.parse_args()
    if args.development:
        write(args.o, DEV_FIELDS, development(args.folder))
    else:
        write(args.o, FIELDS, confirm(args.folder, range(300, 310)))
