"""Section 6.3 image tasks. Fit PCA once per trial on distinct training IDs only."""
from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import csv
import gzip
import pickle
import time

import numpy as np
from scipy.linalg import eigh

from htemtl.model import PreparedTasks, metrics


def _batch(path, checksum):
    # Do not deserialize arbitrary pickles. Only the two exact CIFAR files.
    buf = path.read_bytes()
    if sha256(buf).hexdigest() != checksum:
        raise ValueError(f"Not the expected CIFAR-10 file: {path}")
    data = pickle.loads(buf, encoding='bytes')
    return data[b'data'], np.asarray(data[b'labels'])


def load_images(folder, name):
    """Return distinct source pools. Extract CIFAR-10 Python batches first."""
    folder = Path(folder)
    if name == 'cifar':
        return (_batch(folder / 'data_batch_1',
                       '54636561a3ce25bd3e19253c6b0d8538147b0ae398331ac4a2d86c6d987368cd'),
                _batch(folder / 'test_batch',
                       'f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831'))

    if name != 'fashion':
        raise ValueError('Expected fashion or cifar')

    def idx(prefix):
        def read(suffix, header):
            with gzip.open(folder / (prefix + suffix), 'rb') as f:
                return np.frombuffer(f.read(), np.uint8, offset=header)
        return read('-images-idx3-ubyte.gz', 16).reshape(-1, 784), read('-labels-idx1-ubyte.gz', 8)
    return idx('train'), idx('t10k')


def pairs(train_class, eval_class, n, m, rng):
    """Nine disjoint training sets per class, one per opponent.

    Split evaluation IDs by class *before* reuse across tasks. An ID cannot
    be validation for one pair and test for another.
    """
    groups = [rng.permutation(np.flatnonzero(train_class == i)) for i in range(10)]
    held = [rng.permutation(np.flatnonzero(eval_class == i)) for i in range(10)]
    if min(map(len, groups)) < n*9 or min(map(len, held)) < m*2:
        raise ValueError('Not enough examples per class')
    parts = [[], [], []]
    counts = np.zeros(10, dtype=int)
    for i, j in combinations(range(10), 2):
        a, b = counts[i], counts[j]
        parts[0].append(np.r_[groups[i][a*n:(a+1)*n], groups[j][b*n:(b+1)*n]])
        counts[[i, j]] += 1
        for k in range(2):
            parts[k+1].append(np.r_[rng.choice(held[i][k::2], m, replace=False),
                                    rng.choice(held[j][k::2], m, replace=False)])
    return [np.stack(rows) for rows in parts]


def pca(train, other, d):
    mean = train.mean(axis=0)
    centered = train - mean
    gram = centered.T @ centered
    p = gram.shape[0]
    eig, proj = eigh(gram, subset_by_index=[p-d, p-1], check_finite=False)
    if eig[0] <= 0:
        raise ValueError('Training matrix is rank deficient at requested PCA dimension')
    return centered @ proj, other @ proj - mean @ proj, eig / len(train)


def transform(x, norm):
    a = x.astype(np.float32)
    a /= 255.
    if norm:
        a -= a.mean(axis=1, keepdims=True)
        a /= a.std(axis=1, keepdims=True).clip(min=.01)
    return a


def tasks(blocks):
    # Center around the midpoint of the two training class means.
    mean = blocks[0].mean(axis=1, keepdims=True)
    scale = np.sqrt(np.mean((blocks[0]-mean)**2, axis=(1, 2), keepdims=True)).clip(min=1.e-12)
    out = []
    for block in blocks:
        t, n, _ = block.shape
        X = np.concatenate(((block-mean)/scale, np.ones((t, n, 1))), axis=2)
        y = np.tile(np.repeat([1., -1.], n//2), (t, 1))
        out.append((X, y))
    return out


def image_trial(pools, name, seed, norm=False, power=0.):
    (x, y), (z, w) = pools
    n, m, d = (10, 100, 128) if name == 'fashion' else (100, 400, 210)
    tr, va, te = pairs(y, w, n, m, np.random.default_rng(seed))
    a, b, eig = pca(transform(x[tr.ravel()], norm), transform(z, norm), d)
    if power:
        a /= eig**power
        b /= eig**power
    return tasks((a.reshape(len(tr), 2*n, d), b[va], b[te]))


def awa_trial(pools, seed):
    x, y = pools
    rng = np.random.default_rng(seed)
    # Split globally to prevent task overlap across train/validation/test.
    ids = rng.permutation(len(x))
    pools = np.split(ids, [len(x)//4, 5*len(x)//8])
    indices = []
    for subset, n in zip(pools, [50, 100, 100]):
        parts = []
        for j in range(y.shape[1]):
            parts.append(np.concatenate([
                rng.choice(subset[y[subset, j] == sign], size=n, replace=False)
                for sign in (1, 0)]))
        indices.append(np.stack(parts))
    tr = np.unique(indices[0])
    _, a, _ = pca(x[tr], x, 467)
    return tasks([a[idx] for idx in indices])


def cifar_pool(pools, norm=True):
    # Exactly 9 opponents * 100 examples per class in the training pool.
    # Every trial reassigns these same 9000 rows to different pairs.
    (x, y), (z, w) = pools
    rng = np.random.default_rng(17)
    ids = np.concatenate([rng.choice(np.flatnonzero(y == c), 900, replace=False)
                          for c in range(10)])
    a, b, _ = pca(transform(x[ids], norm), transform(z, norm), 210)
    return (a, y[ids]), (b, w)


def cifar_trial(pools, seed):
    (x, y), (z, w) = pools
    tr, va, te = pairs(y, w, 100, 400, np.random.default_rng(seed))
    return tasks([x[tr], z[va], z[te]])


def benchmark(data, name):
    tr, va, te = data
    problem = PreparedTasks(*tr)
    models = {}
    def candidate(method, W, hp):
        er, auc = metrics(*va, W)
        key = (er - auc, er)
        if method not in models or key < models[method][0]:
            models[method] = (key, W, hp, er, auc)

    betas = (.01, .1) if name == 'fashion' else (.1, 1.)
    for beta in betas:
        w = problem.stl(beta=beta, max_iter=50)
        candidate('STL', w, (0., 0., beta))
    # Use the largest STL penalty as the common, fixed warm start.
    for hp in GRIDS[name]:
        h = problem.fit(*hp, init=w, max_iter=50)
        candidate('HTEMTL', h.W, hp)
        for hidden, method in [(True, 'pHTEMTL'), (False, 'pHTEMTL-L0')]:
            # The terminal optimum has the same W in both variants.
            # Redistribute the entire Z/L spectral mass to Z for L=0.
            if not hidden:
                start = replace(h, Z=(2*h.Z[0],), L=(np.zeros_like(h.L[0]),))
            else:
                start = h
            p = problem.fit(*hp, depth=2, hidden=hidden, init=start, max_iter=50)
            candidate(method, p.W, hp)
    results = []
    for method, (_, W, hp, er, auc) in models.items():
        results.append([method, *hp, er, auc, *metrics(*te, W)])
    return results


GRIDS = {'fashion': [(.1, .1, .01), (.1, .1, .1)],
         'cifar': [(.1, .1, .1), (.3, .2, .1)],
         'awa': [(.1, .1, .1), (1., 1., .1)]}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=tuple(GRIDS))
    parser.add_argument('folder', type=Path)
    parser.add_argument('--trials', type=int, default=10)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    name = args.name
    if name == 'awa':
        from experiments.images.awa import animals
        pools = animals(args.folder)
        trial = awa_trial
    elif name == 'cifar':
        pools = cifar_pool(load_images(args.folder, name))
        trial = cifar_trial
    else:
        pools = load_images(args.folder, name)
        def trial(p, seed):
            return image_trial(p, name, seed, norm=True, power=.2)

    with open(args.out or f'{name}.csv', 'w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['seed', 'model', 'lambda', 'gamma', 'beta', 'val_er', 'val_auc',
                      'er', 'auc'])
        for seed in range(args.trials):
            start = time.perf_counter()
            rows = benchmark(trial(pools, seed), name)
            out.writerows([[seed] + row for row in rows])
            f.flush()
            print(name, seed, 'seconds', round(time.perf_counter()-start, 2),
                  np.round([row[-2:] for row in rows], 5), flush=True)


if __name__ == '__main__':
    main()
