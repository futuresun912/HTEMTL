"""CIFAR-10 with signed orientation pooling and partial whitening."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
from time import process_time

import numpy as np

from experiments.images.descriptors import _pool, _unit, encode
from htemtl.model import FactorMap, PreparedTasks, metrics
from experiments.images.image_experiment import _batch, load_images, pairs, pca


def _signed(raw, bins):
    """Signed angular votes and Gaussian spatial interpolation on an 8x8 grid."""
    x = raw.reshape(-1, 3, 32, 32).astype(np.float32) / 255.
    n = len(x)
    gray = x.mean(axis=1)
    gray /= gray.std(axis=(1, 2), keepdims=True).clip(min=.05)
    dy, dx = np.gradient(gray, axis=(1, 2))
    mag = np.hypot(dy, dx).ravel()
    angle = np.arctan2(dy, dx).ravel() * (bins / (2*np.pi))
    left = np.floor(angle)
    delta = angle - left
    low = left.astype(np.int32)
    base = np.arange(n*1024, dtype=np.int32)*bins
    votes = np.zeros(n*1024*bins, dtype=np.float32)
    votes[base + low % bins] = (1-delta)*mag
    votes[base + (low+1) % bins] = delta*mag
    pos = np.arange(32, dtype=np.float32)
    cells = np.exp(-.5*((pos[::4, None]+1.5-pos)/1.6)**2)
    cells[cells < 1.e-18] = 0.
    cells /= cells.sum(axis=1, keepdims=True)
    vertical = cells @ votes.reshape(n, 32, 32*bins)
    hist = cells @ vertical.reshape(n, 8, 32, bins)
    hist /= hist.sum(axis=-1, keepdims=True) + .03
    np.sqrt(hist, out=hist)
    flip = np.take(hist[:, :, ::-1], (bins//2 - np.arange(bins)) % bins, axis=-1)
    avg = x.reshape(n, 3, 8, 4, 8, 4).mean(axis=(3, 5))
    avg -= avg.mean(axis=(1, 2, 3), keepdims=True)
    u = 2*x[:, 0] - x[:, 1] - x[:, 2]
    v = np.sqrt(np.float32(3.))*(x[:, 1]-x[:, 2])
    hue = _pool(np.arctan2(v, u)*(4/np.pi), 8, 8)(np.hypot(u, v)).reshape(n, 4, 4, 8)

    def mix(a, b):
        return _unit((a + .65*b).reshape(n, -1))
    return np.hstack([mix(hist, flip), .22*mix(avg, avg[:, :, :, ::-1]),
                      .45*mix(hue, hue[:, :, ::-1])])


def signed(raw, bins=12):
    if (raw.ndim != 2 or not len(raw) or raw.shape[1] != 3072
            or raw.dtype.kind not in "uif" or not np.isfinite(raw).all()
            or raw.min() < 0 or raw.max() > 255 or bins not in (12, 16)):
        raise ValueError("Use 3072 RGB pixels per row in [0,255], 12 or 16 bins")
    out = np.empty((len(raw), 64*bins+320), np.float32)
    for i in range(0, len(raw), 64):
        out[i:i+64] = _signed(raw[i:i+64], int(bins))
    return out


def prepare(embedded, ids, fraction):
    """Return a fold plus the affine parameters for all task scores."""
    if (ids.ndim != 2 or not ids.size or ids.shape[1] % 2 or not 0 <= fraction <= 1
            or ids.dtype.kind not in 'iu' or ids.min() < 0 or ids.max() >= len(embedded)):
        raise ValueError("Expected one balanced training block per task")
    x = embedded[ids]
    center = x.mean(1)*fraction
    x -= center[:, None]
    scale = np.sqrt((x**2).mean((1, 2))).clip(min=1.e-12)
    labels = np.tile(np.repeat([1., -1.], ids.shape[1]//2), (len(ids), 1))
    train = np.ones((*ids.shape, x.shape[2]+1))
    train[:, :, :-1] = x / scale[:, None, None]
    return PreparedTasks(train, labels), center, scale


def score(held, ids, center, scale, w):
    """Push task-specific normalizations into linear scores before gathering."""
    y = np.tile(np.repeat([1., -1.], ids.shape[1]//2), (len(ids), 1))
    s = (held @ w[:-1] - (w[:-1].T*center).sum(1))/scale + w[-1]
    return metrics(s[ids, np.arange(len(ids))[:, None], None], y, np.ones((1, len(ids))))


HP = (.3, .2, .1)


def fit_all(fold, controls=True):
    initial = fold.stl(1., 30)
    h = fold.fit(*HP, init=initial, max_iter=25, compact=True)
    p = fold.fit(*HP, depth=2, init=h, max_iter=25, compact=True)
    yield 'HTEMTL', h.W
    yield 'pHTEMTL', p.W
    if controls:
        z = h.Z[0]
        empty = h.W[:, :0]
        init = replace(h, Z=(FactorMap(2*z.left, z.right),), L=(FactorMap(empty, empty),))
        null = fold.fit(*HP, depth=2, init=init, max_iter=25, compact=True, hidden=False)
        yield 'pHTEMTL-L0', null.W
        yield 'STL', fold.stl(.1, 30)


def develop(folder):
    x, y = _batch(folder/'data_batch_1',
                  '54636561a3ce25bd3e19253c6b0d8538147b0ae398331ac4a2d86c6d987368cd')
    for bins in (12, 16):
        feat = signed(x, bins)
        for seed in range(7151, 7154):
            rng = np.random.default_rng(seed)
            tr = np.concatenate([rng.choice(np.flatnonzero(y == c), 675, replace=False)
                                 for c in range(10)])
            va = np.setdiff1d(np.arange(len(y)), tr)
            it, iv, _ = pairs(y[tr], y[va], 75, 120, rng)
            a, b, e = pca(feat[tr], feat[va], 210)
            for power in (.15, .25, .35):
                divisor = (e/e.mean())**power
                for q in (0., 1.):
                    fold, mu, sd = prepare(a/divisor, it, q)
                    _, w = list(fit_all(fold, controls=False))[-1]
                    er, auc = score(b/divisor, iv, mu, sd, w)
                    yield dict(seed=seed, bins=bins, power=power, fraction=q,
                               val_er=er, val_auc=auc)


def write(path, rows):
    with path.open("w", newline="") as f:
        for i, row in enumerate(rows):
            if i == 0:
                out = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                out.writeheader()
            out.writerow(row)
            f.flush()


SELECTED = (16, .15, 1.)


def choose(rows):
    trials = {(b, p, q): {} for b in (12, 16) for p in (.15, .25, .35) for q in (0., 1.)}
    for row in rows:
        config = int(row["bins"]), float(row["power"]), float(row["fraction"])
        seed = int(row["seed"])
        er, auc = float(row["val_er"]), float(row["val_auc"])
        if (config not in trials or seed in trials[config] or seed not in range(7151, 7154)
                or not 0. <= er <= 1. or not 0. <= auc <= 1.):
            raise ValueError("Unexpected validation record")
        trials[config][seed] = er - auc
    if any(len(v) != 3 for v in trials.values()):
        raise ValueError("Incomplete development grid")
    return min(trials, key=lambda c: sum(trials[c].values()))


def embedding(train, held, recipe):
    if recipe == "unsigned":
        a, b, _ = pca(encode(train, True), encode(held, True), 210)
        return a, b, 1.
    bins, power, q = SELECTED
    a, b, e = pca(signed(train, bins), signed(held, bins), 210)
    divisor = (e/e.mean())**power
    return a/divisor, b/divisor, q


def compare(folder, seeds=range(430, 440)):
    (x, y), (z, w) = load_images(folder, "cifar")
    rng = np.random.default_rng(17)
    pool = np.concatenate([rng.choice(np.flatnonzero(y == i), 900, replace=False)
                           for i in range(10)])
    data = {}
    for recipe in ("unsigned", "signed"):
        start = process_time()
        result = embedding(x[pool], z, recipe)
        data[recipe] = (*result, process_time()-start)
    for seed in seeds:
        tr, va, te = pairs(y[pool], w, 100, 400, np.random.default_rng(seed))
        for recipe in list(data)[::1 if seed % 2 else -1]:
            a, b, q, once = data[recipe]
            begin = process_time()
            fold, mu, sd = prepare(a, tr, q)
            fits = list(fit_all(fold))
            train_time = process_time()-begin
            for model, weights in fits:
                er, auc = score(b, te, mu, sd, weights)
                yield dict(seed=seed, pipeline=recipe, model=model, er=er, auc=auc,
                           once_cpu_s=once, fit_cpu_s=train_time)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('-o', type=Path, required=True)
    parser.add_argument('--development', action='store_true')
    args = parser.parse_args()
    write(args.o, (develop if args.development else compare)(args.folder))
