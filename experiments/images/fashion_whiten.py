"""Paired Fashion-MNIST evaluation without pooled class-label features."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
from time import process_time

import numpy as np

from experiments.images.fashion_features import encode, project
from htemtl.model import PreparedTasks, metrics
from experiments.images.image_experiment import load_images, pairs, tasks


def models(tr, va):
    """Frozen settings from training-pool pilots, plus a validation-tuned STL."""
    problem = PreparedTasks(*tr)
    starts = [problem.stl(beta=b, max_iter=50) for b in (.01, .1, 1., 10.)]
    scores = [metrics(*va, w) for w in starts]
    best = min(range(len(scores)), key=lambda i: scores[i][0]-scores[i][1])
    yield "STL", starts[best], (0., 0., (.01, .1, 1., 10.)[best])
    warm = starts[1]
    hp = (.3, .3, .01)
    h = problem.fit(*hp, init=warm, max_iter=50)
    yield "HTEMTL", h.W, hp
    hp = (.1, .1, .1)
    pre = problem.fit(*hp, init=warm, max_iter=50)
    yield "pretrain", pre.W, hp
    # Give both branches the identical predictor and total spectral mass.
    no_hidden = replace(pre, Z=(2*pre.Z[0],), L=(np.zeros_like(pre.L[0]),))
    for enable, start in [(True, pre), (False, no_hidden)]:
        p = problem.fit(*hp, depth=2, hidden=enable, max_iter=50, init=start)
        yield "pHTEMTL" if enable else "pHTEMTL-L0", p.W, hp


def evaluate(folder, seeds):
    (x, y), (z, w) = load_images(folder, 'fashion')
    # The encoder is per-image and has no fitted parameters.
    held = encode(z)
    for seed in seeds:
        tr, va, te = pairs(y, w, 10, 100, np.random.default_rng(seed))
        clock = process_time()
        train = encode(x[tr.ravel()])
        a, b = project(train, held, temperature=7., whitening=.48)
        blocks = tasks([a.reshape(45, 20, 128), b[va], b[te]])
        prepared = process_time() - clock
        clock = process_time()
        fitted = list(models(*blocks[:2]))
        elapsed = process_time() - clock
        for name, W, hp in fitted:
            yield [seed, name, *hp, *metrics(*blocks[1], W), *metrics(*blocks[2], W),
                   prepared, elapsed]


def development(folder):
    """Replay the final spectral and regularization grid on training images."""
    (x, y), _ = load_images(folder, 'fashion')
    for seed in (2394, 2395, 2396):
        tr, va, _ = pairs(y[:44000], y[44000:], 10, 100, np.random.default_rng(seed))
        ids, idx = np.unique(va, return_inverse=True)
        left, right = encode(x[tr.ravel()]), encode(x[44000:][ids])
        for t in (4., 7.):
            for power in (.33, .48):
                a, b = project(left, right, temperature=t, whitening=power)
                train, valid = tasks([a.reshape(45, 20, -1), b[idx.reshape(va.shape)]])
                prob = PreparedTasks(*train)
                w = prob.stl(.1, 50)
                for hp in ((.1,.1,.01), (.3,.3,.01), (.3,.1,.01), (.1,.15,.001),
                           (.1,.1,.1), (1.,1.,.01), (.05,.1,.01), (.2,.15,.005)):
                    h = prob.fit(*hp, init=w, max_iter=50)
                    p = prob.fit(*hp, depth=2, init=h, max_iter=50)
                    yield [seed, t, power, *hp, *metrics(*valid, h.W), *metrics(*valid, p.W)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--development', action='store_true')
    parser.add_argument('-o', type=Path)
    args = parser.parse_args()
    if args.development:
        target = 'fashion_whiten_dev.csv'
        fields = ['seed','temperature','whitening','lambda','gamma','beta',
                  'validation_er','validation_auc','deep_validation_er','deep_validation_auc']
        rows = development(args.folder)
    else:
        target = 'fashion_whiten.csv'
        fields = ['seed','model','lambda','gamma','beta','val_er','val_auc','er','auc',
                  'feature_cpu_s','all_models_cpu_s']
        rows = evaluate(args.folder, [*range(10), *range(60, 70)])
    with (args.o or Path(target)).open('w', newline='') as output:
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(fields)
        for row in rows:
            writer.writerow(row)
            output.flush()
