"""Matched-setting depth and hidden-task ablations on the image benchmarks."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import csv

import numpy as np

from experiments.images.awa import animals
from htemtl.model import fit, metrics, stl
from experiments.images.image_experiment import awa_trial, cifar_pool, cifar_trial, load_images


def sweep(tr, te, hp):
    # Fixed parameters across depths. Do not read the scores to change depth.
    w = stl(*tr, beta=1., max_iter=50)
    h = fit(*tr, *hp, init=w, max_iter=50)
    h0 = replace(h, Z=(2*h.Z[0],), L=(np.zeros_like(h.L[0]),))
    yield 1, 1, *metrics(*te, h.W)
    yield 1, 0, *metrics(*te, h0.W)
    for depth in [2, 3, 4]:
        for hidden in [True, False]:
            p = fit(*tr, *hp, depth=depth, init=h if hidden else h0,
                    max_iter=50, hidden=hidden)
            yield depth, int(hidden), *metrics(*te, p.W)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=['awa', 'cifar'])
    parser.add_argument('folder', type=Path)
    parser.add_argument('--trials', type=int, default=10)
    args = parser.parse_args()
    if args.name == 'awa':
        pools, trial, hp = animals(args.folder), awa_trial, (.1, .1, .1)
    else:
        pools = cifar_pool(load_images(args.folder, 'cifar'))
        trial, hp = cifar_trial, (.3, .2, .1)
    with open(f'{args.name}_ablation.csv', 'w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['seed', 'depth', 'hidden', 'er', 'auc'])
        for seed in range(args.trials):
            tr, _, te = trial(pools, seed)
            out.writerows([[seed, *row] for row in sweep(tr, te, hp)])
            f.flush()
            print(args.name, seed, flush=True)


if __name__ == '__main__':
    main()
