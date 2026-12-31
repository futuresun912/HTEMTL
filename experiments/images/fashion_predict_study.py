"""Compare all-task scores before and after composing the KPCA projection."""
from pathlib import Path
import argparse
import csv
from time import process_time

import numpy as np

from experiments.images.fashion_features import _kernel, _projection
from experiments.images.fashion_kernel import SELECTED, multiscale, shrink_tasks
from experiments.images.fashion_normalize import norm
from experiments.images.fashion_predict import _fit
from experiments.images.fashion_rank import PENALTY, RANK, fit_pair
from htemtl.model import PreparedTasks, metrics
from experiments.images.image_experiment import load_images, pairs


def reference(train):
    """Standard pipeline with the training KPCA basis cached for later use."""
    _, t, q = SELECTED
    origin = train.mean(0)
    anchors = train - origin
    radius = np.sqrt(np.mean(norm(anchors)**2))
    anchors *= (radius/norm(anchors))**.8
    a, mean, basis = _projection(anchors, RANK, t, whitening=.48)
    a = a.reshape(45, 20, -1)
    local = a.mean(1)*q
    scale = np.sqrt(((a-local[:, None])**2).mean((1, 2))).clip(min=1.e-12)
    problem = PreparedTasks(*shrink_tasks(a, fraction=q)[0])
    w = dict(fit_pair(problem, problem.stl(.1, 50), PENALTY))['pHTEMTL']

    def score(x):
        b = x - origin
        b *= (radius/norm(b))**.8
        k = _kernel(b, anchors, t)
        k -= mean
        k -= k.mean(1, keepdims=True)
        z = k @ basis
        return (z.astype(float) @ w[:-1] - (local.T*w[:-1]).sum(0))/scale + w[-1]

    return score


def study(folder):
    (x, y), (z, w) = load_images(folder, "fashion")
    held = multiscale(z)
    labels = np.tile(np.repeat([1., -1.], 10), (45, 1))
    for seed in range(299, 310):
        tr, _, te = pairs(y, w, 10, 100, np.random.default_rng(seed))
        sampled = multiscale(x[tr.ravel()])
        slow = reference(sampled)
        fast = _fit(sampled, labels, 2, RANK)
        costs, scores = {}, {}
        for key in (("composed", "basis") if seed % 2 else ("basis", "composed")):
            begin = process_time()
            scores[key] = slow(held) if key == "basis" else fast.predict_encoded(held)
            costs[key] = process_time() - begin
        if seed == 299:
            continue
        a, b = scores["basis"], scores["composed"]
        result = dict(seed=seed, queries=len(z), tasks=len(labels), basis_cpu_s=costs['basis'],
                      composed_cpu_s=costs['composed'], max_abs_delta=np.max(np.abs(a-b)),
                      changed_decisions=np.count_nonzero((a >= 0) != (b >= 0)))
        for name, score in scores.items():
            s = score[te, np.arange(len(te))[:, None]]
            target = np.tile(np.repeat([1., -1.], 100), (45, 1))
            result[name+'_er'], result[name+'_auc'] = metrics(s[:, :, None], target,
                                                               np.ones((1, 45)))
        yield result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("-o", required=True, type=Path)
    args = p.parse_args()
    with args.o.open("w", newline="") as f:
        for i, row in enumerate(study(args.folder)):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
