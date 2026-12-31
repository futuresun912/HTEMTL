"""Optional training-only subspace warm start for the synthetic benchmark.

The initializer is an extension. Report it separately to distinguish transfer
during initialization from subsequent fitting of the published objectives.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from htemtl.model import _Loss, _minimize, fit, metrics, stl
from experiments.synthetic.synthetic import grouping, synthetic


def cosine(W):
    unit = W / np.maximum(np.linalg.norm(W, axis=0), 1.e-12)
    return unit.T @ unit


def lrr(W):
    """Shape interaction matrix. Remove roundoff when the projector is I."""
    _, s, vt = np.linalg.svd(W, full_matrices=False)
    rank = np.count_nonzero(s > max(W.shape) * np.finfo(float).eps * s[0])
    return np.eye(W.shape[1]) if rank == W.shape[1] else vt[:rank].T @ vt[:rank]


def precision(W, threshold, scale, floor, soft):
    """Regularize a task cosine estimate into a positive-definite precision."""
    corr = cosine(W)
    if soft:
        cov = scale * np.sign(corr) * np.maximum(np.abs(corr) - threshold, 0.)
    else:
        cov = scale * corr * (np.abs(corr) > threshold)
    np.fill_diagonal(cov, 1.)
    s, v = np.linalg.eigh(cov)
    return (v / np.maximum(s, floor)) @ v.T


def initialize(X, y, W, graph, beta=.01):
    """One graph-regularized logistic fit, used only to initialize W_1."""
    P = precision(W, *graph)
    loss = _Loss(X, y, False)

    def objective(z):
        weight = z.reshape(W.shape)
        value, grad = loss(weight)
        penalty = beta * (weight @ P)
        return value + .5 * np.sum(weight*penalty), (grad + penalty).ravel()

    return _minimize(objective, W, 45).x.reshape(W.shape)


# Candidate families fixed after validation pilots on seeds 420-424.
GRAPHS = [(.15, 1.8, .01, False), (.17, 1.7, .05, False), (.10, 2.4, .04, True)]
SHALLOW = [(.15, .25, .01), (.3, .2, .005), (.08, .2, .003)]
PROGRESSIVE = [(.3, .2, .005, 1.), (.3, .2, .005, .5), (.15, .25, .01, 1.)]


def trial(seed):
    tr, va, te, _ = synthetic(seed)

    def score(W):
        er, auc = metrics(*va, W)
        return er - auc

    ridge = stl(*tr, beta=.01)
    starts = {(i, b): initialize(*tr, ridge, graph, beta=b)
              for i, graph in enumerate(GRAPHS) for b in (.01, .02)}
    start_hp = min(starts, key=lambda hp: score(starts[hp]))
    start = starts[start_hp]
    shallow = {hp: fit(*tr, *hp, init=start, max_iter=5) for hp in SHALLOW}
    deep = {hp: fit(*tr, *hp[:3], phi=hp[3], depth=2, init=shallow[hp[:3]],
                    max_iter=14) for hp in PROGRESSIVE}
    h_hp = min(shallow, key=lambda hp: score(shallow[hp].W))
    p_hp = min(deep, key=lambda hp: score(deep[hp].W))
    h, p = shallow[h_hp], deep[p_hp]
    no_hidden = {hp: fit(*tr, *hp, init=start, hidden=False, max_iter=5)
                 for hp in dict.fromkeys([h_hp, p_hp[:3]])}
    p0 = fit(*tr, *p_hp[:3], phi=p_hp[3], depth=2, hidden=False,
             init=no_hidden[p_hp[:3]], max_iter=14)
    rows = []

    def record(name, hp, W, Z):
        rows.append([seed, name, *start_hp, *hp, *metrics(*te, W),
                     grouping(Z[0]), grouping(Z[-1])])

    record("STL-LRR", (0., 0., .01, 1.), ridge, [lrr(ridge)])
    record("STL-cosine", (0., 0., .01, 1.), ridge, [cosine(ridge)])
    record("initializer", (0., 0., start_hp[1], 1.), start, [cosine(start)])
    record("HTEMTL", (*h_hp, 1.), h.W, h.Z)
    record("HTEMTL-L0", (*h_hp, 1.), no_hidden[h_hp].W, no_hidden[h_hp].Z)
    record("pHTEMTL", p_hp, p.W, p.Z)
    record("pHTEMTL-L0", p_hp, p0.W, p0.Z)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", default="subspace.csv")
    args = parser.parse_args()
    results = {}
    with open(args.out, "w", newline="") as output, ProcessPoolExecutor(args.jobs) as pool:
        writer = csv.writer(output)
        writer.writerow(["seed", "model", "graph_index", "init_beta", "lambda", "gamma",
                         "beta", "phi", "er", "auc", "pair_auc_first", "pair_auc_last"])
        for rows in pool.map(trial, range(args.trials)):
            writer.writerows(rows)
            output.flush()
            for row in rows:
                results.setdefault(row[1], []).append(row[-4:])
    for model, values in results.items():
        for block in (values[:10], values[10:], values):
            if len(block) > 1:
                print(model, len(block), np.mean(block, 0), np.std(block, 0, ddof=1))


if __name__ == "__main__":
    main()
