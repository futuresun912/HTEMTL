"""Within-school regression with common feature coordinates and compact maps."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
from time import process_time

import numpy as np

from htemtl.model import FactorMap, PreparedTasks, _prepare
from experiments.school.school import fold, load_school, trial


PENALTIES = ((1., 1., .01), (1., 1., .1), (1.5, 2., .05))
STEPS = 18
MAIN = ("STL", "HTEMTL", "pHTEMTL")
ABLATION = "pHTEMTL-L0"


class WithinSchool:
    """Training-only task offsets, standardization and coordinate compression.

    The columns of projection take centered raw features into a single
    reduced basis. Use raw_parameters() to score in the original units.
    """
    def __init__(self, x, y, *, floor=.3, compress=True):
        if not np.isfinite(floor) or floor <= 0.:
            raise ValueError("Expected a positive finite scale floor")
        xs, ys = _prepare(x, y, regression=True)
        sizes = np.array(list(map(len, xs)))
        self.sizes = sizes
        index = np.r_[0, sizes.cumsum()[:-1]]
        a, b = np.vstack(xs), np.concatenate(ys)
        self.xmean = np.add.reduceat(a, index, axis=0) / sizes[:, None]
        self.ymean = np.add.reduceat(b, index) / sizes
        sx = a.std(axis=0).clip(min=floor)
        self.sy = max(b.std(), np.finfo(float).eps)
        a -= np.repeat(self.xmean, sizes, axis=0)
        a /= sx
        b -= np.repeat(self.ymean, sizes)
        b /= self.sy
        if compress:
            gram = a.T @ a
            values, vectors = np.linalg.eigh(gram)
            keep = values > np.finfo(float).eps * max(a.shape) * values[-1]
            if not keep.any():
                raise ValueError("No within-task variation in the training designs")
            basis = vectors[:, keep]
            a = a @ basis
        else:
            basis = np.eye(len(sx))
        self.projection = basis / sx[:, None]
        self.tasks = PreparedTasks(np.split(a, index[1:]), np.split(b, index[1:]),
                                   regression=True)
        # Reference model with one common slope and separate school intercepts.
        self.gram = a.T @ a / len(a)
        self.xy = a.T @ b / len(a)

    def reweighted(self, power=.5):
        """Reuse the centered fold for task weights proportional to n**power."""
        if not np.isscalar(power) or not np.isfinite(power) or not 0. <= power <= 1.:
            raise ValueError("Expected a power between zero and one")
        weights = self.sizes**float(power)
        return self.tasks.reweighted(weights / weights.mean())

    def raw_parameters(self, weights):
        if weights.shape != self.tasks.loss.shape:
            raise ValueError("Expected reduced features by schools")
        slopes = self.sy * (self.projection @ weights)
        offsets = self.ymean - np.einsum("td,dt->t", self.xmean, slopes)
        return slopes, offsets

    def pooled(self, beta):
        if not np.isfinite(beta) or beta <= 0:
            raise ValueError("Expected a positive finite penalty")
        w = np.linalg.solve(self.gram + beta*np.eye(len(self.gram)), self.xy)
        return np.broadcast_to(w[:, None], self.tasks.loss.shape)


def no_hidden(shallow):
    """Use the equivalent observed-only split of the shallow terminal map."""
    z = shallow.Z[0]
    empty = shallow.W[:, :0]
    return replace(shallow, Z=(FactorMap(2*z.left, z.right),),
                   L=(FactorMap(empty, empty),))


def candidates(data, *, controls=True, selected=None, power=None):
    """Fit requested candidates, sharing one shallow solution per setting."""
    def need(name, hp):
        return selected is None or hp in selected.get(name, ())

    p = data.tasks if power is None else data.reweighted(power)
    start = p.stl(beta=.1)
    for beta in (.01, .1, 1.):
        hp = (0., 0., beta)
        if need("STL", hp):
            yield "STL", hp, start if beta == .1 else p.stl(beta=beta)
    if controls:
        for beta in (.001, .01, .1):
            hp = (0., 0., beta)
            if need("pooled", hp):
                yield "pooled", hp, data.pooled(beta)
    opts = dict(max_iter=STEPS, compact=True)
    for hp in PENALTIES:
        which = ("HTEMTL", "pHTEMTL", ABLATION) if controls else ("HTEMTL", "pHTEMTL")
        if not any(need(name, hp) for name in which):
            continue
        h = p.fit(*hp, init=start, **opts)
        if need("HTEMTL", hp):
            yield "HTEMTL", hp, h.W
        if need("pHTEMTL", hp):
            yield "pHTEMTL", hp, p.fit(*hp, init=h, depth=2, **opts).W
        if controls and need(ABLATION, hp):
            d = p.fit(*hp, init=no_hidden(h), depth=2, hidden=False, **opts)
            yield ABLATION, hp, d.W


def scores(data, evaluation, w):
    xs, ys = evaluation
    slopes, offsets = data.raw_parameters(w)
    residual = np.concatenate([a @ v + intercept - b for a, b, v, intercept
                               in zip(xs, ys, slopes.T, offsets, strict=True)])
    return np.sqrt(np.mean(residual**2)), np.abs(residual).mean()


def choose(training, *, controls=True):
    errors = {}
    for i in range(10):
        fit_rows, validation = fold(training, i)
        data = WithinSchool(*fit_rows)
        for name, hp, w in candidates(data, controls=controls):
            rmse = scores(data, validation, w)[0]
            errors.setdefault(name, {}).setdefault(hp, []).append(rmse)
    means = {name: {hp: np.mean(v) for hp, v in group.items()} for name, group in errors.items()}
    best = {name: min(group, key=group.get) for name, group in means.items()}
    return best, means


def run(args):
    path, seed = args
    training, test = load_school(path, seed)
    best, means = choose(training)
    data = WithinSchool(*training)
    selected = {key: {hp} for key, hp in best.items()}
    selected[ABLATION].add(best["pHTEMTL"])
    result = []
    for name, hp, weights in candidates(data, selected=selected):
        rmse, mae = scores(data, test, weights)
        if hp == best[name]:
            result.append([seed, name, *hp, means[name][hp], rmse, mae])
        if name == ABLATION and hp == best["pHTEMTL"]:
            result.append([seed, "pHTEMTL-L0-matched", *hp, means[name][hp], rmse, mae])
    return result


def study(path):
    for seed in (309, *range(310, 320)):
        order = (("v5", trial), ("centered", run))
        for label, method in order[::-1] if seed % 2 else order:
            t = process_time()
            rows = method((path, seed))
            elapsed = process_time() - t
            if seed == 309:  # discarded warm-up
                continue
            for i, m, a, b, c, cv, rmse, mae in rows:
                yield dict(seed=i, pipeline=label, model=m, lam=a, gamma=b, beta=c,
                           cv_rmse=cv, rmse=rmse, mae=mae, suite_cpu_s=elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    with args.o.open("w", newline="") as stream:
        for i, row in enumerate(study(args.path)):
            if not i:
                writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
