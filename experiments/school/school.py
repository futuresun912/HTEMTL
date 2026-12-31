"""School exam regression using the MALSAR data/school.mat format."""
from dataclasses import replace

import numpy as np
from scipy.io import loadmat
from scipy.linalg import norm

from htemtl.model import PreparedTasks, _prepare, metrics


def load_school(path, seed):
    raw = loadmat(path)
    rng = np.random.default_rng(seed)
    X = [np.asarray(a, float) for a in raw['X'].ravel()]
    y = [np.asarray(a, float).ravel() for a in raw['Y'].ravel()]
    orders = [rng.permutation(len(a)) for a in X]
    tr = [s[:int(.75*len(s))] for s in orders]
    te = [s[int(.75*len(s)):] for s in orders]

    def select(indices):
        return ([a[i] for a, i in zip(X, indices)], [b[i] for b, i in zip(y, indices)])

    return select(tr), select(te)


def fold(training, i):
    folds = [np.array_split(np.arange(len(a)), 10) for a in training[0]]
    valid = [f[i] for f in folds]
    train = [np.concatenate(f[:i] + f[i+1:]) for f in folds]

    def select(indices):
        return tuple([a[s] for a, s in zip(group, indices)] for group in training)

    return select(train), select(valid)


def transform(train, evaluation, partial=0., floor=.4):
    X, y = train
    all_x, all_y = np.vstack(X), np.concatenate(y)
    mx, my = all_x.mean(0), all_y.mean()
    sx, sy = all_x.std(0).clip(min=floor), all_y.std()
    local_x = [partial * a.mean(0) + (1-partial)*mx for a in X]
    local_y = [partial * b.mean() + (1-partial)*my for b in y]

    def apply(data):
        xx = [(a-m)/sx for a, m in zip(data[0], local_x)]
        for a in xx:
            a[:, -1] = 1. - partial
        return xx, [(b-m)/sy for b, m in zip(data[1], local_y)]

    return apply(train), apply(evaluation), sy


# Each method uses the same folds and candidates. Selection is separate.
GRID = [(1., 1., .1), (1., 10., .01), (.3, .5, .05)]
RIDGE = [.01, .1, 1.]


def candidates(train, selected=None, *, ablate=False):
    """Share one fold's sufficient statistics. Refit only selected candidates."""
    problem = PreparedTasks(*train, regression=True)
    warm = problem.stl(beta=.1)
    for beta in RIDGE:
        hp = (0., 0., beta)
        if selected is None or hp == selected["STL"]:
            yield "STL", hp, warm if beta == .1 else problem.stl(beta=beta)
    for hp in GRID:
        shallow = selected is None or hp == selected["HTEMTL"]
        deep = selected is None or hp == selected["pHTEMTL"]
        need_control = ablate and (selected is None or hp == selected["pHTEMTL_no_L"])
        if shallow or deep:
            h = problem.fit(*hp, max_iter=40, init=warm)
            if shallow:
                yield "HTEMTL", hp, h.W
            if deep:
                yield "pHTEMTL", hp, problem.fit(*hp, max_iter=40, init=h, depth=2, compact=True).W
        if need_control:
            if shallow or deep:
                # At depth one the fitted predictor is invariant to the
                # terminal split. Move both halves of its shrinkage to Z.
                observed = replace(h, Z=(2. * h.Z[0],), L=(np.zeros_like(h.L[0]),))
            else:
                observed = problem.fit(*hp, max_iter=40, init=warm, hidden=False)
            control = problem.fit(*hp, max_iter=40, init=observed, depth=2,
                                  hidden=False, compact=True)
            yield "pHTEMTL_no_L", hp, control.W


def _validation_rmse(validation, models):
    """Score the full grid together, preserving the pooled sample weights."""
    x, y = _prepare(*validation, regression=True)
    # Columns of each school's matrix are candidates. Use one product
    # per school, then a scaled BLAS norm per candidate (not per task).
    weights = np.stack([w for _, _, w in models], axis=0)
    if weights.shape[1:] != (x[0].shape[1], len(x)) or not np.isfinite(weights).all():
        raise ValueError("Invalid candidate weights")
    weights = np.ascontiguousarray(weights.transpose(2, 1, 0))
    rows = sum(map(len, y))
    residuals = np.empty((rows, len(models)))
    offset = 0
    for a, b, w in zip(x, y, weights):
        block = residuals[offset:offset+len(b)]
        np.matmul(a, w, out=block)
        block -= b[:, None]
        offset += len(b)
    residuals /= np.sqrt(rows)
    return [norm(r) for r in residuals.T]


def trial(args, *, ablate=False):
    path, seed = args
    train, test = load_school(path, seed)
    validation = {}
    for i in range(10):
        tr, va, scale = transform(*fold(train, i), partial=.6)
        models = list(candidates(tr, ablate=ablate))
        for (name, hp, _), rmse in zip(models, _validation_rmse(va, models)):
            scores = validation.setdefault(name, {}).setdefault(hp, [])
            scores.append(scale * rmse)
    best = {k: min(h, key=lambda hp: np.mean(h[hp])) for k, h in validation.items()}
    tr, te, scale = transform(train, test, partial=.6)
    rows = []
    for name, hp, w in candidates(tr, best, ablate=ablate):
        rmse, mae = metrics(*te, w, regression=True)
        rows.append([seed, name, *hp, np.mean(validation[name][hp]), rmse*scale, mae*scale])
    return rows


def main():
    import argparse
    import csv
    from functools import partial
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--ablate", action="store_true",
                        help="Also tune depth two without hidden maps on identical folds")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", default="school.csv")
    args = parser.parse_args()
    if min(args.trials, args.jobs) < 1 or args.first_seed < 0:
        parser.error("Choose positive trial and worker counts and a nonnegative seed")
    seeds = range(args.first_seed, args.first_seed + args.trials)
    results = {}
    with open(args.out, 'w', newline='') as output, ProcessPoolExecutor(args.jobs) as pool:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["seed", "model", "lambda", "gamma", "beta", "cv_rmse", "rmse", "mae"])
        for rows in pool.map(partial(trial, ablate=args.ablate), [(args.path, i) for i in seeds]):
            writer.writerows(rows)
            output.flush()
            for row in rows:
                results.setdefault(row[1], []).append(row[-2:])
    for model, values in results.items():
        print(model, np.mean(values, 0), np.std(values, 0, ddof=1))


if __name__ == "__main__":
    main()
