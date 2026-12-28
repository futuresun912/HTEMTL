"""School exam regression using the MALSAR data/school.mat format."""
import numpy as np
from scipy.io import loadmat

from htemtl import PreparedTasks, metrics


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


def candidates(train, selected=None):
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
        if shallow or deep:
            h = problem.fit(*hp, max_iter=40, init=warm)
            if shallow:
                yield "HTEMTL", hp, h.W
            if deep:
                yield "pHTEMTL", hp, problem.fit(*hp, max_iter=40, init=h, depth=2).W


def trial(args):
    path, seed = args
    train, test = load_school(path, seed)
    validation = {}
    for i in range(10):
        tr, va, scale = transform(*fold(train, i), partial=.6)
        for name, hp, w in candidates(tr):
            scores = validation.setdefault(name, {}).setdefault(hp, [])
            scores.append(scale * metrics(*va, w, regression=True)[0])
    best = {k: min(h, key=lambda hp: np.mean(h[hp])) for k, h in validation.items()}
    tr, te, scale = transform(train, test, partial=.6)
    rows = []
    for name, hp, w in candidates(tr, best):
        rmse, mae = metrics(*te, w, regression=True)
        rows.append([seed, name, *hp, np.mean(validation[name][hp]), rmse*scale, mae*scale])
    return rows


def main():
    import argparse
    import csv
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", default="school.csv")
    args = parser.parse_args()
    results = {}
    with open(args.out, 'w', newline='') as output, ProcessPoolExecutor(args.jobs) as pool:
        writer = csv.writer(output)
        writer.writerow(["seed", "model", "lambda", "gamma", "beta", "cv_rmse", "rmse", "mae"])
        for rows in pool.map(trial, [(args.path, i) for i in range(args.trials)]):
            writer.writerows(rows)
            output.flush()
            for row in rows:
                results.setdefault(row[1], []).append(row[-2:])
    for model, values in results.items():
        print(model, np.mean(values, 0), np.std(values, 0, ddof=1))


if __name__ == "__main__":
    main()
