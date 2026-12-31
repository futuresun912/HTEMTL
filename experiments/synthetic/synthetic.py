"""Generate the Section 6.2 classification problem."""
import numpy as np


def synthetic(seed):
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.normal(size=(150, 150)))
    mats = []
    start = 0
    for dim in [3, 4, 4, 5]:
        coeff = rng.uniform(-.5, .5, (dim, dim + 1))
        mats.append(basis[:, start:start+dim] @ coeff)
        start += dim
    truth = np.column_stack(mats)

    def draw(n):
        x = rng.normal(size=(20, n, 150))
        y = (x @ truth.T[..., None])[..., 0] + .1 * rng.normal(size=(20, n))
        return x, np.sign(y)

    return draw(200), draw(100), draw(100), truth


from htemtl.model import fit, metrics, stl
from scipy.stats import rankdata

GRID = [(.15, .25, .01), (.33, .33, .012), (.07, .18, .008),
        (.2, .27, .01), (.1, .17, .01)]
RIDGE = [1.e-5, 1.e-4, .001, .01, .1, 1.]


def grouping(z):
    # Pair AUC excludes diagonal and mirrored entries. True groups used for
    # diagnostics only, never for initialization, fitting or model selection.
    i, j = np.triu_indices(len(z), 1)
    group = np.repeat(np.arange(4), [4, 5, 5, 6])
    pos = group[i] == group[j]
    score = (abs(z[i, j]) + abs(z[j, i])) / 2
    n = pos.sum()
    return (rankdata(score)[pos].sum() - n*(n+1)/2) / (n*(len(pos)-n))


def tune(train, val):
    def score(W):
        er, auc = metrics(*val, W)
        return er - auc

    ridge = {b: stl(*train, beta=b) for b in RIDGE}
    b = min(ridge, key=lambda key: score(ridge[key]))
    shallow, deep = {}, {}
    for hp in GRID:
        h = fit(*train, *hp, init=ridge[.01])
        p = fit(*train, *hp, depth=2, max_iter=40, init=h)
        shallow[hp], deep[hp] = h, p
    h_hp = min(shallow, key=lambda key: score(shallow[key].W))
    p_hp = min(deep, key=lambda key: score(deep[key].W))
    return b, h_hp, p_hp, ridge[b], shallow[h_hp], deep[p_hp]


def trial(args):
    seed, refit = args
    tr, va, te, _ = synthetic(seed)
    beta, h_hp, p_hp, w, h, p = tune(tr, va)
    rows = []

    def record(n, name, hp, W, z):
        rows.append([seed, n, name, *hp, *metrics(*te, W), grouping(z)])

    for n in ([200, 300] if refit else [200]):
        if n == 300:  # Extra experiment only. Never use this as a paper match.
            tr = tuple(np.concatenate((a, b), axis=1) for a, b in zip(tr, va))
            w = stl(*tr, beta=beta)
            init = stl(*tr, beta=.01)
            h = fit(*tr, *h_hp, init=init)
            base = h if h_hp == p_hp else fit(*tr, *p_hp, init=init)
            p = fit(*tr, *p_hp, depth=2, max_iter=40, init=base)
        # Same hyperparameters and training budget for each ablation.
        init = stl(*tr, beta=.01)
        h0 = fit(*tr, *h_hp, init=init, hidden=False)
        pre = h0 if h_hp == p_hp else fit(*tr, *p_hp, init=init, hidden=False)
        p0 = fit(*tr, *p_hp, depth=2, max_iter=40, init=pre, hidden=False)
        unit = w / np.maximum(np.linalg.norm(w, axis=0), 1.e-12)
        record(n, 'STL', (0., 0., beta), w, unit.T @ unit)
        record(n, 'HTEMTL', h_hp, h.W, h.Z[0])
        record(n, 'HTEMTL-L0', h_hp, h0.W, h0.Z[0])
        record(n, 'pHTEMTL', p_hp, p.W, p.Z[-1])
        record(n, 'pHTEMTL-L0', p_hp, p0.W, p0.Z[-1])
    return rows


def main():
    import argparse
    import csv
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", default="synthetic.csv")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    results = {}
    with open(args.out, "w", newline="") as output, ProcessPoolExecutor(args.jobs) as pool:
        writer = csv.writer(output)
        writer.writerow(["seed", "train_n", "model", "lambda", "gamma", "beta",
                         "er", "auc", "pair_auc"])
        for rows in pool.map(trial, [(i, args.refit) for i in range(args.trials)]):
            writer.writerows(rows)
            output.flush()
            for row in rows:
                results.setdefault((row[1], row[2]), []).append(row[-3:])
    for model, values in results.items():
        print(model, np.mean(values, 0), np.std(values, 0, ddof=1))


if __name__ == "__main__":
    main()
