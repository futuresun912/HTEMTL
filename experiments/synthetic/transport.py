"""Training-only graph transport and calibrated terminal shrinkage.

Optional early-stopped HTE solver for the balanced Gaussian experiment.
Validation is only for development. The solver takes training data alone.
"""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments import RESULTS
from experiments.synthetic import anchored
from experiments.synthetic import refine
from htemtl.model import FactorMap, Model, PreparedTasks, _envelope, _terminal, metrics
from experiments.synthetic.subspace import cosine
from experiments.synthetic.synthetic import grouping, synthetic
from experiments.synthetic.task_updates import backtrack

LAM, BETA = 5.e-5, 1.5e-4
RATIO = 28.
SCALE = 1.25


def factors(w):
    """Economy SVD with a numerical rank check for this solver."""
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    if len(s) < w.shape[1] or s[-1] <= max(1.e-12, 1.e-9*s[0]):
        raise ValueError("Expected independent columns, use the general solver instead")
    return u, s, vt


def transport(w, mask):
    """Nearest predictor whose Gram equals (W.T @ W) * mask.

    mask is an average of co-membership matrices. Its diagonal is one
    and the Schur product preserves positive definiteness of the Gram.
    """
    u, s, vt = factors(w)
    root = (vt.T * s) @ vt
    g = (w.T @ w)*mask
    ev, vec = np.linalg.eigh(root @ g @ root)
    middle = (vec * np.sqrt(np.maximum(ev, 0.))) @ vec.T
    return (u @ vt) @ middle @ ((vt.T / s) @ vt)


def prepare(training):
    """Cache the weak graph start, the graph-refined posterior and its shift."""
    x, y = training
    if x.ndim != 3 or y.shape != x.shape[:2] or not np.isin(y, [-1, 1]).all():
        raise ValueError("Expected balanced binary tasks with signed labels")
    problem = PreparedTasks(*training)
    ridge = problem.stl()
    w = .45 * refine.posterior(training, refine.affinity(ridge, .20))
    u, s, vt = factors(w)
    pinv = (vt.T / s) @ u.T
    corr = cosine(ridge)
    mask = np.mean([anchored.membership(corr, t) for t in (.5, 1.5, 2.5)], axis=0)
    cov = 1.9 * corr * mask
    np.fill_diagonal(cov, 1.)
    alt = .45 * refine.posterior(training, refine.stabilize(cov))
    return problem.loss, w, pinv, alt, transport(alt, mask) - alt


def nuclear(operator):
    """Nuclear norm of a low-rank product via two thin QR factors."""
    left = np.linalg.qr(operator.left, mode="r")
    right = np.linalg.qr(operator.right, mode="r")
    return np.linalg.norm(left @ right.T, "nuc")


def solve(prepared, schedule, deep=True, hidden=True, ratio=RATIO):
    """One proposal and one base step, checked against the same objective."""
    loss, w, pinv, alt, shift = prepared
    mix, lr = schedule
    if (not np.isfinite([mix, lr, ratio]).all() or not 0 <= mix <= 1 or
            lr <= 0 or ratio <= 0):
        raise ValueError("Expected mix in [0,1] and positive step and ratio")
    gamma = LAM*ratio
    target = SCALE * (alt + mix*shift)
    if deep:
        eye = np.eye(w.shape[1])
        projection = pinv @ target
        residual = target - w @ projection
        dl = FactorMap(residual, pinv.T) if hidden else FactorMap(w[:, :0], w[:, :0])
        penalty = nuclear(dl) if hidden else 0.

    def profiled(q):
        data, grad = loss(q)
        reg, extra = _envelope(q, LAM, gamma)
        return data + reg, grad + extra

    def evaluate(base, rate):
        if not deep:
            q = base + rate*(target - w)
            value, grad = profiled(q)
            return value + .5*BETA*np.sum(q*q), grad + BETA*q, q, (), ()
        z = eye + rate*(projection - eye)
        l = FactorMap(rate*dl.left, dl.right)
        q = base @ z + l @ base
        value, grad = profiled(q)
        mismatch = base - q
        value += .5*LAM*np.sum(mismatch*mismatch) + .5*BETA*np.sum(base*base)
        value += gamma*(np.linalg.norm(z, "nuc") + rate*penalty)
        h = grad - LAM*mismatch
        grad = h @ z.T + l.right @ (l.left.T @ h) + BETA*base + LAM*mismatch
        return value, grad, q, (z,), (l,)

    first = evaluate(w, 0.)[0]
    rate, second = backtrack(first, lambda r: evaluate(w, r)[0])
    delta = lr*evaluate(w, rate)[1]
    step, _ = backtrack(second, lambda a: evaluate(w - a*delta, rate)[0])
    base = w - step*delta
    final, _, q, zs, ls = evaluate(base, rate)
    z, l = _terminal(q, LAM, gamma, hidden, compact=True)
    model = Model(q, zs + (z.dense(),), ls + (l,), base if deep else q, final,
                  int(rate > 0) + int(step > 0), False)
    return model, (first, second, final)


def alignment(validation, w, z):
    """Signed validation transfer on off-diagonal task pairs."""
    x, y = validation
    unit = w/np.maximum(np.linalg.norm(w, axis=0), 1.e-12)
    h = (x.transpose(0, 2, 1) @ y[..., None])[..., 0] @ unit / x.shape[1]
    i, j = np.triu_indices(len(h), 1)
    v = z[i, j]
    return np.dot(v, (h + h.T)[i, j]*.5) / max(np.linalg.norm(v), 1.e-12)


def develop(seed):
    training, val, _, _ = synthetic(seed)
    p = prepare(training)
    target = SCALE*(p[3] + .5*p[4])
    rows = []
    for r in (.08, .5, 1., 2., 4., 6., 8., 10., 12., 15., 20., 24., 28., 32., 40.):
        z = _terminal(target, LAM, LAM*r, True, compact=True)[0].dense()
        rows.append([seed, "transfer", r, .5, None, None, None, alignment(val, target, z)])
    for name, hidden in [("pHTEMTL", True), ("pHTEMTL-L0", False)]:
        for mix in (0., .5, .8, 1.):
            for lr in (.2, 2.):
                m, _ = solve(p, (mix, lr), hidden=hidden)
                rows.append([seed, name, RATIO, mix, lr, *metrics(*val, m.W),
                             alignment(val, m.W, m.Z[-1])])
    return rows


# Independently selected by mean validation ER - AUC on 2700-2715.
SCHEDULE = (.8, .2)
L0_SCHEDULE = (.8, .2)


def fit(training, *, deep=True, hidden=True):
    """Fit one model. L maps are FactorMap objects. Returns model and trace."""
    schedule = SCHEDULE if hidden or not deep else L0_SCHEDULE
    return solve(prepare(training), schedule, deep, hidden)


def time_fits():
    """Time matched single-arm training from raw inputs with alternating order."""
    def old_fit(training):
        p = anchored.prepare(training)
        return anchored.progressive(p[0], p[1], p[3], *anchored.directions(p),
                                    anchored.SCHEDULE[-1])

    with open("transport_fit_time.csv", "w", newline="") as f:
        times = csv.writer(f, lineterminator="\n")
        times.writerow(["seed", "anchored_cpu_s", "transport_cpu_s"])
        for seed in range(200, 224):
            training = synthetic(seed)[0]
            cpu = [None, None]
            for j in range(2):
                i = (seed+j) % 2
                fn = (old_fit, fit)[i]
                before = process_time()
                model, _ = fn(training)
                cpu[i] = process_time() - before
                np.testing.assert_allclose(model.reconstruct(), model.W, atol=1.e-10)
            times.writerow([seed, *cpu])
            f.flush()


def train(training):
    p = prepare(training)
    _, w, _, alt, shift = p
    controls = {"start": w, "alternate": alt, "proposal": alt + SCHEDULE[0]*shift}
    arms = {
        "HTEMTL": solve(p, SCHEDULE, deep=False),
        "pHTEMTL": solve(p, SCHEDULE),
        "pHTEMTL-L0": solve(p, SCHEDULE, hidden=False),
        "pHTEMTL-L0-selected": solve(p, L0_SCHEDULE, hidden=False),
        "pHTEMTL-small-ratio": solve(p, SCHEDULE, ratio=.08),
    }
    return controls, arms


def trial(seed):
    tr, va, te, _ = synthetic(seed)
    fits = [lambda: refine.select(tr, va), lambda: anchored.train(tr), lambda: train(tr)]
    results, cpu = [None]*3, [None]*3
    for j in range(3):
        i = (seed+j) % 3
        before = process_time()
        results[i] = fits[i]()
        cpu[i] = process_time() - before
    (_, v2), (_, v4), (controls, current) = results

    def record(name, model, trace=()):
        np.testing.assert_allclose(model.reconstruct(), model.W, rtol=1e-10, atol=1e-10)
        return [seed, name, *metrics(*te, model.W), grouping(model.Z[0]),
                grouping(model.Z[-1]), grouping(cosine(model.W)), model.nit,
                *(trace or (None,)*3)]

    rows = [[seed, name, *metrics(*te, w), None, None, grouping(cosine(w)), None,
             None, None, None] for name, w in controls.items()]
    for name in ("HTEMTL", "pHTEMTL", "pHTEMTL-L0"):
        rows.append(record("v2-"+name, v2[name][1]))
    rows.extend(record("v4-"+name, *arm) for name, arm in v4.items())
    rows.extend(record(name, *arm) for name, arm in current.items())
    return rows, [seed, *cpu]


def run(development=False):
    if development:
        with open("transport_dev.csv", "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["seed", "arm", "ratio", "mix", "lr", "er", "auc", "alignment"])
            for seed in range(2700, 2716):
                w.writerows(develop(seed))
        return
    with open("transport_scores.csv", "w", newline="") as f, open(
            "transport_time.csv", "w", newline="") as t:
        scores = csv.writer(f, lineterminator="\n")
        times = csv.writer(t, lineterminator="\n")
        scores.writerow(["seed", "method", "er", "auc", "first_pair_auc", "pair_auc",
                         "cosine_auc", "steps", "initial", "after_map", "final"])
        times.writerow(["seed", "v2_cpu_s", "anchored_cpu_s", "transport_cpu_s"])
        for seed in range(200, 224):
            rows, seconds = trial(seed)
            scores.writerows(rows)
            times.writerow(seconds)
            f.flush()
            t.flush()
            print("Completed seed", seed, flush=True)


def selected(path=RESULTS / "transport_dev.csv"):
    """Replay both decisions, using validation records only."""
    transfer = {}
    proposals = {"pHTEMTL": {}, "pHTEMTL-L0": {}}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["arm"] == "transfer":
                transfer.setdefault(float(row["ratio"]), []).append(float(row["alignment"]))
            else:
                key = float(row["mix"]), float(row["lr"])
                values = proposals[row["arm"]].setdefault(key, [])
                values.append(float(row["er"]) - float(row["auc"]))
    return (max(transfer, key=lambda r: np.mean(transfer[r])),
            *(min(group, key=lambda k: np.mean(group[k])) for group in proposals.values()))


def summary(folder=RESULTS):
    """Means, paired percentile bootstrap intervals and CPU times."""
    methods = {}
    seeds = set(range(200, 224))
    fields = ("er", "auc", "first_pair_auc", "pair_auc", "cosine_auc")
    with open(folder / "transport_scores.csv", newline="") as f:
        for row in csv.DictReader(f):
            scores = methods.setdefault(row["method"], {})
            seed = int(row["seed"])
            if seed in scores:
                raise ValueError("Repeated record")
            scores[seed] = [float(row[k] or "nan") for k in fields]
            if row["final"]:
                trace = [float(row[k]) for k in ("initial", "after_map", "final")]
                if not np.isfinite(trace).all() or np.any(np.diff(trace) > 1.e-10):
                    raise ArithmeticError("Expected nonincreasing objective")
    if any(set(scores) != seeds for scores in methods.values()):
        raise ValueError("Incomplete records")
    arrays = {name: np.asarray([scores[i] for i in sorted(seeds)])
              for name, scores in methods.items()}
    print("Validation choices", selected(folder / "transport_dev.csv"))
    print("Means", *fields)
    for name, scores in arrays.items():
        print(name, scores.mean(axis=0))
    draws = np.random.default_rng(2700).integers(len(seeds), size=(20000, len(seeds)))
    print("pHTEMTL benefits over each comparator, ER, AUC, terminal Z pair AUC")
    for name, scores in arrays.items():
        if name == "pHTEMTL":
            continue
        gains = (arrays["pHTEMTL"]-scores)[:, [0, 1, 3]] * [-1., 1., 1.]
        interval = np.percentile(gains[draws].mean(axis=1), [2.5, 97.5], axis=0)
        print(name, gains.mean(axis=0), interval[0], interval[1])
    times = np.loadtxt(folder / "transport_time.csv", delimiter=",", skiprows=1)
    if len(times) != len(seeds) or set(times[:, 0]) != seeds:
        raise ValueError("Missing or repeated timing records")
    print("Mean CPU seconds, v2, v4, transport", times[:, 1:].mean(axis=0))
    print("Median CPU seconds, v2, v4, transport", np.median(times[:, 1:], axis=0))
    single = np.loadtxt(folder / "transport_fit_time.csv", delimiter=",", skiprows=1)
    if len(single) != len(seeds) or set(single[:, 0]) != seeds:
        raise ValueError("Missing or repeated single-model timing records")
    print("Mean CPU seconds per pHTEMTL fit, v4, transport", single[:, 1:].mean(axis=0))
    pairs = arrays["pHTEMTL"]
    layer_gain = pairs[:, 3] - pairs[:, 2]
    print("Terminal minus first Z", layer_gain.mean(),
          np.percentile(layer_gain[draws].mean(axis=1), [2.5, 97.5]),
          "wins", np.sum(layer_gain > 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--develop", action="store_true")
    action.add_argument("--summary", action="store_true")
    action.add_argument("--time-fits", action="store_true")
    parser.add_argument("--folder", type=Path, default=RESULTS, help="Read summaries here")
    args = parser.parse_args()
    if args.summary:
        summary(args.folder)
    elif args.time_fits:
        time_fits()
    else:
        run(args.develop)
