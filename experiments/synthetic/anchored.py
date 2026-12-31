"""Bound the changes within and outside a posterior's task span.

This optional optimizer is for the Gaussian synthetic design. Candidate
updates use a training-only task partition. Acceptance checks the original
profiled objectives with the same penalties and two-layer setup as in
task_updates.py. No clustering information from the teacher is required.
"""
import argparse
import csv
from time import process_time

import numpy as np

from experiments import RESULTS
from htemtl.model import Model, PreparedTasks, _terminal, metrics
from experiments.synthetic.refine import initialize, posterior, select, stabilize
from experiments.synthetic.subspace import cosine
from experiments.synthetic.synthetic import grouping, synthetic
from experiments.synthetic.task_updates import BETA, GAMMA, LAM, backtrack, curvature, loss_grad


def membership(corr, threshold):
    """Merge groups using summed pairwise evidence for a shared subspace."""
    # Compare two symmetric working distributions for task cosines.
    near, far = .28, .068
    evidence = .5*(far**-2 - near**-2)*corr**2 + np.log(far/near)
    blocks = np.eye(len(corr))
    while len(blocks) > 1:
        sums = blocks @ evidence @ blocks.T
        np.fill_diagonal(sums, -np.inf)
        a, b = np.unravel_index(sums.argmax(), sums.shape)
        if sums[a, b] <= threshold:
            break
        blocks[a] += blocks[b]
        blocks = np.delete(blocks, b, axis=0)
    return blocks.T @ blocks


def graph_adjustment(ridge, w, old_cov):
    """Replace the prior graph and shrink residual cross-block correlations."""
    original, current = cosine(ridge), cosine(w)
    mask = np.mean([membership(original, t) for t in (.5, 1.5, 2.5)], axis=0)
    cov = 1.9 * original * mask
    np.fill_diagonal(cov, 1.)
    cov = stabilize(cov)
    eye = np.eye(len(cov))

    def shift(before, after):
        diff = np.linalg.inv(eye + before) - np.linalg.inv(eye + after)
        np.fill_diagonal(diff, 0.)
        return diff

    return cov, shift(old_cov, cov) + shift(current, current*mask)


def matched_norm(delta, w):
    """Normalize a finite correction, returning zero for vanished directions."""
    size = np.linalg.norm(delta)
    reference = np.linalg.norm(w)
    return np.zeros_like(delta) if size <= 1.e-10*reference else delta*(reference/size)


def prepare(training):
    """Compute common evidence once for all fits and ablations."""
    problem = PreparedTasks(*training)
    w, cov = initialize(training, problem)
    next_cov, shift = graph_adjustment(problem.stl(), w, cov)
    alternative = .45 * posterior(training, next_cov)
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    if len(s) != w.shape[1] or s[-1] <= max(1.e-12, 1.e-9*s[0]):
        raise ValueError("Expected full column rank, use the general solver otherwise")
    pinv = (vt.T / s) @ u.T
    inv = curvature(problem.loss, w)
    proposal = (inv @ (w @ shift).T[..., None])[..., 0].T
    inside = w @ (pinv @ proposal)
    change = alternative - w
    projected = w @ (pinv @ change)
    residual = change - projected
    return problem.loss, w, alternative, pinv, inside, projected, residual


def progressive(loss, w, pinv, tangent, normal, lr, hidden=True):
    """Take an accepted map update and a gradient step on W1."""
    eye = np.eye(w.shape[1])
    dz = .25*eye + 1.25 * (pinv @ tangent)
    dl = 1.25 * (normal @ pinv) if hidden else np.zeros((len(w), len(w)))
    norm_l = np.linalg.norm(dl, "nuc")

    def objective(base, rate):
        z = eye + rate*dz
        q = base @ z + rate*(dl @ base)
        return (loss_grad(loss, q)[0] + .5*LAM*np.sum((base-q)**2)
                + .5*BETA*np.sum(base**2)
                + GAMMA*(np.linalg.norm(z, "nuc") + rate*norm_l))

    initial = objective(w, 0.)
    rate, after_map = backtrack(initial, lambda r: objective(w, r))
    z, l = eye + rate*dz, rate*dl
    q = w @ z + l @ w
    h = loss_grad(loss, q)[1] - LAM*(w-q)
    grad = h @ z.T + l.T @ h + BETA*w + LAM*(w-q)
    step, final = backtrack(after_map, lambda s: objective(w-lr*s*grad, rate))
    base = w - lr*step*grad
    q = base @ z + l @ base
    z2, l2 = _terminal(q, LAM, GAMMA, hidden)
    model = Model(q, (z, z2), (l, l2), base, final, int(rate > 0)+int(step > 0), False)
    return model, [initial, after_map, final]


def shallow(loss, w, direction, lr):
    """Apply the same unrestricted score proposal directly to W."""
    def value(v):
        return loss_grad(loss, v)[0] + .5*BETA*np.sum(v*v)

    initial = value(w)
    update = .25*w + 1.25*direction
    rate, after_map = backtrack(initial, lambda r: value(w+r*update))
    q = w + rate*update
    grad = loss_grad(loss, q)[1] + BETA*q
    step, final = backtrack(after_map, lambda s: value(q-lr*s*grad))
    q = q - lr*step*grad
    z, l = _terminal(q, LAM, GAMMA, True)
    model = Model(q, (z,), (l,), q, final, int(rate > 0)+int(step > 0), False)
    return model, [initial, after_map, final]


# Fixed after development on seeds 2200-2213. No per-problem selection here.
# Tuple order is alternative graph weight, span radius, hidden radius, W1 rate.
SCHEDULE = (.35, .085, .035, .2)
L0_SCHEDULE = (.35, .085, 0., 1.)


def directions(prepared, schedule=SCHEDULE):
    _, w, _, _, inside, projected, residual = prepared
    mix, span, outside, _ = schedule
    tangent = span*((1.-mix)*matched_norm(inside, w) + mix*matched_norm(projected, w))
    return tangent, outside*matched_norm(residual, w)


def train(training):
    """Return scores from the frozen pipeline and its matched controls."""
    prepared = prepare(training)
    loss, w, alt, pinv = prepared[:4]
    tangent, normal = directions(prepared)
    lr = SCHEDULE[-1]
    matched = loss, w, pinv, tangent, normal, lr
    controls = {
        "posterior": w,
        "alternate": alt,
        "average": .5*(w+alt),
        "proposal": w+tangent+normal,
    }
    arms = {
        "HTEMTL": shallow(loss, w, tangent+normal, lr),
        "pHTEMTL": progressive(*matched),
        "pHTEMTL-L0": progressive(*matched, hidden=False),
        "pHTEMTL-L0-selected": progressive(
            loss, w, pinv, *directions(prepared, L0_SCHEDULE), L0_SCHEDULE[-1], hidden=False),
    }
    return controls, arms


def trial(seed):
    tr, va, te, _ = synthetic(seed)

    def timed(fn, *args):
        start = process_time()
        result = fn(*args)
        return result, process_time() - start

    if seed % 2:
        (controls, arms), current_cpu = timed(train, tr)
        (reference, original), reference_cpu = timed(select, tr, va)
    else:
        (reference, original), reference_cpu = timed(select, tr, va)
        (controls, arms), current_cpu = timed(train, tr)
    np.testing.assert_allclose(controls["posterior"], reference, atol=1e-11, rtol=1e-11)

    def record(key, w, z, last, trace=(), steps=None):
        return [seed, key, *metrics(*te, w), grouping(z), grouping(last), grouping(cosine(w)), steps,
                *(trace if trace else (None,)*3)]

    rows = [record(k, w, cosine(w), cosine(w)) for k, w in controls.items()]
    for name in ("HTEMTL", "pHTEMTL", "pHTEMTL-L0"):
        model = original[name][1]
        rows.append(record("v2-"+name, model.W, model.Z[0], model.Z[-1]))
    for name, (model, trace) in arms.items():
        rows.append(record(name, model.W, model.Z[0], model.Z[-1], trace, model.nit))
    return rows, [seed, reference_cpu, current_cpu]


def develop():
    """Replay the final validation grid. Keep the zero-hidden grid separate."""
    results = {}
    for seed in range(2200, 2214):
        tr, va, _, _ = synthetic(seed)
        prepared = prepare(tr)
        loss, w, alt, pinv = prepared[:4]
        for mix in (0., .35):
            for span in (.065, .085):
                for outside in (0., .035, .055, .085):
                    for lr in (.2, 1.):
                        cfg = mix, span, outside, lr
                        args = loss, w, pinv, *directions(prepared, cfg), lr
                        model, _ = progressive(*args, hidden=outside > 0)
                        results.setdefault(cfg, []).append(metrics(*va, model.W))
    for cfg, values in results.items():
        print(cfg, np.mean(values, 0))


def run(out, timing):
    with open(out, "w", newline="") as f, open(timing, "w", newline="") as t:
        scores = csv.writer(f, lineterminator="\n")
        times = csv.writer(t, lineterminator="\n")
        scores.writerow(["seed", "method", "er", "auc", "first_pair_auc", "pair_auc",
                         "cosine_auc", "steps", "initial", "after_map", "final"])
        times.writerow(["seed", "v2_cpu_s", "anchored_cpu_s"])
        for seed in range(100, 120):
            rows, seconds = trial(seed)
            scores.writerows(rows)
            times.writerow(seconds)
            f.flush()
            t.flush()
            print("Completed seed", seed, flush=True)


def summary(path, time_path):
    """Resample whole paired trials. Positive differences favor the new fit."""
    methods = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            seed = int(row["seed"])
            group = methods.setdefault(row["method"], {})
            if seed in group:
                raise ValueError("Repeated seed")
            group[seed] = [float(row[col]) for col in ("er", "auc", "first_pair_auc", "pair_auc", "cosine_auc")]
            if row["steps"]:
                vals = [float(row[col]) for col in ("initial", "after_map", "final")]
                if not np.isfinite(vals).all() or np.any(np.diff(vals) > 1e-10):
                    raise ArithmeticError("Unexpected objective increase")

    data = {}
    for name, group in methods.items():
        if sorted(group) != list(range(100, 120)):
            raise ValueError("Unpaired draws")
        x = np.array([group[seed] for seed in sorted(group)])
        if not (np.isfinite(x).all() and np.all((0. <= x) & (x <= 1.))):
            raise ValueError("Invalid metric")
        data[name] = x
        print(name, "mean", x.mean(0), "SD", x.std(0, ddof=1))

    resampled = np.random.default_rng(2200).integers(0, 20, size=(20000, 20))
    for name in ("HTEMTL", "pHTEMTL"):
        for control in ("posterior", "v2-"+name, "alternate", "average", "proposal",
                        "pHTEMTL-L0", "pHTEMTL-L0-selected", "HTEMTL"):
            if name == control:
                continue
            gains = (data[name]-data[control])[:, :2] * [-1., 1.]
            intervals = np.quantile(gains[resampled].mean(1), [.025, .975], axis=0)
            print(name, "vs", control, gains.mean(0), "wins", (gains > 0).sum(0),
                  "paired 95% intervals", intervals.T)

    timing = np.loadtxt(time_path, skiprows=1, delimiter=",")
    if not np.array_equal(timing[:, 0], np.arange(100, 120)) or np.any(timing[:, 1:] <= 0):
        raise ValueError("Unexpected timings")
    old, new = np.median(timing[:, 1:], axis=0)
    print("Median CPU seconds", old, new, "ratio", old/new)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--development", action="store_true")
    modes.add_argument("--summary", action="store_true")
    parser.add_argument("--out", default="anchored.csv")
    parser.add_argument("--time-out", default="anchored_time.csv")
    args = parser.parse_args()
    if args.development:
        develop()
    elif args.summary:
        summary(args.out if args.out != "anchored.csv" else RESULTS / args.out,
                args.time_out if args.time_out != "anchored_time.csv" else RESULTS / args.time_out)
    else:
        run(args.out, args.time_out)
