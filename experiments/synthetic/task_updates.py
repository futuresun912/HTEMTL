"""An early-stopped optimizer that separates transfers inside and outside span(W).

The step proposal uses a signed task graph and damped logistic curvature.
Acceptance uses the original profiled objectives, without a graph penalty.
The synthetic benchmark compares with the independent starting weights,
a matched L=0 fit and the earlier posterior-based pipeline on identical draws.
"""
import argparse
import csv
from time import process_time

import numpy as np
from scipy.special import expit

from experiments import RESULTS
from htemtl.model import Model, PreparedTasks, _envelope, _terminal, metrics
from experiments.synthetic.refine import stabilize, select
from experiments.synthetic.subspace import cosine
from experiments.synthetic.synthetic import grouping, synthetic


# Fixed after validation-only development. Both layers use the same penalties.
LAM, GAMMA, BETA = .0005, .00004, .00015


def partial_weights(w):
    """Neighbors enter by direct evidence or a shared neighbor."""
    corr = cosine(w)
    edges = expit((np.abs(corr) - .21) / .024)
    np.fill_diagonal(edges, 0.)
    direct_or_shared = 1. - (1. - edges) * (1. - np.minimum(edges @ edges.T, 1.))
    estimated = 1.9 * corr * direct_or_shared
    np.fill_diagonal(estimated, 1.)
    cov = stabilize(estimated, floor=.012)
    precision = np.linalg.inv(.4 * np.eye(len(cov)) + .6 * cov)
    mixing = -precision / (.6 * np.diag(precision))
    np.fill_diagonal(mixing, 0.)
    return mixing


def curvature(loss, w):
    """Inverse damped per-task Hessians with average eigenvalue one."""
    d, t = w.shape
    if loss.regression:
        raise ValueError("This optimizer is for binary tasks")
    if d*d*t > 10_000_000:
        raise MemoryError("Use the general solver for larger feature spaces")
    inverse = np.empty((t, d, d))
    for idx, x, n in loss.batches:
        p = expit(x @ w[:, idx].T[..., None])
        h = x.transpose(0, 2, 1) @ (x * (p*(1.-p))) / n
        inverse[idx] = np.linalg.inv(h + .02*np.eye(d))
    return inverse * (d / np.trace(inverse, axis1=1, axis2=2))[:, None, None]


def proposal(grad, w, mixing, inverse, strength):
    """Two rounds of signed, curvature-weighted gradient sharing."""
    source = -grad * (np.linalg.norm(w) / max(1.e-12, np.linalg.norm(grad)))
    message = source
    for _ in range(2):
        shifted = (inverse @ (message @ mixing).T[..., None])[..., 0].T
        message = source + .4 * shifted
    return .35 * source + 1.35 * strength * (message - source)


def loss_grad(loss, q):
    value, grad = loss(q)
    reg, extra = _envelope(q, LAM, GAMMA)
    return value + reg, grad + extra


def backtrack(initial, objective):
    """Accept only a strict decrease. Keep the original point on failure."""
    for j in range(18):
        step = .5**j
        candidate = objective(step)
        if candidate < initial:
            return step, candidate
    return 0., initial


def shallow(loss, w, mixing, inverse, strength):
    """Eq. (9) starting at the independent logistic fit."""
    value, gradient = loss_grad(loss, w)
    value += .5 * BETA * np.sum(w*w)
    direction = proposal(gradient + BETA*w, w, mixing, inverse, strength)

    def objective(rate):
        q = w + rate * direction
        return loss_grad(loss, q)[0] + .5 * BETA * np.sum(q*q)

    rate, final = backtrack(value, objective)
    q = w + rate * direction
    z, l = _terminal(q, LAM, GAMMA, True)
    return Model(q, (z,), (l,), q, final, int(rate > 0), False), [value, final]


def split_direction(w, direction):
    """Orthogonal decomposition for a tall, full-column-rank task matrix."""
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    if len(s) != w.shape[1] or s[-1] <= max(1.e-12, s[0]*1.e-9):
        raise ValueError("Use the general solver when W lacks full column rank")
    pinv = (vt.T / s) @ u.T
    dz = pinv @ direction
    dl = (direction - w @ dz) @ pinv
    return dz, dl


def progressive(loss, w, mixing, inverse, strength, hidden=True):
    """Eq. (12) at depth two, with an identity first map and phi=1."""
    initial, grad = loss_grad(loss, w)
    identity = np.eye(w.shape[1])
    initial += .5*BETA*np.sum(w*w) + GAMMA*len(identity)
    dz, dl = split_direction(w, proposal(grad, w, mixing, inverse, strength))
    if not hidden:
        dl = np.zeros_like(dl)
    norm_l = np.linalg.norm(dl, 'nuc')

    def full_value(base, rate):
        z = identity + rate*dz
        q = base @ z + rate * (dl @ base)
        return (loss_grad(loss, q)[0] + .5*LAM*np.sum((base-q)**2)
                + .5*BETA*np.sum(base*base)
                + GAMMA*(np.linalg.norm(z, 'nuc') + rate*norm_l))

    rate, after_map = backtrack(initial, lambda r: full_value(w, r))
    z, l = identity + rate*dz, rate*dl
    q = w @ z + l @ w
    h = loss_grad(loss, q)[1] - LAM*(w-q)
    grad_w = h @ z.T + l.T @ h + BETA*w + LAM*(w-q)
    step, final = backtrack(after_map, lambda s: full_value(w-s*grad_w, rate))
    base = w - step*grad_w
    q = base @ z + l @ base
    z2, l2 = _terminal(q, LAM, GAMMA, hidden)
    model = Model(q, (z, z2), (l, l2), base, final, int(rate > 0)+int(step > 0), False)
    return model, [initial, after_map, final]


def train(training, strength=1.5):
    """Fit each arm from the same independent weights. No validation inputs."""
    problem = PreparedTasks(*training)
    w = problem.stl(beta=.01)
    mixing = partial_weights(w)
    inverse = curvature(problem.loss, w)
    args = problem.loss, w, mixing, inverse, strength
    return w, {
        "HTEMTL": shallow(*args),
        "pHTEMTL": progressive(*args),
        "pHTEMTL-L0": progressive(*args, hidden=False),
        "HTEMTL-no-mixing": shallow(*args[:-1], 0.),
        "pHTEMTL-no-mixing": progressive(*args[:-1], 0.),
    }


def trial(seed):
    tr, va, te, _ = synthetic(seed)

    def timed(function, *args):
        clock = process_time()
        result = function(*args)
        return result, process_time()-clock

    # Alternate the order on successive seeds. Exclude data generation and
    # test scoring from both pipeline times. V2 includes its validation grid.
    if seed % 2:
        (start, models), elapsed = timed(train, tr)
        (prior, previous), old = timed(select, tr, va)
    else:
        (prior, previous), old = timed(select, tr, va)
        (start, models), elapsed = timed(train, tr)

    def record(name, w, z, nit=None, trace=()):
        return [seed, name, *metrics(*te, w), grouping(z), nit,
                trace[0] if trace else None, trace[-1] if trace else None]

    rows = [record("STL", start, cosine(start)),
            record("v2-initializer", prior, cosine(prior))]
    for name in ("HTEMTL", "pHTEMTL", "pHTEMTL-L0"):
        model = previous[name][1]
        rows.append(record("v2-"+name, model.W, model.Z[-1]))
    for name, (model, trace) in models.items():
        rows.append(record(name, model.W, model.Z[-1], model.nit, trace))
    # Apply the frozen step and hyperparameters to the existing posterior.
    # This sensitivity analysis is outside both primary timing windows.
    loss = PreparedTasks(*tr).loss
    args = loss, prior, partial_weights(prior), curvature(loss, prior), 1.5
    for name, (model, trace) in [
            ("posterior-HTEMTL", shallow(*args)),
            ("posterior-pHTEMTL", progressive(*args)),
            ("posterior-pHTEMTL-L0", progressive(*args, hidden=False))]:
        rows.append(record(name, model.W, model.Z[-1], model.nit, trace))
    return rows, [seed, old, elapsed]


def develop():
    """Reproduce the final transfer-strength comparison on validation rows."""
    for strength in (1.2, 1.5, 1.8):
        values = []
        for seed in range(1800, 1810):
            tr, va, _, _ = synthetic(seed)
            _, fits = train(tr, strength)
            values.append([metrics(*va, fits[key][0].W) for key in
                           ("HTEMTL", "pHTEMTL", "pHTEMTL-L0")])
        print(strength, np.mean(values, axis=0))


def summary(path, time_path):
    """Paired intervals over entire synthetic problems, with a fixed seed."""
    by_name = {}
    with open(path, newline="") as stream:
        for row in csv.DictReader(stream):
            seed = int(row["seed"])
            block = by_name.setdefault(row["method"], {})
            if seed in block:
                raise ValueError("Duplicate trial")
            block[seed] = [float(row[k]) for k in ("er", "auc", "pair_auc")]
    data = {}
    for name, block in by_name.items():
        if set(block) != set(range(60, 80)):
            raise ValueError("Unexpected set of trials")
        x = np.array([block[i] for i in sorted(block)])
        data[name] = x
        print(name, "mean", x.mean(0), "SD", x.std(0, ddof=1))
    idx = np.random.default_rng(1800).integers(0, 20, size=(20000, 20))
    for name in ("pHTEMTL-L0", "HTEMTL", "STL", "v2-pHTEMTL"):
        gain = (data["pHTEMTL"] - data[name])[:, :2] * [-1., 1.]
        bounds = np.quantile(gain[idx].mean(1), [.025, .975], axis=0)
        print("pHTEMTL gain vs", name, gain.mean(0), "wins", (gain > 0).sum(0),
              "paired bootstrap 95% intervals", bounds.T)
    timing = np.loadtxt(time_path, delimiter=",", skiprows=1)
    if not np.array_equal(timing[:, 0], np.arange(60, 80)):
        raise ValueError("Unpaired timings")
    old, new = np.median(timing[:, 1:], axis=0)
    print("Median CPU seconds", old, new, "ratio", old / new)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--development", action="store_true")
    modes.add_argument("--summary", action="store_true")
    parser.add_argument("--out", default="task_updates.csv")
    parser.add_argument("--time-out", default="task_updates_time.csv")
    args = parser.parse_args()
    if args.development:
        develop()
    elif args.summary:
        summary(args.out if args.out != "task_updates.csv" else RESULTS / args.out,
                args.time_out if args.time_out != "task_updates_time.csv" else RESULTS / args.time_out)
    else:
        with open(args.out, "w", newline="") as results, open(args.time_out, "w", newline="") as times:
            writer = csv.writer(results, lineterminator="\n")
            timer = csv.writer(times, lineterminator="\n")
            writer.writerow(["seed", "method", "er", "auc", "pair_auc", "accepted_steps",
                             "objective_before", "objective_after"])
            timer.writerow(["seed", "v2_cpu_s", "span_cpu_s"])
            for i in range(60, 80):
                records, timing = trial(i)
                writer.writerows(records)
                timer.writerow(timing)
                results.flush()
                times.flush()
                print("Completed seed", i, flush=True)
