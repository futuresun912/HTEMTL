"""Training-only task affinity and posterior warm start for synthetic HTE.

The approximate posterior initializer assumes iid Gaussian features, as in
Section 6.2. It is an optional extension. Fit the original nuclear-norm HTE
objectives after initialization and report both stages separately.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from time import process_time

import numpy as np
from scipy.special import log_ndtr

from htemtl.model import Model, PreparedTasks, _envelope, _terminal, metrics
from experiments.synthetic.subspace import cosine, trial as baseline_trial
from experiments.synthetic.synthetic import grouping, synthetic


def stabilize(cov, floor=.02):
    """Eigenvalue clipping followed by rescaling to unit diagonal."""
    eigenvalues, basis = np.linalg.eigh((cov + cov.T)*.5)
    clipped = (basis * np.maximum(eigenvalues, floor)) @ basis.T
    scale = np.sqrt(np.diag(clipped))
    return clipped / scale[:, None] / scale[None, :]


def affinity(ridge, threshold):
    """Direct and two-hop support. Keep the sign of each pair's cosine."""
    corr = cosine(ridge)
    edges = (np.abs(corr) > threshold).astype(float)
    mask = edges @ edges.T > 0
    cov = 1.85 * corr * mask
    np.fill_diagonal(cov, 1.)
    return stabilize(cov)


def posterior(data, cov, sigma=.2, steps=16):
    """Approximate Gaussian-prior means for a probit observation model.

    Vector-valued generalized approximate message passing updates latent
    task weights with a task covariance shared across all feature rows.
    This is a heuristic for Gaussian designs, with no convergence claim.
    """
    x, y = data
    tasks, _, d = x.shape
    x = x / np.sqrt(d)
    mean = np.zeros((d, tasks))
    residual = np.zeros_like(y, dtype=float)
    variance = np.diag(cov)
    allowed = np.abs(cov) > .01
    precision = np.linalg.inv(cov)
    for i in range(steps):
        projected = (x @ mean.T[..., None])[..., 0]
        cavity = projected - variance[:, None] * residual
        sd = np.sqrt(variance[:, None] + sigma**2)
        z = y * cavity / sd
        # phi(z)/Phi(z), in the log domain for negative margins.
        mills = np.exp(-.5*z*z - .5*np.log(2*np.pi) - log_ndtr(z))
        residual = y * mills / sd
        curvature = (mills*(z+mills) / sd**2).sum(axis=1) / d
        field = (x.transpose(0, 2, 1) @ residual[..., None])[..., 0].T
        covariance = np.linalg.inv(precision + np.diag(curvature))
        mean = (field + mean * curvature) @ covariance
        variance = np.diag(covariance)
        if i >= 4 and i % 3 == 1 and i+1 < steps:
            # Estimate the second moment from training observations.
            moment = stabilize(mean.T @ mean / d + covariance, floor=.03)
            precision = np.linalg.inv(stabilize(moment * allowed, floor=.03))
    if not np.isfinite(mean).all():
        raise ArithmeticError("Posterior estimate did not remain finite")
    return mean


def initialize(train, prepared=None):
    x, y = train
    if x.ndim != 3 or y.shape != x.shape[:2] or not np.isin(y, [-1, 1]).all():
        raise ValueError("Expected a balanced-shape design and signed binary labels")
    problem = PreparedTasks(*train) if prepared is None else prepared
    ridge = problem.stl(beta=.01)
    covariances = [affinity(ridge, t) for t in (.18, .20, .22)]
    means = [posterior(train, cov) for cov in covariances]
    return .45 * np.mean(means, axis=0), np.mean(covariances, axis=0)


def preconditioned(loss, start, cov, hp, steps):
    """Minimize the unchanged profiled Eq. (9) with a right preconditioner."""
    lam, gamma, beta = hp

    def objective(w):
        data_value, data_grad = loss(w)
        penalty, penalty_grad = _envelope(w, lam, gamma)
        value = data_value + penalty + .5 * beta * np.sum(w*w)
        return value, data_grad + penalty_grad + beta*w

    w = start
    value, grad = objective(w)
    trace = [value]
    rate = 1.
    for _ in range(steps):
        direction = grad @ cov
        slope = np.sum(grad * direction)
        if slope <= 1.e-14:
            break
        for _ in range(30):
            trial = w - rate*direction
            new_value, new_grad = objective(trial)
            if new_value <= value - .01*rate*slope:
                break
            rate *= .5
        else:
            break
        value, grad, w = new_value, new_grad, trial
        trace.append(value)
        rate = min(4., 1.5*rate)
    z, l = _terminal(w, lam, gamma, True)
    model = Model(w, (z,), (l,), w, float(value), len(trace)-1,
                  bool(np.max(np.abs(grad)) < 1.e-6))
    return model, trace


# Frozen after validation-only pilots on seeds 940-949. Tuples are lambda,
# gamma, beta, shallow steps, progressive steps. All use phi=1 and depth 2.
SCHEDULES = [(.3, .03, .005, 4, 2), (.1, .02, .005, 4, 8),
             (.2, .1, .01, 4, 2), (.3, .2, .005, 4, 8)]


def remove_hidden(h):
    """Reassign the terminal spectral mass to Z at the same conditional optimum."""
    return replace(h, Z=(2*h.Z[0],), L=(np.zeros_like(h.L[0]),))


def select(train, validation):
    problem = PreparedTasks(*train)
    start, cov = initialize(train, problem)
    loss = problem.loss
    shallow, deep = {}, {}

    def score(model):
        er, auc = metrics(*validation, model.W)
        return er - auc, er

    for hp in SCHEDULES:
        h, _ = preconditioned(loss, start, cov, hp[:3], hp[3])
        shallow[hp] = h
        deep[hp] = problem.fit(*hp[:3], depth=2, init=h, max_iter=hp[4])
    sh = min(shallow, key=lambda s: score(shallow[s]))
    dp = min(deep, key=lambda s: score(deep[s]))
    h = shallow[sh]
    p = deep[dp]
    p0 = problem.fit(*dp[:3], depth=2, init=remove_hidden(shallow[dp]),
             max_iter=dp[4], hidden=False)
    identity = np.eye(cov.shape[0])
    ordinary_h = preconditioned(loss, start, identity, sh[:3], sh[3])[0]
    ordinary_start = preconditioned(loss, start, identity, dp[:3], dp[3])[0]
    ordinary_p = problem.fit(*dp[:3], depth=2, init=ordinary_start, max_iter=dp[4])
    return start, {
        "HTEMTL": (sh, h), "HTEMTL-L0": (sh, remove_hidden(h)),
        "pHTEMTL": (dp, p), "pHTEMTL-L0": (dp, p0),
        "HTEMTL-I": (sh, ordinary_h), "pHTEMTL-I": (dp, ordinary_p),
    }


def trial(seed):
    start_cpu = process_time()
    tr, va, te, _ = synthetic(seed)
    start, models = select(tr, va)
    # Baseline has its own validation-only selection, unmodified from v1.
    before = process_time()
    previous = baseline_trial(seed)
    previous_seconds = process_time() - before
    rows = []
    for row in previous:
        _, name, _, _, lam, gamma, beta, phi, er, auc, first, last = row
        rows.append([seed, 'v1', name, lam, gamma, beta, phi,
                     0 if name.startswith("STL") or name == "initializer" else 5,
                     14 if name.startswith("pHTEMTL") else 0, er, auc, first, last])
    pair = grouping(cosine(start))
    rows.append([seed, 'v2', 'initializer', 0., 0., 0., 1., 0, 0,
                 *metrics(*te, start), pair, pair])
    for name, (sched, model) in models.items():
        lam, gamma, beta, h_steps, p_steps = sched
        rows.append([seed, 'v2', name, lam, gamma, beta, 1., h_steps,
                     p_steps if len(model.Z) > 1 else 0, *metrics(*te, model.W),
                     grouping(model.Z[0]), grouping(model.Z[-1])])
    current_seconds = process_time() - start_cpu - previous_seconds
    return rows, [seed, previous_seconds, current_seconds]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", default="refine.csv")
    parser.add_argument("--time-out", default="refine_time.csv")
    args = parser.parse_args()
    with (open(args.out, 'w', newline='') as output,
          open(args.time_out, 'w', newline='') as time_output,
          ProcessPoolExecutor(args.jobs) as pool):
        writer = csv.writer(output)
        timer = csv.writer(time_output)
        writer.writerow(["seed", "version", "model", "lambda", "gamma", "beta", "phi",
                         "shallow_cap", "deep_cap", "er", "auc", "pair_auc_first", "pair_auc_last"])
        timer.writerow(["seed", "v1_cpu_s", "v2_cpu_s"])
        for rows, times in pool.map(trial, range(20, 40)):
            writer.writerows(rows)
            timer.writerow(times)
            output.flush()
            time_output.flush()
            print("Finished seed", times[0], flush=True)


if __name__ == "__main__":
    main()
