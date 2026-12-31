"""Compare equivalent implementations on identical inputs using process CPU time."""
import csv
from time import process_time

import numpy as np

from htemtl.model import _envelope, _profile, _terminal, _Loss
from experiments.synthetic.synthetic import synthetic


def explicit(W, lam, gamma):
    """Directly evaluate Eq. (9) at its conditional optimum for Z and L."""
    Z, L = _terminal(W, lam, gamma, True)
    R = W - W @ Z - L @ W
    value = (.5 * lam * np.sum(R*R) +
             gamma * (np.linalg.norm(Z, 'nuc') + np.linalg.norm(L, 'nuc')))
    return value, lam * (R - R @ Z.T - L.T @ R)


def measure(ref, fast, repeat=7, inner=10):
    left, right = ref(), fast()
    gap = max(float(np.max(np.abs(a-b))) for a, b in zip(left, right))
    if gap > 1.e-8:
        raise ValueError(f"Reference mismatch {gap}")
    times = [[], []]
    for k in range(repeat):
        for idx in ([0, 1] if k % 2 else [1, 0]):
            fn = [ref, fast][idx]
            start = process_time()
            for _ in range(inner):
                fn()
            times[idx].append((process_time()-start) * 1.e3 / inner)
    ref_ms, fast_ms = np.median(times, axis=1)
    return ref_ms, fast_ms, ref_ms / fast_ms, gap


def run():
    rng = np.random.default_rng(987)
    for d, t in [(150, 20), (467, 85), (28, 139)]:
        w = rng.normal(size=(d, t)) / np.sqrt(d)
        inputs = (w, .1, .05)
        yield [d, t, "thin SVD vs Gram", *measure(
            lambda: _profile(*inputs)[:2], lambda: _envelope(*inputs))]
        yield [d, t, "explicit Eq9 vs Gram", *measure(
            lambda: explicit(*inputs), lambda: _envelope(*inputs), inner=3)]
    train, _, _, _ = synthetic(183)
    w = rng.normal(size=(150, 20)) / np.sqrt(150)
    loss = _Loss(*train, False)

    def oracle():
        value = 0.
        grad = []
        for x, y, v in zip(*train, w.T):
            margin = -y * (x @ v)
            value += np.logaddexp(0., margin).mean()
            grad.append(x.T @ (-y/(1. + np.exp(-margin))) / len(y))
        return value, np.column_stack(grad)

    yield [150, 20, "logistic loop vs batch", *measure(oracle, lambda: loss(w))]


if __name__ == "__main__":
    with open("benchmark.csv", "w", newline="") as fp:
        out = csv.writer(fp)
        out.writerow(["d", "tasks", "kernel", "reference_ms", "fast_ms", "speedup", "max_abs_error"])
        for row in run():
            out.writerow(row)
            print(row)
