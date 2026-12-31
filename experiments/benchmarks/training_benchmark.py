"""Single-thread CPU benchmark of complete fits against an equivalent reference."""
import csv
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.special import expit

import htemtl.model as ht
from experiments.synthetic.synthetic import synthetic


class _TaskLoop:
    """Binary logistic reference using one matrix-vector product per task."""

    def __init__(self, X, y, regression):
        if regression:
            raise ValueError("This benchmark uses binary classification")
        self.x, self.y = ht._prepare(X, y, regression)
        self.shape = self.x[0].shape[1], len(self.x)
        self.regression = False

    def __call__(self, W):
        value = 0.
        grad = np.empty_like(W)
        for i, (x, y) in enumerate(zip(self.x, self.y)):
            z = -y * (x @ W[:, i])
            value += np.logaddexp(0., z).mean()
            grad[:, i] = x.T @ (-y * expit(z)) / len(y)
        return value, grad


def _reference(W, lam, gamma):
    return ht._profile(W, lam, gamma)[:2]


def run(repeats=15):
    tr, _, te, _ = synthetic(0)
    for depth in (1, 2):
        def fit():
            return ht.fit(*tr, lam=.15, gamma=.25, beta=.01, depth=depth, max_iter=40)

        def timed(use_reference):
            if use_reference:
                with patch.object(ht, '_Loss', _TaskLoop), patch.object(ht, '_envelope', _reference):
                    start = process_time()
                    model = fit()
                    return model, process_time()-start
            start = process_time()
            model = fit()
            return model, process_time()-start

        models, times = {}, {True: [], False: []}
        for k in range(repeats+1):
            for ref in ([True, False] if k % 2 else [False, True]):
                models[ref], elapsed = timed(ref)
                if k > 0:
                    times[ref].append(elapsed)
        ref, fast = models[True], models[False]
        max_diff = np.max(np.abs(ref.W-fast.W))
        error_diff = np.max(np.abs(np.subtract(ht.metrics(*te, ref.W),
                                               ht.metrics(*te, fast.W))))
        # BLAS reductions and spectral decompositions differ in floating point.
        # Check agreement before reporting speedup.
        if max_diff > 1.e-3 or error_diff > 5.e-4:
            raise ArithmeticError((depth, max_diff, error_diff))
        slow_ms = 1.e3 * np.median(times[True])
        fast_ms = 1.e3 * np.median(times[False])
        yield [depth, repeats, slow_ms, fast_ms, slow_ms/fast_ms, max_diff, error_diff]


if __name__ == "__main__":
    with open("training_benchmark.csv", "w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["depth", "repeats", "reference_ms", "optimized_ms",
                         "speedup", "max_weight_gap", "max_test_metric_gap"])
        for row in run():
            writer.writerow(row)
            print(row)
