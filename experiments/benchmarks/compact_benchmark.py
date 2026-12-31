"""Measure saved map storage and CPU time for identical iteration budgets."""
import csv
from time import process_time

import numpy as np

from htemtl.model import PreparedTasks


def compare(depth, d=2048, tasks=8, n=40, repeats=7):
    rng = np.random.default_rng(2036)
    x = rng.normal(size=(tasks, n, d))
    y = np.sign(x[:, :, 0]+x[:, :, 1])
    training = PreparedTasks(x, y)
    times = {True: [], False: []}
    models = {}
    for i in range(repeats + 1):
        for flag in ([True, False] if i % 2 else [False, True]):
            tic = process_time()
            models[flag] = training.fit(lam=.3, gamma=.005, beta=.1, depth=depth,
                                        max_iter=12, compact=flag)
            elapsed = process_time() - tic
            if i > 0:
                times[flag].append(elapsed)
    small, dense = models[True], models[False]
    full_size = sum(x.nbytes for x in dense.Z + dense.L)
    thin_size = sum(x.left.nbytes + x.right.nbytes for x in small.Z + small.L)
    gap = np.max(abs(small.W - dense.W))
    np.testing.assert_allclose(small.W, dense.W, atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(small.reconstruct(), small.W, atol=1.e-10)
    orig, fast = [1.e3*np.median(times[k]) for k in (False, True)]
    return [d, tasks, n, depth, repeats, full_size, thin_size, orig, fast, orig/fast, gap]


if __name__ == '__main__':
    with open("compact_benchmark.csv", "w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["features","tasks","samples","depth","repeats","dense_map_bytes",
                         "compact_map_bytes","dense_ms","compact_ms","speedup","max_W_gap"])
        for depth in (1, 2):
            row = compare(depth)
            writer.writerow(row)
            print(row)
