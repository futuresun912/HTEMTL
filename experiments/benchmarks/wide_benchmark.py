"""CPU benchmark including preparation and lifting to original coordinates."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from htemtl.model import PreparedTasks
from htemtl.wide import WideTasks


def trial(seed, dim, tasks=8, n=20, steps=20):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(tasks, n, dim))
    y = np.sign(x[:, :, 0] + x[:, :, 1])
    test = rng.normal(size=(tasks, 80, dim))
    for depth in (1, 2):
        models = {}
        costs = {}
        for cls in ((PreparedTasks, WideTasks) if seed % 2 else (WideTasks, PreparedTasks)):
            start = process_time()
            problem = cls(x, y)
            prep = process_time() - start
            opts = {"compact": True} if cls is PreparedTasks else {}
            model = problem.fit(.3, .005, .1, depth=depth, max_iter=steps, **opts)
            costs[cls] = prep, process_time() - start
            models[cls] = model
            np.testing.assert_allclose(model.reconstruct(), model.W, atol=1.e-10)
            del problem
        ref, fast = models[PreparedTasks], models[WideTasks]
        w_gap = np.max(np.abs(fast.W - ref.W))
        predictions = np.einsum("tnd,dt->tn", test, fast.W - ref.W)
        yield dict(seed=seed, features=dim, tasks=tasks, samples_per_task=n, depth=depth,
                   iteration_cap=steps, compact_preparation_s=costs[PreparedTasks][0],
                   wide_preparation_s=costs[WideTasks][0], compact_cpu_s=costs[PreparedTasks][1],
                   wide_cpu_s=costs[WideTasks][1], compact_nit=ref.nit, wide_nit=fast.nit,
                   max_weight_gap=w_gap, max_score_gap=np.max(np.abs(predictions)),
                   objective_gap=abs(fast.objective - ref.objective))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", type=Path, default=Path("wide_benchmark.csv"))
    args = parser.parse_args()
    with args.o.open("w", newline="") as out:
        for dim in (2048, 8192):
            list(trial(2999, dim))
            for seed in range(3000, 3007):
                for row in trial(seed, dim):
                    if not out.tell():
                        writer = csv.DictWriter(out, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    out.flush()
                    print(seed, dim, row["depth"], row["compact_cpu_s"],
                          row["wide_cpu_s"], row["max_score_gap"], flush=True)
