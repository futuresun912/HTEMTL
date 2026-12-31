"""Paired School CV timings against a separate checkout of the earlier solver."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments import RESULTS

SEEDS = range(16000, 16006)
ROOT = Path(__file__).resolve().parents[2]
# Import from the requested working directory in a fresh interpreter. This
# excludes Python startup and isolates the two identically named packages.
WORKER = """
import json, sys
from time import process_time
from pathlib import Path
from experiments.school import school
import htemtl.model

for module in (school, htemtl.model):
    assert Path(module.__file__).resolve().is_relative_to(Path.cwd())
path, seed = sys.argv[1], int(sys.argv[2])
start = process_time()
rows = school.trial((path, seed), ablate=True)
elapsed = process_time() - start
data, _ = school.load_school(path, seed)
train, val, _ = school.transform(*school.fold(data, 0), partial=.6)
models = list(school.candidates(train, ablate=True))
def score():
    if hasattr(school, '_validation_rmse'):
        return school._validation_rmse(val, models)
    return [school.metrics(*val, w, regression=True)[0] for _, _, w in models]
reference = score()
start = process_time()
for _ in range(20):
    score()
score_time = (process_time() - start) / 20
print(json.dumps([rows, elapsed, reference, score_time]))
"""


def memory(checkout):
    """Peak temporaries for one objective call with School-like dimensions."""
    code = """
import json, tracemalloc
import numpy as np
from htemtl import model
rng = np.random.default_rng(16000)
d, t = 28, 139
x = rng.normal(size=(t, 120, d))
y = rng.normal(size=(t, 120))
loss = model.PreparedTasks(x, y, regression=True).loss
peaks = []
for hidden in (True, False):
    w = rng.normal(size=d*t + 2*d*(t + hidden*d))
    args = w, loss, 1., 1., .1, 2, 1., hidden
    model._objective(*args)
    tracemalloc.start()
    result = model._objective(*args)
    peaks.append(tracemalloc.get_traced_memory()[1])
    tracemalloc.stop()
print(json.dumps(peaks))
"""
    return json.loads(subprocess.check_output([sys.executable, "-c", code],
                                              cwd=checkout, text=True))


def trial(path, baseline, seed):
    pair = [None, None]
    for i in ((0, 1) if seed % 2 == 0 else (1, 0)):
        pair[i] = json.loads(subprocess.check_output(
            [sys.executable, "-c", WORKER, str(path.resolve()), str(seed)],
            cwd=(baseline, ROOT)[i], text=True))
    (old, t0, y0, s0), (new, t1, y1, s1) = pair
    if [r[:5] for r in old] != [r[:5] for r in new]:
        raise ValueError("Different selected settings")
    a, b = (np.array([r[5:] for r in rows]) for rows in (old, new))
    np.testing.assert_allclose(a, b, atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(y0, y1, atol=1.e-8, rtol=0.)
    return dict(seed=seed, old_s=t0, new_s=t1, score_old_s=s0, score_new_s=s1,
                max_grid_gap=max(abs(np.subtract(y0, y1))),
                max_cv_gap=max(abs(a[:, 0]-b[:, 0])),
                max_test_gap=np.max(abs(a[:, 1:]-b[:, 1:])))


def report(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if sorted(int(r["seed"]) for r in rows) != list(SEEDS):
        raise ValueError("Missing or duplicate seeds")
    for prefix in ("", "score_"):
        t0, t1 = (np.array([float(r[prefix+k]) for r in rows]) for k in ("old_s", "new_s"))
        print(prefix or "total", np.median(t0), np.median(t1),
              "speedup", np.median(t0/t1), "wins", sum(t0 > t1))
    for key in ("max_grid_gap", "max_cv_gap", "max_test_gap"):
        print(key, max(float(r[key]) for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--school", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("-o", type=Path)
    args = parser.parse_args()
    if bool(args.school) != bool(args.o) or (args.o and not args.baseline):
        parser.error("Supply --school, --baseline and -o together for a fresh run")
    if args.baseline:
        if args.baseline.resolve() == ROOT:
            parser.error("Use a separate checkout for --baseline")
        print("Objective peak bytes (hidden, observed-only):",
              memory(args.baseline), "to", memory(ROOT))
    if args.o:
        with args.o.open("x", newline="") as f:
            for seed in SEEDS:
                row = trial(args.school, args.baseline, seed)
                if not f.tell():
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
    report(args.o or RESULTS / "school_cv.csv")
