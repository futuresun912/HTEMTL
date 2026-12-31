"""Time the same calibrated School protocol in two separate checkouts."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments import RESULTS

ROOT = Path(__file__).resolve().parents[2]
SEEDS = range(18000, 18006)

# Run both checkouts in fresh processes. Time the calibrated suite, and
# independently measure the first validation fold with coefficients fixed.
WORKER = """
import json, sys, tracemalloc
from pathlib import Path
from time import process_time
from experiments.school import school_update as study
import htemtl.model

for module in (study, htemtl.model):
    assert Path(module.__file__).resolve().is_relative_to(Path.cwd())
path, seed = sys.argv[1], int(sys.argv[2])
start = process_time()
rows = study._updated(path, seed)
elapsed = process_time() - start

training, _ = study.load_school(path, seed)
x, y, xv, yv, tasks = next(study._folds(*training))
data = study.WithinSchool(x, y)
fits = list(study.candidates(data, power=1.))
pars = study._parameters(data, study._sums(x, y), fits)
def score():
    return study._errors(pars, xv, yv, tasks)
score()
tracemalloc.start()
grid = score()
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
start = process_time()
for _ in range(20):
    score()
scoring = (process_time() - start)/20
print(json.dumps([rows, elapsed, grid.tolist(), scoring, peak]))
"""


def pair(path, baseline, seed):
    runs = [None, None]
    for i in ((0, 1) if seed % 2 == 0 else (1, 0)):
        runs[i] = json.loads(subprocess.check_output(
            [sys.executable, "-c", WORKER, str(path.resolve()), str(seed)],
            cwd=(baseline, ROOT)[i], text=True))
    (a, t0, g0, s0, p0), (b, t1, g1, s1, p1) = runs
    if [r[:5]+r[8:] for r in a] != [r[:5]+r[8:] for r in b]:
        raise ValueError("Different regularization, shift or cohort penalty")
    scores = [np.array([r[5:8] for r in rows]) for rows in (a, b)]
    for old, new in (scores, (g0, g1)):
        np.testing.assert_allclose(old, new, atol=1.e-8, rtol=0., equal_nan=False)
    gap = np.abs(scores[0]-scores[1])
    return dict(seed=seed, old_s=t0, new_s=t1, score_old_s=s0, score_new_s=s1,
                old_peak=p0, new_peak=p1, matching_settings=len(a),
                max_grid_gap=np.abs(np.subtract(g0, g1)).max(),
                max_cv_gap=gap[:, 0].max(), max_test_gap=gap[:, 1:].max())


def spectral(school, baseline):
    """Alternate both envelopes on the exact same training predictors."""
    from importlib.util import module_from_spec, spec_from_file_location
    from time import process_time
    import tracemalloc
    from unittest.mock import patch
    import htemtl.model as ht
    from experiments.school import school_update as study

    spec = spec_from_file_location("earlier", baseline / "htemtl/model.py")
    earlier = module_from_spec(spec)
    spec.loader.exec_module(earlier)
    functions = earlier._envelope, ht._envelope
    training, _ = study.load_school(school, 17900)
    x, y, *_ = next(study._folds(*training))
    data = study.WithinSchool(x, y)
    calls = []

    def record(w, lam, gamma):
        calls.append((w.copy(order="K"), lam, gamma))
        return functions[1](w, lam, gamma)

    with patch.object(ht, "_envelope", record):
        list(study.candidates(data, power=1.))
    peaks = []
    for args in calls:
        old, new = (f(*args) for f in functions)
        np.testing.assert_allclose(old[0], new[0], rtol=0., atol=1.e-11)
        np.testing.assert_allclose(old[1], new[1], rtol=0., atol=1.e-11)
    for fn in functions:
        tracemalloc.start()
        for args in calls:
            fn(*args)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    times = np.empty((2, 32))
    for rep in range(times.shape[1]):
        for i in ((0, 1) if rep % 2 == 0 else (1, 0)):
            fn = functions[i]
            start = process_time()
            for args in calls:
                fn(*args)
            times[i, rep] = (process_time()-start) / len(calls)
    print("Evaluations per batch", len(calls), "peak bytes", peaks)
    print("Median CPU microseconds", np.median(times, axis=1)*1e6,
          "median paired ratio", np.median(times[0]/times[1]),
          "wins", sum(times[0] > times[1]), "/", times.shape[1])


def report(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    repeats = max((int(r["repeat"]) for r in rows), default=0)
    ids = sorted((int(r["repeat"]), int(r["seed"])) for r in rows)
    if not ids or ids != [(i, s) for i in range(1, repeats+1) for s in SEEDS]:
        raise ValueError("Missing or duplicate splits")
    for label, key in (("Full CPU s", "{}_s"), ("Scoring CPU s", "score_{}_s"),
                       ("Scoring peak bytes", "{}_peak")):
        a, b = (np.array([float(r[key.format(k)]) for r in rows]) for k in ("old", "new"))
        print(label, np.median(a), "to", np.median(b), "median ratio", np.median(a/b),
              "wins", sum(a > b))
    print("Matching settings across", repeats, "passes", sum(int(r["matching_settings"]) for r in rows))
    for key in ("max_grid_gap", "max_cv_gap", "max_test_gap"):
        print(key, max(float(r[key]) for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--school", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("-o", type=Path)
    p.add_argument("--repeats", type=int, default=1, help="Timing passes per split")
    p.add_argument("--spectral", action="store_true", help="Only compare spectral evaluations")
    args = p.parse_args()
    if args.repeats < 1 or (args.repeats != 1 and not args.o):
        p.error("Use a positive --repeats count with a fresh output path")
    if args.spectral:
        if not args.baseline or not args.school or args.o or args.baseline.resolve() == ROOT:
            p.error("Use --spectral with --school and a separate --baseline")
        spectral(args.school, args.baseline)
        raise SystemExit
    if len({bool(args.school), bool(args.baseline), bool(args.o)}) > 1:
        p.error("Supply --school, --baseline and -o for a new comparison")
    if args.o:
        if args.baseline.resolve() == ROOT:
            p.error("Use a separate checkout for --baseline")
        with args.o.open("x", newline="") as f:
            for repeat in range(1, args.repeats+1):
                for seed in SEEDS:
                    row = dict(repeat=repeat, **pair(args.school, args.baseline, seed))
                    if repeat == 1 and seed == SEEDS.start:
                        writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
    report(args.o or RESULTS / "school_performance.csv")
