"""Compare School selection and refitting with an earlier checkout."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments import RESULTS

ROOT = Path(__file__).resolve().parents[2]
SEEDS = range(19000, 19008)
MODES = ("all", "HTEMTL", "pHTEMTL")

# Run imports outside the clock. The earlier selector computes all five
# grids. Use the same selection time for each of its three refit options.
WORKER = """
from pathlib import Path
import json, sys
from time import process_time
import numpy as np
from experiments.school import school_update as study
import htemtl.model

for mod in (study, htemtl.model):
    assert Path(mod.__file__).resolve().is_relative_to(Path.cwd())
path, seed, version = sys.argv[1], int(sys.argv[2]), sys.argv[3]
train, (x, y) = study.load_school(path, seed)
result = {}
start = process_time()
best, means = study.select(train)
selection = process_time()-start
modes = ["all", "HTEMTL", "pHTEMTL"]
for key in modes[::1 if seed % 2 == 0 else -1]:
    start = process_time()
    if key == "all" or version == "earlier":
        choices = best if key == "all" else {key: best[key]}
        models = study.refit(train, choices)
        elapsed = selection + process_time()-start
        info = {}
        for name, (a, b) in models.items():
            pred = [z @ w + v for z, w, v in zip(x, a.T, b, strict=True)]
            info[name] = choices[name], means[name][choices[name]], pred
    else:
        model = study.fit_school(*train, method=key)
        elapsed = process_time()-start
        info = {key: (model.settings, model.cv_rmse, model.predict(x))}
    rows = []
    for name, (settings, cv, pred) in info.items():
        e = np.concatenate(pred) - np.concatenate(y)
        rows.append([name, settings, cv, np.sqrt(np.mean(e**2)), np.abs(e).mean()])
    result[key] = elapsed, rows
print(json.dumps(result))
"""


def trial(path, baseline, seed):
    runs = {}
    order = (("earlier", baseline), ("current", ROOT))
    for version, folder in order[::1 if seed % 2 == 0 else -1]:
        runs[version] = json.loads(subprocess.check_output(
            [sys.executable, "-c", WORKER, str(path.resolve()), str(seed), version],
            cwd=folder, text=True))
    for mode in MODES:
        old, a = runs["earlier"][mode]
        new, b = runs["current"][mode]
        if [r[:2] for r in a] != [r[:2] for r in b]:
            raise ValueError("Different methods or selected settings")
        x, y = (np.array([r[2:] for r in rows]) for rows in (a, b))
        np.testing.assert_allclose(x, y, atol=1.e-8, rtol=0., equal_nan=False)
        gap = np.abs(x-y)
        yield dict(seed=seed, requested=mode, old_s=old, new_s=new,
                   matching_settings=len(a), max_cv_gap=gap[:, 0].max(),
                   max_rmse_gap=gap[:, 1].max(), max_mae_gap=gap[:, 2].max())


def held_out(path, output):
    """Archive each calibrated model and its observed-only control once per seed."""
    from experiments.school.school_update import _updated

    with output.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("seed model lam gamma beta cv_rmse rmse mae shift alpha".split())
        for seed in SEEDS:
            for row in _updated(path, seed):
                if row[8] == "calibrated":
                    writer.writerow(row[:8] + row[9:])


def errors(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    expected = ("STL", "pooled", "HTEMTL", "pHTEMTL", "pHTEMTL-L0", "pHTEMTL-L0-matched")
    if len(rows) != len(expected)*len(SEEDS):
        raise ValueError("Unexpected number of predictions")
    for name in expected:
        group = [r for r in rows if r["model"] == name]
        if sorted(int(r["seed"]) for r in group) != list(SEEDS):
            raise ValueError("Missing or duplicate predictions")
        v = np.array([[r["rmse"], r["mae"]] for r in group], float)
        print(name, "RMSE / MAE", v.mean(0).round(6), "sd", v.std(0, ddof=1).round(6))


def report(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    repeats = max((int(r["repeat"]) for r in rows), default=0)
    expected = [(i, s, m) for i in range(1, repeats+1) for s in SEEDS for m in MODES]
    ids = [(int(r["repeat"]), int(r["seed"]), r["requested"]) for r in rows]
    if not ids or sorted(ids) != sorted(expected):
        raise ValueError("Missing or duplicate comparisons")
    for mode in MODES:
        group = [r for r in rows if r["requested"] == mode]
        a, b = (np.array([float(r[key]) for r in group]) for key in ("old_s", "new_s"))
        print(mode, "median CPU s", np.median(a), np.median(b),
              "paired speedup", np.median(a/b), "wins", sum(a > b))
    for key in ("max_cv_gap", "max_rmse_gap", "max_mae_gap"):
        print(key, max(float(r[key]) for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--school", type=Path)
    p.add_argument("--scores", action="store_true", help="Report held-out errors instead of timing")
    p.add_argument("--baseline", type=Path)
    p.add_argument("--repeats", type=int, default=1, help="Timing passes per split")
    p.add_argument("-o", type=Path)
    args = p.parse_args()
    if args.scores:
        if args.baseline or args.repeats != 1 or bool(args.school) != bool(args.o):
            p.error("For --scores supply both --school and -o, or neither")
        if args.o:
            held_out(args.school, args.o)
        errors(args.o or RESULTS / "school_scores.csv")
        raise SystemExit
    if args.repeats < 1 or (args.repeats != 1 and not args.o):
        p.error("Use a positive --repeats count with a fresh output path")
    if len({bool(args.school), bool(args.baseline), bool(args.o)}) != 1:
        p.error("Provide --school, --baseline and a fresh -o path together")
    if args.o:
        if args.baseline.resolve() == ROOT:
            p.error("Use a separate baseline checkout")
        with args.o.open("x", newline="") as f:
            writer = None
            for repeat in range(1, args.repeats+1):
                for seed in SEEDS:
                    for row in trial(args.school, args.baseline, seed):
                        data = dict(repeat=repeat, **row)
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=data, lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(data)
                        f.flush()
    report(args.o or RESULTS / "school_fit.csv")
