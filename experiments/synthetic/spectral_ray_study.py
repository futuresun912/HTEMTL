"""Development, paired confirmation and same-update timings for SpectralRay."""
import argparse
import csv
from itertools import product
from pathlib import Path
from time import process_time

import numpy as np

from experiments import RESULTS
from htemtl.model import metrics
from experiments.synthetic.isometric import prepare
from htemtl.spectral_ray import SpectralRay
from htemtl.spectral_step import DirectStep
from experiments.synthetic.spectral_step_study import settings, CHOICE
from experiments.synthetic.spectral_study import population, write
from experiments.synthetic.synthetic import synthetic, grouping


DEV = range(10150, 10214)
GRID = (.04, .07, .10, .13, .16, .20, .24)
SEEDS = range(11000, 11256)
PAR = tuple(settings(CHOICE).values())[:3]


def development():
    for i in DEV:
        tr, va, _, _ = synthetic(i)
        task, _, q = prepare(tr)
        ray = SpectralRay(task, q)
        for h in (True, False):
            fits = ray.sweep(*PAR, GRID, hidden=h)
            for r, (m, trace, step) in zip(GRID, fits, strict=True):
                er, auc = metrics(*va, m.W)
                yield dict(seed=i, hidden=int(h), radius=r, accepted=step, val_er=er, val_auc=auc)


def selection(path):
    data = {}
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            i, h, r = int(row["seed"]), int(row["hidden"]), float(row["radius"])
            key = i, h, r
            er, auc = float(row["val_er"]), float(row["val_auc"])
            if (key in data or not 0 <= er <= 1 or not 0 <= auc <= 1 or
                    not 0 <= float(row["accepted"]) <= r):
                raise ValueError("Invalid or repeated development result")
            data[key] = (er, auc)
    if set(data) != set(product(DEV, (1, 0), GRID)):
        raise ValueError("Unexpected development grid")
    def best(arms):
        # AUC primary, ER used to break ties. Also report a symmetric setting.
        def score(r):
            er, auc = np.mean([data[i, h, r] for i in DEV for h in arms], axis=0)
            return -auc, er
        return min(GRID, key=score)
    return best([1, 0]), best([1]), best([0])


def confirm(radii, seeds=SEEDS, *, initializer=prepare):
    """Compare both arms at a common radius and after tuning separately."""
    common, with_l, no_l = radii
    for seed in seeds:
        tr, _, te, teacher = synthetic(seed)
        task, _, q = initializer(tr)
        ray = SpectralRay(task, q)
        prev = DirectStep(task, q)
        fits = {}
        for h in (True, False):
            setting = with_l if h else no_l
            arm = "hidden" if h else "observed"
            pair = ray.fit(*PAR, radius=common, hidden=h)
            fits[arm] = pair
            if setting != common:
                fits["tuned_"+arm] = ray.fit(*PAR, radius=setting, hidden=h)
            fits["previous_"+arm] = prev.fit(**settings(CHOICE), hidden=h)
        for arm in ("Q", *fits):
            stats = dict(seed=seed, arm=arm, radius=None, initial=None,
                         objective=None, rank=None, base_rank=None, pair_auc=None)
            if arm == "Q":
                w = q
            else:
                m, trace, radius = fits[arm]
                w = m.W
                np.testing.assert_allclose(m.reconstruct(), w, atol=1.e-10, rtol=1.e-10)
                if not np.isfinite(trace).all() or np.any(np.diff(trace) >= 0.):
                    raise ArithmeticError("Invalid objective history")
                stats.update(radius=radius, initial=trace[0], objective=trace[-1],
                             rank=np.linalg.matrix_rank(w), base_rank=np.linalg.matrix_rank(m.W1),
                             pair_auc=grouping(m.Z[-1].dense()))
            er, auc = metrics(*te, w)
            per, pauc = population(w, teacher)
            yield dict(**stats, er=er, auc=auc, population_er=per, population_auc=pauc)


TIMING = range(10230, 10242)


def timing():
    """Single-thread CPU from prepared inputs, excluding evaluation and checks."""
    for seed in range(TIMING.start-1, TIMING.stop):
        task, _, q = prepare(synthetic(seed)[0])
        for batch in ((True, False) if seed % 2 else (False, True)):
            t = process_time()
            if batch:
                ray = SpectralRay(task, q)
                fast = [a for h in (True, False) for a in ray.sweep(*PAR, GRID, hidden=h)]
                fast_s = process_time()-t
            else:
                slow = [SpectralRay(task, q).fit(*PAR, radius=r, hidden=h)
                        for h in (True, False) for r in GRID]
                slow_s = process_time()-t
        gap, diff = 0., 0.
        for (m, a, r), (n, b, s) in zip(slow, fast, strict=True):
            if r != s:
                raise ArithmeticError("Changed line search outcome")
            gap = max(gap, np.max(np.abs(m.W-n.W)))
            diff = max(diff, np.max(np.abs(np.subtract(a, b))))
        if gap > 1.e-10 or diff > 1.e-10:
            raise ArithmeticError("Disagreement between individual and batched fits")
        if seed in TIMING:
            yield dict(seed=seed, fits=len(fast), separate_s=slow_s, batched_s=fast_s,
                       speedup=slow_s/fast_s, max_prediction_weight_gap=gap, max_trace_gap=diff)


KEYS = ("er", "auc", "population_er", "population_auc", "pair_auc")


def read_results(path, radii):
    common, hidden, observed = radii
    expected = {"hidden": common, "observed": common,
                "previous_hidden": settings(CHOICE)["radius"],
                "previous_observed": settings(CHOICE)["radius"]}
    tuned = {}
    for arm, r in (("hidden", hidden), ("observed", observed)):
        name = "tuned_"+arm if r != common else arm
        tuned[arm] = name
        expected[name] = r
    records = {}
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            seed, arm = int(row.pop("seed")), row.pop("arm")
            key = seed, arm
            if key in records or seed not in SEEDS or arm not in ("Q", *expected):
                raise ValueError("Invalid or duplicate confirmation entry")
            x = {k: float(v) for k, v in row.items() if v}
            metrics_needed = KEYS[:-1] if arm == "Q" else KEYS
            if (not np.isfinite(list(x.values())).all() or
                    not all(0. <= x[k] <= 1. for k in metrics_needed)):
                raise ValueError("Invalid metric")
            if arm != "Q":
                if (not 0. <= x["radius"] <= expected[arm] or
                        x["objective"] > x["initial"] or
                        (x["radius"] > 0.) != (x["objective"] < x["initial"])):
                    raise ValueError("Invalid update")
            records[key] = x
    if set(records) != set(product(SEEDS, ("Q", *expected))):
        raise ValueError("Missing confirmation row")
    for i in SEEDS:
        for arm in expected:
            control = "hidden" if arm.endswith("hidden") else "observed"
            if records[i, arm]["initial"] != records[i, control]["initial"]:
                raise ValueError("Mismatched initial objective")
    return records, tuned


def delta(x):
    """Paired effect and two-sided 95% Student interval over independent problems."""
    from scipy.stats import t
    estimate = x.mean()
    width = t.ppf(.975, len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return estimate, estimate-width, estimate+width


def summary(folder):
    radii = selection(folder/"spectral_ray_dev.csv")
    data, tuned = read_results(folder/"spectral_ray.csv", radii)
    print("Common, hidden and observed radii", *radii)

    def series(arm, key):
        return np.array([data[i, arm][key] for i in SEEDS])

    print("Means", *KEYS, "rank base_rank initial objective")
    for i, arm in data:
        if i == SEEDS.start:
            keys = KEYS[:-1] if arm == "Q" else (*KEYS, "rank", "base_rank", "initial", "objective")
            print(arm, *(f"{series(arm, k).mean():.9f}" for k in keys))

    contrasts = [("hidden", "observed"), (tuned["hidden"], tuned["observed"]),
                 ("hidden", "previous_hidden"), ("hidden", "Q"),
                 ("previous_hidden", "previous_observed")]
    for a, b in dict.fromkeys(contrasts):
        for k in KEYS[:-1] if b == "Q" else KEYS:
            x = (series(a, k) - series(b, k))*(-1. if k.endswith("er") else 1.)
            print(a, b, k, "{:.9f} [{:.9f}, {:.9f}]".format(*delta(x)), sum(x > 0), sum(x < 0))

    with (folder/"spectral_ray_time.csv").open(newline="") as f:
        timing_rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    if sorted(r["seed"] for r in timing_rows) != list(TIMING):
        raise ValueError("Invalid timing seeds")
    for row in timing_rows:
        if (row["fits"] != 2*len(GRID) or min(row["separate_s"], row["batched_s"]) <= 0.
                or not np.isclose(row["speedup"], row["separate_s"]/row["batched_s"])
                or not 0 <= row["max_trace_gap"] < 1.e-9
                or not 0 <= row["max_prediction_weight_gap"] < 1.e-9):
            raise ValueError("Invalid timing row")
    for k in ("separate_s", "batched_s", "speedup", "max_prediction_weight_gap", "max_trace_gap"):
        values = [r[k] for r in timing_rows]
        print(k, min(values), np.median(values), max(values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Write a complete new study to this new directory")
    args = parser.parse_args()
    if args.run:
        args.run.mkdir(parents=True, exist_ok=False)
        path = args.run/"spectral_ray_dev.csv"
        write(development(), path)
        write(confirm(selection(path)), args.run/"spectral_ray.csv")
        write(timing(), args.run/"spectral_ray_time.csv")
    summary(args.run or RESULTS)
