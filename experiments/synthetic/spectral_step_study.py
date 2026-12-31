"""Matched output starts, paired controls and timing for spectral_step."""
import argparse
import csv
from itertools import product
from pathlib import Path
from time import process_time

import numpy as np

from experiments import RESULTS
from htemtl.model import metrics
from experiments.synthetic.isometric import prepare
from htemtl.spectral_pair import fit as previous
from htemtl.spectral_step import DirectStep
from experiments.synthetic.spectral_study import PENALTIES, population, write
from experiments.synthetic.synthetic import grouping, synthetic


DEV = range(9640, 9656)
GRID = tuple(product((30, 60, 180), (1, 2), (.1, 1.), (.03, .07, .15)))
SEEDS = range(9700, 9764)


def settings(key):
    scale, relative, damping, radius = key
    return dict(lam=scale*relative*PENALTIES[0], gamma=scale*PENALTIES[1],
                beta=scale*PENALTIES[2], radius=radius, damping=damping)


def develop():
    for seed in DEV:
        training, valid, _, _ = synthetic(seed)
        task, _, q = prepare(training)
        path = DirectStep(task, q)
        for key in GRID:
            for hidden in (True, False):
                model, trace, radius = path.fit(**settings(key), hidden=hidden)
                er, auc = metrics(*valid, model.W)
                yield dict(seed=seed, scale=key[0], relative=key[1], damping=key[2],
                           radius=key[3], hidden=int(hidden), accepted=radius,
                           val_er=er, val_auc=auc)
        print("Development", seed, flush=True)


def select(path):
    """Select a shared grid point symmetrically and separate optima by arm."""
    grid = {key: {} for key in GRID}
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            k = tuple(float(row[t]) for t in ("scale", "relative", "damping", "radius"))
            index = int(row["seed"]), int(row["hidden"])
            er, auc = float(row["val_er"]), float(row["val_auc"])
            if (k not in grid or index[0] not in DEV or index[1] not in (0, 1)
                    or index in grid[k] or not (0 <= er <= 1 and 0 <= auc <= 1)):
                raise ValueError("Invalid or duplicate validation result")
            grid[k][index] = er-auc
    if any(len(records) != 2*len(DEV) for records in grid.values()):
        raise ValueError("Incomplete validation grid")

    def best(arms):
        return min(GRID, key=lambda k: np.mean([grid[k][i, h] for i in DEV for h in arms]))
    return best((1, 0)), best((1,)), best((0,))


# Shared, hidden-only and observed-only validation sweeps gave the same choice.
CHOICE = (180, 2, .1, .07)
ARMS = ("Q", "restart", "hidden", "observed", "free_hidden", "free_observed",
        "five_hidden", "five_observed", "shallow")
METRICS = ("er", "auc", "population_er", "population_auc", "pair_auc")


def paired(task, q, seed):
    """Both unrestricted arms start from q. The profile creates the layer maps."""
    hp = settings(CHOICE)
    fits = {}

    def store(name, model, trace, radius=None):
        np.testing.assert_allclose(model.reconstruct(), model.W, atol=2.e-11, rtol=1.e-11)
        if not np.isfinite(trace).all() or np.any(np.diff(trace) >= 0.):
            raise ArithmeticError("Invalid training trace")
        fits[name] = model, trace, radius

    store("restart", *previous(task, q, *PENALTIES, rate=.1))
    store("shallow", *previous(task, q, *PENALTIES, depth=1, rate=.1))
    path = DirectStep(task, q)
    for hidden in ((True, False) if seed % 2 else (False, True)):
        name = "hidden" if hidden else "observed"
        m, trace, r = path.fit(**hp, hidden=hidden)
        store(name, m, trace, r)
        store("free_"+name, *path.fit(**hp, hidden=hidden, safeguard=False))
        full = list(trace)
        for _ in range(4):
            if r == 0.:
                break
            m, tail, r = DirectStep(task, m.W).fit(**hp, hidden=hidden)
            np.testing.assert_allclose(tail[0], full[-1], atol=1.e-11)
            full.extend(tail[1:])
        store("five_"+name, m, full, r)
    return fits


def confirm():
    hp = settings(CHOICE)
    for seed in SEEDS:
        train, _, test, teacher = synthetic(seed)
        task, _, q = prepare(train)
        fits = paired(task, q, seed)
        for name in ARMS:
            row = dict(seed=seed, arm=name, initial=None, objective=None, steps=None,
                       last_radius=None, pair_auc=None, base_rank=None, rank=None,
                       fixed_observed=None)
            if name == "Q":
                w = q
            else:
                model, trace, radius = fits[name]
                w = model.W
                row.update(initial=trace[0], objective=model.objective,
                           steps=len(trace)-1, last_radius=radius,
                           base_rank=np.linalg.matrix_rank(model.W1),
                           rank=np.linalg.matrix_rank(w),
                           pair_auc=grouping(model.Z[-1].dense()))
                if name == "hidden":
                    # Best conditional L=0 cost at the already fitted output.
                    control, _ = previous(task, w, hp["lam"], hp["gamma"], hp["beta"],
                                          steps=0, hidden=False)
                    np.testing.assert_allclose(control.reconstruct(), w, atol=1.e-10)
                    row.update(fixed_observed=control.objective)
            er, auc = metrics(*test, w)
            per, pauc = population(w, teacher)
            yield dict(row, er=er, auc=auc, population_er=per, population_auc=pauc)
        print("Confirmation", seed, flush=True)


def compare_frame():
    """Interleave full training paths from raw signed inputs after one warm-up."""
    from experiments.synthetic.isometric import fit as frame
    for seed in range(SEEDS.start-1, SEEDS.stop):
        training, _, test, teacher = synthetic(seed)
        for name in (("frame", "step") if seed % 2 else ("step", "frame")):
            start = process_time()
            task, p, q = prepare(training)
            prepared = process_time()
            if name == "step":
                model = DirectStep(task, q).fit(**settings(CHOICE))[0]
            else:
                model = frame(task, p, q)[0]
            end = process_time()
            if seed not in SEEDS:
                continue
            er, auc = metrics(*test, model.W)
            per, pauc = population(model.W, teacher)
            yield dict(seed=seed, arm=name, prep_s=prepared-start, fit_s=end-prepared,
                       total_s=end-start, er=er, auc=auc, population_er=per,
                       population_auc=pauc, pair_auc=grouping(model.Z[-1].dense()))


TIMES = range(9800, 9812)


def benchmark():
    """Repeated vs cached/blocked fits. Exclude preparation, scoring and comparison."""
    keys = [tuple(settings(k).values()) for k in GRID]
    for seed in range(TIMES.start-1, TIMES.stop):
        task, _, q = prepare(synthetic(seed)[0])
        for shared in ((True, False) if seed % 2 else (False, True)):
            start = process_time()
            if shared:
                path = DirectStep(task, q)
                fast = [result for h in (True, False) for result in path.sweep(keys, hidden=h)]
                fast_s = process_time()-start
            else:
                slow = [DirectStep(task, q).fit(**settings(k), hidden=h)
                        for h in (True, False) for k in GRID]
                slow_s = process_time()-start
        gap, value_gap = 0., 0.
        for (m, t, r), (a, b, c) in zip(slow, fast, strict=True):
            if r != c:
                raise ArithmeticError("Different line search outcomes")
            gap = max(gap, np.max(np.abs(m.W-a.W)))
            value_gap = max(value_gap, np.max(np.abs(np.subtract(t, b))))
            np.testing.assert_allclose(m.W, a.W, atol=1.e-11, rtol=1.e-11)
            np.testing.assert_allclose(t, b, atol=1.e-11, rtol=1.e-11)
        if seed in TIMES:
            yield dict(seed=seed, fits=len(slow), separate_s=slow_s, batched_s=fast_s,
                       paired_ratio=slow_s/fast_s, max_w_diff=gap, max_trace_diff=value_gap)
            print("Timing", seed, flush=True)


def _archive(path, seeds, arms):
    with Path(path).open(newline="") as f:
        data = {}
        for r in csv.DictReader(f):
            key = int(r.pop("seed")), r.pop("arm", None)
            if key in data:
                raise ValueError("Repeated row")
            d = {k: float(v) for k, v in r.items() if v}
            if (not np.isfinite(list(d.values())).all() or
                    any(not 0 <= d[k] <= 1 for k in METRICS if k in d)):
                raise ValueError("Invalid value")
            data[key] = d
    if set(data) != set(product(seeds, arms)):
        raise ValueError("Unexpected or missing results")
    return data


def summary(folder):
    if select(folder/"spectral_step_dev.csv") != (CHOICE,)*3:
        raise ValueError("Different selected settings")
    data = _archive(folder/"spectral_step.csv", SEEDS, ARMS)
    timed = _archive(folder/"spectral_step_frame.csv", SEEDS, ("frame", "step"))
    grid = _archive(folder/"spectral_step_time.csv", TIMES, (None,))

    def values(arm, key):
        source = timed if arm in ("frame", "step") else data
        return np.array([source[i, arm][key] for i in SEEDS])

    for arm in ARMS[1:]:
        if np.any(values(arm, "initial") < values(arm, "objective")):
            raise ValueError("Objective increase")
    for key in METRICS:
        np.testing.assert_allclose(values("step", key), values("hidden", key),
                                   atol=1.e-12, rtol=0.)
    if np.any(values("hidden", "fixed_observed")+1.e-10 < values("hidden", "objective")):
        raise ValueError("Fixed-output observed control has lower objective")
    print("Means", *METRICS, "objective base_rank rank")
    for arm in (*ARMS, "frame"):
        keys = METRICS[:-1] if arm == "Q" else METRICS
        if arm not in ("Q", "frame"):
            keys += ("objective", "base_rank", "rank")
        print(arm, *(round(values(arm, k).mean(), 8) for k in keys))
    print("Observed-only objective at fixed hidden output", values("hidden", "fixed_observed").mean())
    idx = np.random.default_rng(SEEDS.start).integers(len(SEEDS), size=(20000, len(SEEDS)))
    for arm, other in (("hidden", "observed"), ("hidden", "restart"), ("hidden", "frame"),
                       ("hidden", "Q"), ("free_hidden", "free_observed"),
                       ("five_hidden", "five_observed")):
        for key in METRICS[:-1] if other == "Q" else METRICS:
            gain = (values(arm, key)-values(other, key)) * (-1 if key.endswith("er") else 1)
            print(arm, other, key, gain.mean(), sum(gain > 0),
                  np.percentile(gain[idx].mean(1), (2.5, 97.5)))
    for k in ("prep_s", "fit_s", "total_s"):
        a, b = values("frame", k), values("step", k)
        print(k, "medians", np.median(a), np.median(b), "means", a.mean(), b.mean(),
              "faster", sum(b < a))
    for r in grid.values():
        if (r["fits"] != 2*len(GRID) or min(r["separate_s"], r["batched_s"]) <= 0 or
                max(r["max_w_diff"], r["max_trace_diff"]) > 1.e-9 or
                not np.isclose(r["paired_ratio"], r["separate_s"]/r["batched_s"])):
            raise ValueError("Check paired grid timings")
    for k in ("separate_s", "batched_s", "paired_ratio", "max_w_diff", "max_trace_diff"):
        x = [r[k] for r in grid.values()]
        print(k, "min / median / max", min(x), np.median(x), max(x))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, help="Write a fresh run to a new folder")
    args = p.parse_args()
    if args.run:
        args.run.mkdir(parents=True, exist_ok=False)
        dev = args.run/"spectral_step_dev.csv"
        write(develop(), dev)
        if select(dev) != (CHOICE,)*3:
            raise ValueError("Check development choices before confirmation")
        write(confirm(), args.run/"spectral_step.csv")
        write(compare_frame(), args.run/"spectral_step_frame.csv")
        write(benchmark(), args.run/"spectral_step_time.csv")
    summary(args.run or RESULTS)
