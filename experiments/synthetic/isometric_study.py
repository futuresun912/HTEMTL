"""Paired transfer, initialization and direct-restart checks on fresh draws."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments.synthetic import bilateral
from experiments.synthetic import isometric
from htemtl.model import metrics
from htemtl.spectral_pair import fit as direct
from experiments.synthetic.spectral_study import PENALTIES, population, write
from experiments.synthetic.synthetic import grouping, synthetic

DEV = range(9412, 9428)
GRID = ((9, .03, 1.), (9, .03, 1.5), (9, .03, 2.), (9, .01, 1.5),
        (9, .01, 2.), (12, .01, 1.5), (12, .03, 1.5), (12, .03, 1.))
SEEDS = range(9500, 9536)
TIMED = ("polar", "frame", "warm")
ARMS = TIMED + ("observed", "independent_observed", "restart", "restart_observed",
                "shallow", "proposal")
METRICS = ("er", "auc", "population_er", "population_auc", "pair_auc")


def develop():
    for seed in DEV:
        training, valid, _, _ = synthetic(seed)
        for steps, floor, relaxation in GRID:
            _, _, q = isometric._prepare(training, steps, floor, relaxation)
            er, auc = metrics(*valid, q)
            yield dict(seed=seed, steps=steps, floor=floor, relaxation=relaxation,
                       val_er=er, val_auc=auc)


def select(path):
    results = {k: {} for k in GRID}
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            key = (int(row["steps"]), float(row["floor"]), float(row["relaxation"]))
            seed = int(row["seed"])
            er, auc = float(row["val_er"]), float(row["val_auc"])
            if (key not in results or seed not in DEV or seed in results[key]
                    or not (0 <= er <= 1 and 0 <= auc <= 1)):
                raise ValueError("Invalid development result")
            results[key][seed] = er - auc
    if any(set(d) != set(DEV) for d in results.values()):
        raise ValueError("Incomplete validation sweep")
    return min(GRID, key=lambda k: np.mean(list(results[k].values())))


def experiment(training, seed):
    """Time complete fits with rotating order, excluding generation and scoring."""
    offset = seed % len(TIMED)
    results = {}
    for arm in TIMED[offset:] + TIMED[:offset]:
        start = process_time()
        prepared = (isometric.prepare(training) if arm == "warm"
                    else bilateral.prepare(training, refresh=True))
        middle = process_time()
        fit = (bilateral.fit(*prepared, accelerated=True, iterations=12)
               if arm == "polar" else isometric.fit(*prepared))
        end = process_time()
        results[arm] = fit, middle-start, end-middle
        if arm == "warm":
            warm = prepared
    task, _, q = warm
    for name, fn in [("observed", isometric.fit), ("independent_observed", bilateral.fit)]:
        results[name] = fn(*warm, hidden=False), None, None
    for name, depth, hidden in [("restart", 2, True), ("restart_observed", 2, False),
                                ("shallow", 1, True)]:
        model, trace = direct(task, q, *PENALTIES, depth=depth, hidden=hidden, rate=.1)
        results[name] = (model, trace, None, None), None, None
    return results, q


def rows():
    for seed in range(SEEDS.start-1, SEEDS.stop):
        training, _, test, teacher = synthetic(seed)
        results, q = experiment(training, seed)
        if seed not in SEEDS:
            continue
        for arm in ARMS:
            row = dict(seed=seed, arm=arm, initial=None, objective=None, fraction=None,
                       map_cost=None, bound=None, prep_s=None, fit_s=None, pair_auc=None)
            if arm == "proposal":
                w = q
            else:
                (model, trace, proposal, fraction), prep_s, fit_s = results[arm]
                w = model.W
                np.testing.assert_allclose(w, model.reconstruct(), atol=1.e-11)
                if not np.isfinite(trace).all() or np.any(np.diff(trace) >= 0.):
                    raise ArithmeticError("Invalid training trace")
                row.update(initial=trace[0], objective=model.objective, fraction=fraction,
                           pair_auc=grouping(model.Z[-1].dense()), prep_s=prep_s, fit_s=fit_s)
                if proposal is not None:
                    row.update(map_cost=proposal.cost, bound=proposal.bound)
            er, auc = metrics(*test, w)
            per, pauc = population(w, teacher)
            yield dict(row, er=er, auc=auc, population_er=per, population_auc=pauc)
        print("Completed", seed, flush=True)


def read(path):
    data = {arm: {} for arm in ARMS}
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            arm, seed = row.pop("arm"), int(row.pop("seed"))
            if arm not in data or seed not in SEEDS or seed in data[arm]:
                raise ValueError("Unexpected arm or trial")
            r = {k: float(v) for k, v in row.items() if v}
            keys = METRICS[:-1] if arm == "proposal" else METRICS
            if not np.isfinite(list(r.values())).all() or not all(0 <= r[k] <= 1 for k in keys):
                raise ValueError("Invalid metrics")
            if arm != "proposal" and not 0 <= r["objective"] <= r["initial"]:
                raise ValueError("Invalid objective")
            if arm in TIMED and min(r["prep_s"], r["fit_s"]) <= 0:
                raise ValueError("Invalid CPU times")
            if arm in TIMED + ("observed", "independent_observed"):
                if not (0 <= r["fraction"] <= 1 and 0 <= r["bound"] <= r["map_cost"]+1.e-10):
                    raise ValueError("Invalid step or certificate")
                if arm != "polar" and r["bound"] != r["map_cost"]:
                    raise ValueError("Expected closed-form proposal")
            data[arm][seed] = r
    if any(set(d) != set(SEEDS) for d in data.values()):
        raise ValueError("Incomplete archive")
    for seed in SEEDS:
        if data["warm"][seed]["initial"] != data["observed"][seed]["initial"]:
            raise ValueError("Unmatched starting point")
    return data


def summary(path):
    data = read(path)

    def values(arm, key):
        return np.array([data[arm][seed][key] for seed in SEEDS])

    def cpu(arm):
        return values(arm, "prep_s") + values(arm, "fit_s")

    print("Means", *METRICS, "objective")
    for arm in ARMS:
        keys = METRICS[:-1] if arm == "proposal" else METRICS + ("objective",)
        print(arm, *(round(values(arm, k).mean(), 8) for k in keys))
        if arm in TIMED:
            print("  median CPU ms, prep, fit, total", np.median(values(arm, "prep_s"))*1000,
                  np.median(values(arm, "fit_s"))*1000, np.median(cpu(arm))*1000,
                  "faster", sum(cpu(arm) < cpu("polar")), "full", sum(values(arm, "fraction") == 1))
    idx = np.random.default_rng(SEEDS.start).integers(len(SEEDS), size=(20000, len(SEEDS)))
    for control in ARMS:
        if control == "warm":
            continue
        for metric in METRICS[:-1] if control == "proposal" else METRICS:
            gain = (values("warm", metric) - values(control, metric))
            if metric.endswith("er"):
                gain *= -1.
            print("warm vs", control, metric, gain.mean(), sum(gain > 0),
                  np.percentile(gain[idx].mean(1), [2.5, 97.5]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("-o", type=Path, help="Run and write paired results")
    mode.add_argument("--summary", type=Path, help="Verify and summarize a saved run")
    mode.add_argument("--develop", type=Path, help="Write the validation sweep")
    args = parser.parse_args()
    if args.develop:
        write(develop(), args.develop)
        print("Selected settings", select(args.develop))
    else:
        if args.o:
            write(rows(), args.o)
        summary(args.o or args.summary)
