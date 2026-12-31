"""Paired solver and initialization checks on new Section 6.2 draws."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments import RESULTS
from experiments.synthetic.bilateral import fit, prepare
from htemtl.model import metrics
from htemtl.spectral_pair import fit as direct
from experiments.synthetic.spectral_study import PENALTIES, population, write
from experiments.synthetic.synthetic import grouping, synthetic

SEEDS = range(9300, 9332)
TIMED = ("v8", "polar6", "polar12", "polar24")
ARMS = TIMED + ("refresh", "observed", "half", "half_observed",
                "near", "near_observed", "restart", "restart_observed")


def measure(fn, *args, **kwargs):
    start = process_time()
    result = fn(*args, **kwargs)
    return result, process_time()-start


def runs(training, seed):
    """Time fits from the same prepared arrays using balanced cyclic order."""
    old, prep = measure(prepare, training)
    results = {}
    idx = seed % len(TIMED)
    for arm in TIMED[idx:]+TIMED[:idx]:
        budget = 24 if arm == "v8" else int(arm[5:])
        result, elapsed = measure(fit, *old, iterations=budget, accelerated=arm != "v8")
        results[arm] = result, old[1], old[2], prep, elapsed

    (task, p, q), prep = measure(prepare, training, refresh=True)
    np.testing.assert_array_equal(p, old[1])
    # Place two intermediate starts on the line joining P and Q. Match
    # the original base norm to separate direction from global scaling.
    for label, weight in (("refresh", 0.), ("half", .5), ("near", .9)):
        base = p
        if weight:
            base = (1.-weight)*p + weight*q
            base = base*(np.linalg.norm(p)/np.linalg.norm(base))
        for hidden in (True, False):
            name = label if hidden else ("observed" if weight == 0 else label+"_observed")
            result = fit(task, base, q, hidden=hidden, accelerated=True, iterations=24)
            results[name] = result, base, q, None, None
    for hidden in (True, False):
        name = "restart" if hidden else "restart_observed"
        model, trace = direct(task, q, *PENALTIES, hidden=hidden, rate=.1)
        results[name] = (model, trace, None, None), None, q, None, None
    return results


def rows():
    # Fit all arms before scoring any of them. The validation split is unused.
    for seed in range(SEEDS.start-1, SEEDS.stop):
        train, _, test, teacher = synthetic(seed)
        results = runs(train, seed)
        if seed not in SEEDS:
            continue
        for name in ARMS:
            (model, trace, proposal, fraction), base, q, prep, elapsed = results[name]
            np.testing.assert_allclose(model.W, model.reconstruct(), atol=1.e-11)
            if not np.isfinite(trace).all() or np.any(np.diff(trace) >= 0):
                raise ArithmeticError("Invalid training trace")
            er, auc = metrics(*test, model.W)
            per, pauc = population(model.W, teacher)
            record = dict(seed=seed, arm=name, er=er, auc=auc, population_er=per,
                          population_auc=pauc, pair_auc=grouping(model.Z[-1].dense()),
                          prepare_cpu_s=prep, fit_cpu_s=elapsed, initial=trace[0],
                          objective=model.objective, fraction=fraction, iterations=None,
                          cost=None, bound=None, mismatch=None)
            if proposal:
                error = base @ proposal.z + proposal.left @ base - q
                record.update(iterations=proposal.iterations, cost=proposal.cost,
                              bound=proposal.bound,
                              mismatch=np.linalg.norm(error)/np.linalg.norm(q))
            yield record
        print("Completed", seed, flush=True)


def read(path):
    data = {a: {} for a in ARMS}
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            arm = row.pop("arm")
            seed = int(row.pop("seed"))
            if arm not in ARMS or seed not in SEEDS or seed in data[arm]:
                raise ValueError("Unexpected arm or seed, or repeated row")
            r = {k: float(x) for k, x in row.items() if x}
            if (not np.isfinite(list(r.values())).all()
                    or r["initial"] < r["objective"]
                    or not all(0 <= r[k] <= 1 for k in
                               ("er", "auc", "population_er", "population_auc", "pair_auc"))):
                raise ValueError("Invalid metrics or objective")
            if not arm.startswith("restart"):
                if not (0 <= r["bound"] <= r["cost"]+1.e-10 and 0 <= r["fraction"] <= 1):
                    raise ValueError("Invalid cost or accepted step")
                if "observed" not in arm and r["mismatch"] > 1.e-10:
                    raise ValueError("Map failed to reproduce its target")
            if arm in TIMED and min(r["fit_cpu_s"], r["prepare_cpu_s"]) <= 0.:
                raise ValueError("Invalid CPU time")
            data[arm][seed] = r
    if any(set(a) != set(SEEDS) for a in data.values()):
        raise ValueError("Missing paired trial")
    for s in SEEDS:
        for reference, arms in [("v8", TIMED+("refresh", "observed")),
                                ("half", ["half_observed"]), ("near", ["near_observed"])]:
            if any(data[reference][s]["initial"] != data[a][s]["initial"] for a in arms):
                raise ValueError("Mismatched starting objective")
    return data


def summary(path):
    data = read(path)

    def values(arm, key):
        return np.array([data[arm][s][key] for s in SEEDS])

    metrics_ = ("er", "auc", "population_er", "population_auc", "pair_auc", "objective")
    print("Means", *metrics_)
    for arm in ARMS:
        print(arm, *(round(values(arm, k).mean(), 8) for k in metrics_))
        if not arm.startswith("restart"):
            print("  mismatch, full accepts", values(arm, "mismatch").mean(),
                  sum(values(arm, "fraction") == 1))
        if arm in TIMED:
            t = values(arm, "fit_cpu_s")
            gap = 1.-values(arm, "bound")/values(arm, "cost")
            print("  cost, bound, gap, max gap", values(arm, "cost").mean(),
                  values(arm, "bound").mean(), gap.mean(), gap.max())
            print("  fit median, incl prep, faster, lower cost, lower objective",
                  np.median(t), np.median(t+values(arm, "prepare_cpu_s")),
                  sum(t < values("v8", "fit_cpu_s")),
                  sum(values(arm, "cost") < values("v8", "cost")),
                  sum(values(arm, "objective") < values("v8", "objective")))
    draws = np.random.default_rng(9300).integers(len(SEEDS), size=(20000, len(SEEDS)))
    for a, b in [("polar24", "v8"), ("refresh", "polar24"), ("refresh", "v8"),
                 ("refresh", "observed"), ("half", "half_observed"),
                 ("near", "near_observed"), ("restart", "restart_observed")]:
        for k in metrics_[:-1]:
            gain = (values(a, k)-values(b, k))*(-1 if k.endswith("er") else 1)
            print(a, b, k, gain.mean(), sum(gain > 0),
                  np.percentile(gain[draws].mean(1), [2.5, 97.5]))


def replay():
    """Time raw data through model assembly, rotating four complete fits."""
    for seed in range(SEEDS.start-1, SEEDS.stop):
        train, _, test, _ = synthetic(seed)
        idx = seed % len(TIMED)
        results = {}
        for arm in TIMED[idx:]+TIMED[:idx]:
            fast = arm != "v8"
            steps = int(arm[5:]) if fast else 24
            start = process_time()
            prepared = prepare(train, refresh=fast)
            model, trace, proposal, _ = fit(*prepared, accelerated=fast, iterations=steps)
            cpu = process_time()-start
            results[arm] = model, proposal, cpu
        if seed not in SEEDS:
            continue
        for arm in TIMED:
            model, proposal, cpu = results[arm]
            np.testing.assert_allclose(model.W, model.reconstruct(), atol=1.e-11)
            er, auc = metrics(*test, model.W)
            yield dict(seed=seed, arm=arm.replace("polar", "refresh"), cpu_s=cpu,
                       er=er, auc=auc, cost=proposal.cost, bound=proposal.bound,
                       objective=model.objective)


def report_replay(path, main):
    data = read(main)
    arms = ("v8", "refresh6", "refresh12", "refresh24")
    table = {a: {} for a in arms}
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            arm, seed = row.pop("arm"), int(row.pop("seed"))
            if arm not in table or seed not in SEEDS or seed in table[arm]:
                raise ValueError("Unexpected timing record")
            r = {k: float(v) for k, v in row.items()}
            if (not np.isfinite(list(r.values())).all() or r["cpu_s"] <= 0
                    or not 0 <= r["bound"] <= r["cost"]+1.e-10
                    or not 0 <= r["er"] <= 1 or not 0 <= r["auc"] <= 1):
                raise ValueError("Invalid timing row")
            if arm in ("v8", "refresh24"):
                ref = data["v8" if arm == "v8" else "refresh"][seed]
                for k in ("er", "auc", "objective", "cost", "bound"):
                    np.testing.assert_allclose(r[k], ref[k], rtol=1.e-8, atol=1.e-10)
            table[arm][seed] = r
    if any(set(v) != set(SEEDS) for v in table.values()):
        raise ValueError("Incomplete timing table")
    ref = np.array([table["v8"][s]["cpu_s"] for s in SEEDS])
    for arm in table:
        def values(k):
            return np.array([table[arm][s][k] for s in SEEDS])
        t = values("cpu_s")
        print(arm, "er auc", values("er").mean(), values("auc").mean(),
              "gap", (1.-values("bound")/values("cost")).mean(),
              "time median, speed, faster", np.median(t), np.median(ref)/np.median(t),
              sum(t < ref))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("-o", type=Path, help="Write a new experiment")
    mode.add_argument("--summary", type=Path, help="Summarize a saved CSV")
    mode.add_argument("--timing", type=Path, help="Write a new timing replay")
    mode.add_argument("--check", type=Path, help="Verify an existing timing replay")
    parser.add_argument("--reference", type=Path, default=(RESULTS / "polar.csv"),
                        help="Matching CSV from the main run for --timing or --check")
    args = parser.parse_args()
    if args.timing or args.check:
        if args.timing:
            if args.timing.resolve() == args.reference.resolve():
                parser.error("Keep timing and reference files separate")
            write(replay(), args.timing)
        report_replay(args.timing or args.check, args.reference)
    else:
        if args.o:
            write(rows(), args.o)
        summary(args.o or args.summary)
