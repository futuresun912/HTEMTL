"""Generate paired comparisons of map transfer and direct predictor updates."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments import RESULTS
from experiments.synthetic.bilateral import fit, prepare
from htemtl.model import metrics
from htemtl.spectral_pair import fit as direct
from experiments.synthetic.spectral_study import PENALTIES, initialize, population, write
from experiments.synthetic.synthetic import grouping, synthetic
from experiments.synthetic.transport import nuclear

DEVELOP = range(9000, 9020)
CONFIRM = range(9100, 9148)
SETTINGS = [(scale, sigma) for scale in (1.6, 1.7, 1.8)
            for sigma in (.15, .2)]
RATES = (.1, 1., 4., 16.)
ARMS = ("previous", "independent", "target", "residual", "bilateral",
        "observed", "observed_tuned", "direct_observed", "direct_hidden",
        "long_bilateral", "long_observed")


def develop():
    """Keep setting choice independent of subsequent mechanism comparisons."""
    for seed in DEVELOP:
        training, valid, _, _ = synthetic(seed)
        for scale, sigma in SETTINGS:
            prepared = prepare(training, scale=scale, sigma=sigma)
            er, auc = metrics(*valid, prepared[2])
            yield dict(seed=seed, scale=scale, sigma=sigma, rate=0., model="target",
                       val_er=er, val_auc=auc)
            for rate in RATES:
                m = fit(*prepared, hidden=False, rate=rate)[0]
                er, auc = metrics(*valid, m.W)
                yield dict(seed=seed, scale=scale, sigma=sigma, rate=rate,
                           model="observed", val_er=er, val_auc=auc)


def select(path):
    """Select the proposed predictor by its validation ER minus AUC.
    Independently select all three settings for the tuned control.
    """
    settings = {(*params, rate): {} for params in SETTINGS for rate in (0., *RATES)}
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(float(row[k]) for k in ("scale", "sigma", "rate"))
            seed = int(row["seed"])
            er, auc = float(row["val_er"]), float(row["val_auc"])
            if (seed not in DEVELOP or key not in settings or seed in settings[key]
                    or row["model"] != ("target" if key[-1] == 0 else "observed")
                    or not (0 <= er <= 1 and 0 <= auc <= 1)):
                raise ValueError("Invalid or duplicate development data")
            settings[key][seed] = er-auc
    if any(set(v) != set(DEVELOP) for v in settings.values()):
        raise ValueError("Incomplete development data")
    def best(tuned):
        return min((k for k in settings if bool(k[-1]) == tuned),
                   key=lambda k: np.mean([settings[k][s] for s in DEVELOP]))
    return best(False)[:2], best(True)


def _record(seed, test, teacher, name, w, model=None, trace=None,
            proposal=None, fraction=None, cpu_s=None, mismatch=None):
    er, auc = metrics(*test, w)
    per, pauc = population(w, teacher)
    row = dict(seed=seed, model=name, er=er, auc=auc,
               population_er=per, population_auc=pauc,
               cpu_s=cpu_s, initial=None, objective=None, updates=None,
               first_nuclear=None, first_pair_auc=None, pair_auc=None,
               proposed_cost=None, lower_bound=None, fraction=fraction,
               relative_mismatch=mismatch)
    if model is not None:
        np.testing.assert_allclose(model.reconstruct(), w, atol=2.e-11)
        if np.any(np.diff(trace) >= 0.):
            raise ArithmeticError("Objective failed to decrease")
        z = model.Z[0]
        z = z.dense() if hasattr(z, "dense") else z
        row.update(initial=trace[0], objective=model.objective, updates=model.nit,
                   first_nuclear=np.linalg.norm(z, 'nuc')+nuclear(model.L[0]),
                   first_pair_auc=grouping(z), pair_auc=grouping(model.Z[-1].dense()))
    if proposal is not None:
        row.update(proposed_cost=proposal.cost, lower_bound=proposal.bound)
    return row


def confirm(settings, observed):
    """Use only training rows to fit each arm."""
    for seed in range(CONFIRM.start-1, CONFIRM.stop):
        training, _, test, teacher = synthetic(seed)
        timings = {}
        for arm in (("previous", "bilateral") if seed % 2
                    else ("bilateral", "previous")):
            before = process_time()
            if arm == "previous":
                task, init = initialize(training)
                old, history = direct(task, init, *PENALTIES, rate=.1)
            else:
                prepared = prepare(training, scale=settings[0], sigma=settings[1])
                main = fit(*prepared)
            timings[arm] = process_time()-before
        if seed not in CONFIRM:
            continue

        def save(name, w, *args, **kwargs):
            return _record(seed, test, teacher, name, w, *args,
                           cpu_s=timings.get(name), **kwargs)

        yield save("previous", old.W, old, history)
        yield save("independent", prepared[1])
        yield save("target", prepared[2])
        tuned = (prepared if settings == observed[:2] else
                 prepare(training, scale=observed[0], sigma=observed[1]))
        for name in ARMS[3:]:
            if name.startswith("direct_"):
                m, trace = direct(prepared[0], prepared[2], *PENALTIES, rate=.1,
                                  hidden=name == "direct_hidden")
                yield save(name, m.W, m, trace)
                continue
            batch = tuned if name == "observed_tuned" else prepared
            if name == "bilateral":
                result = main
            else:
                long = name.startswith("long_")
                result = fit(*batch, hidden="observed" not in name,
                             iterations=0 if name == "residual" else 24,
                             steps=12 if long else 1,
                             rate=observed[2] if name == "observed_tuned"
                             else (1. if long else .1))
            m, trace, prop, a = result
            p, q = batch[1:]
            mismatch = np.linalg.norm(p @ prop.z+prop.left @ p-q)/np.linalg.norm(q)
            yield save(name, m.W, m, trace, prop, a, mismatch=mismatch)


def summary(folder):
    folder = Path(folder)
    print("Settings", select(folder/"bilateral_dev.csv"))
    data = {a: {} for a in ARMS}
    with (folder/"bilateral.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            name, seed = row["model"], int(row["seed"])
            if name not in data or seed in data[name] or seed not in CONFIRM:
                raise ValueError("Invalid or duplicate record")
            data[name][seed] = row
    if any(set(d) != set(CONFIRM) for d in data.values()):
        raise ValueError("Incomplete data")

    def values(name, key):
        x = np.array([float(data[name][s][key]) for s in CONFIRM])
        if not np.isfinite(x).all():
            raise ValueError("Unexpected nonfinite value")
        return x

    for name in ARMS:
        print(name, {k: round(values(name, k).mean(), 8)
                     for k, v in data[name][CONFIRM.start].items()
                     if k not in ("seed", "model", "cpu_s") and v})
    draws = np.random.default_rng(9100).integers(len(CONFIRM), size=(20000, len(CONFIRM)))
    for a, b in [("bilateral", ref) for ref in
                 ("previous", "observed", "observed_tuned", "direct_observed", "target",
                  "residual")]+[("long_bilateral", "long_observed")]:
        print(a, "vs", b)
        for k in ("er", "auc", "population_er", "population_auc", "pair_auc"):
            if k == "pair_auc" and b == "target":
                continue
            v = (values(a, k)-values(b, k))*(-1 if k.endswith("er") else 1)
            print(k, v.mean(), int((v > 0).sum()),
                  np.percentile(v[draws].mean(1), [2.5, 97.5]))
    t0, t1 = [values(m, "cpu_s") for m in ("previous", "bilateral")]
    print("Median seconds", np.median(t0), np.median(t1), "speed", np.median(t0)/np.median(t1),
          "faster", int((t1 < t0).sum()))
    best = values("bilateral", "proposed_cost")
    for key, fractions in (
        ("relative decrease", 1.-best/values("residual", "proposed_cost")),
        ("relative gap", 1.-values("bilateral", "lower_bound")/best)):
        print(key, fractions.min(), fractions.mean(), fractions.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--develop", type=Path)
    mode.add_argument("--confirm", type=Path, help="Development CSV")
    mode.add_argument("--summary", action="store_true")
    parser.add_argument("-o", type=Path, help="Confirmation output CSV")
    args = parser.parse_args()
    if args.summary:
        summary(RESULTS)
    elif args.develop:
        write(develop(), args.develop)
        print(select(args.develop))
    elif not args.o or args.o.resolve() == args.confirm.resolve():
        parser.error("Specify a separate output CSV with -o")
    else:
        write(confirm(*select(args.confirm)), args.o)
