"""Reproduce the depth-two spectral pairing experiment in SPECTRAL_PAIR.md."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments import RESULTS
from experiments.synthetic.anchored import membership
from htemtl.model import PreparedTasks, metrics
from experiments.synthetic.refine import posterior, stabilize
from htemtl.spectral_pair import fit
from experiments.synthetic.subspace import cosine
from experiments.synthetic.synthetic import grouping, synthetic
from experiments.synthetic.transport import fit as previous, transport, nuclear

PENALTIES = (5.e-5, .0014, .00015)
ARMS = {"HTEMTL": (1, True), "pHTEMTL": (2, True), "pHTEMTL-L0": (2, False)}
RATES = (.1, 1., 4., 16.)
DEVELOP = range(7700, 7720)
CONFIRM = range(810, 850)


def initialize(training):
    """Training-only Gaussian initializer shared by all spectral fits."""
    problem = PreparedTasks(*training)
    corr = cosine(problem.stl(beta=.02))
    mask = np.mean([membership(corr, t) for t in (0., 1., 2.)], axis=0)
    cov = 1.9*corr*mask
    np.fill_diagonal(cov, 1.)
    alt = .45 * posterior(training, stabilize(cov), sigma=.175)
    return problem, 1.25 * (alt + .8*(transport(alt, mask)-alt))


def arm(problem, q, name, rate):
    depth, hidden = ARMS[name]
    return fit(problem, q, *PENALTIES, depth=depth, hidden=hidden, rate=rate)


def develop():
    for seed in DEVELOP:
        tr, va, _, _ = synthetic(seed)
        problem, start = initialize(tr)
        for name in ARMS:
            for rate in RATES:
                model, _ = arm(problem, start, name, rate)
                er, auc = metrics(*va, model.W)
                yield dict(seed=seed, model=name, rate=rate, val_er=er, val_auc=auc)


def select(path):
    """Select by mean ER minus AUC independently, using development only."""
    table = {(m, r): {} for m in ARMS for r in RATES}
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["model"], float(row["rate"])
            i = int(row["seed"])
            x, y = float(row["val_er"]), float(row["val_auc"])
            if (key not in table or i not in DEVELOP or i in table[key]
                    or not (0 <= x <= 1 and 0 <= y <= 1)):
                raise ValueError("Invalid or repeated development row")
            table[key][i] = x-y
    if any(set(v) != set(DEVELOP) for v in table.values()):
        raise ValueError("Incomplete development results")
    return {m: min(RATES, key=lambda r: np.mean([table[m, r][i] for i in DEVELOP]))
            for m in ARMS}


def write(rows, path):
    with Path(path).open("w", newline="") as f:
        for i, row in enumerate(rows):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()


# Chosen per arm from spectral_dev.csv. Prediction uses no validation data.
RATES_SELECTED = {m: .1 for m in ARMS}


def population(w, teacher):
    """Exact ER and mean task AUC for the isotropic Gaussian experiment."""
    length = np.linalg.norm(w, axis=0)
    denominator = length*np.sqrt((teacher*teacher).sum(0) + .01)
    rho = np.divide((w*teacher).sum(0), denominator,
                    out=np.zeros_like(length), where=denominator > 0).clip(-1., 1.)
    return (np.arccos(rho).mean()/np.pi,
            .5 + 2./np.pi*np.arcsin(rho/np.sqrt(2.)).mean())


def first_cost(model, hp):
    lam, gamma, beta = hp
    z, l = model.Z[0], model.L[0]
    return (.5*lam*np.sum((model.W1-model.W)**2) + .5*beta*np.sum(model.W1**2)
            + gamma*(nuclear(z) + nuclear(l)))


def fixed(problem, q, hp):
    """Use the same Q. Re-evaluate both costs from the returned maps."""
    out = {}
    for name, hidden in (("observed", False), ("paired", True)):
        m, _ = fit(problem, q, *hp, hidden=hidden, steps=0)
        np.testing.assert_allclose(m.reconstruct(), q, atol=1.e-10)
        out[name+"_rank"] = np.linalg.matrix_rank(m.W1)
        out[name+"_penalty"] = first_cost(m, hp)
        out[name+"_objective"] = m.objective
    gap = out["observed_penalty"] - out["paired_penalty"]
    np.testing.assert_allclose(gap, out["observed_objective"]-out["paired_objective"],
                               atol=1.e-10)
    return dict(**out, saving=gap/out["observed_penalty"] if out["observed_penalty"] else 0.)


def school(path):
    from experiments.school.school_centered import WithinSchool
    from experiments.school.school import load_school
    hp = (1.5, 2., .05)
    for seed in range(340, 360):
        tr, _ = load_school(path, seed)
        p = WithinSchool(*tr).tasks
        h = p.fit(*hp, init=p.stl(beta=.1), compact=True, max_iter=18)
        m = p.fit(*hp, depth=2, init=h, compact=True, max_iter=18)
        yield dict(seed=seed, output_rank=np.linalg.matrix_rank(m.W),
                   previous_penalty=first_cost(m, hp), previous_objective=m.objective,
                   **fixed(p, m.W, hp))


def confirm():
    for seed in range(809, 850):
        training, _, test, teacher = synthetic(seed)
        timers, results = {}, {}
        for name in (("v5", "pHTEMTL") if seed % 2 else ("pHTEMTL", "v5")):
            t = process_time()
            if name == "v5":
                results[name] = previous(training)
            else:
                p, start = initialize(training)
                results[name] = arm(p, start, name, RATES_SELECTED[name])
            timers[name] = process_time() - t
        if seed not in CONFIRM:
            continue
        for name in ("HTEMTL", "pHTEMTL-L0"):
            results[name] = arm(p, start, name, RATES_SELECTED[name])
        for name in ("start", "v5", "HTEMTL", "pHTEMTL", "pHTEMTL-L0"):
            m, trace = results.get(name, (None, ()))
            if m is not None:
                np.testing.assert_allclose(m.reconstruct(), m.W, atol=1.e-10)
                if np.any(np.diff(trace) > 1.e-12):
                    raise ArithmeticError("Non-monotonic fit")
            w = m.W if m is not None else start
            er, auc = metrics(*test, w)
            per, pauc = population(w, teacher)
            maps = [] if m is None else [z.dense() if hasattr(z, "dense") else z for z in m.Z]
            check = fixed(p, w, PENALTIES) if name == "pHTEMTL" else {}
            record = dict(seed=seed, model=name, er=er, auc=auc, population_er=per,
                          population_auc=pauc, first_pair_auc=grouping(maps[0]) if maps else None,
                          pair_auc=grouping(maps[-1]) if maps else None,
                          cosine_auc=grouping(cosine(w)), initial=trace[0] if trace else None,
                          objective=trace[-1] if trace else None, fit_cpu_s=timers.get(name))
            for k in ("observed_rank", "paired_rank", "observed_penalty", "paired_penalty",
                      "observed_objective", "paired_objective", "saving"):
                record[k] = check.get(k)
            yield record


def stress():
    """Mechanism check outside the paper, with a rank budget on W1."""
    for seed in range(850, 880):
        training, _, test, teacher = synthetic(seed)
        problem, start = initialize(training)
        for steps, rate in ((1, .1), (12, 1.)):
            for restricted in (True, False):
                for hidden in (True, False):
                    m, trace = fit(problem, start, *PENALTIES, steps=steps, rate=rate,
                                   half_rank=restricted, hidden=hidden)
                    np.testing.assert_allclose(m.reconstruct(), m.W, atol=1.e-10)
                    er, auc = metrics(*test, m.W)
                    per, pauc = population(m.W, teacher)
                    yield dict(seed=seed, steps=steps, rate=rate, half_rank=int(restricted),
                               hidden=int(hidden), first_rank=np.linalg.matrix_rank(m.W1),
                               output_rank=np.linalg.matrix_rank(m.W), er=er, auc=auc,
                               population_er=per, population_auc=pauc, initial=trace[0],
                               objective=trace[-1], pair_auc=grouping(m.Z[-1].dense()))


def summary(folder):
    """Analyze archived rows without loading raw data or repeating fits."""
    folder = Path(folder)

    def records(name):
        with (folder/f"spectral_{name}.csv").open(newline="") as f:
            return list(csv.DictReader(f))

    def tabulate(data, seeds, **match):
        by_seed = {}
        for row in data:
            if all(str(v) == row[k] for k, v in match.items()):
                i = int(row["seed"])
                if i in by_seed:
                    raise ValueError("Duplicate seed in arm")
                by_seed[i] = row
        if set(by_seed) != set(seeds):
            raise ValueError("Missing or wrong seeds")
        return [by_seed[i] for i in seeds]

    def values(rows, cols):
        a = np.array([[float(r[k]) for k in cols.split()] for r in rows])
        if not np.isfinite(a).all():
            raise ValueError("Non-finite record")
        return a

    def gain(a, b, cols, signs):
        delta = (values(a, cols) - values(b, cols))*signs
        draws = np.random.default_rng(7711).integers(len(a), size=(20000, len(a)))
        print("Gain in", cols, delta.mean(0), "wins", (delta > 0).sum(0))
        print("95% paired percentile intervals",
              np.percentile(delta[draws].mean(axis=1), [2.5, 97.5], axis=0))

    print("Development selections", select(folder/"spectral_dev.csv"))
    syn, stress = records("synthetic"), records("stress")
    rows = {m: tabulate(syn, CONFIRM, model=m) for m in ("start", "v5", *ARMS)}
    fields = "er auc population_er population_auc"
    print("Synthetic means", fields, "first_pair_auc pair_auc")
    for m, r in rows.items():
        more = "" if m == "start" else " first_pair_auc pair_auc"
        print(m, values(r, fields+more).mean(0))
    a = rows["pHTEMTL"]
    for b in ("v5", "pHTEMTL-L0"):
        print("pHTEMTL vs", b)
        gain(a, rows[b], "er auc pair_auc objective", [-1, 1, 1, -1])
    for m in ("v5", "pHTEMTL"):
        print(m, "median fit CPU s", np.median(values(rows[m], "fit_cpu_s")))
    for data, r in (("synthetic", a), ("school", tabulate(records("school"), range(340, 360)))):
        cols = "observed_rank paired_rank observed_penalty paired_penalty saving"
        print(data, cols, values(r, cols).mean(0))
        if data == "school":
            print("Earlier penalty", values(r, "previous_penalty").mean())
    print("Rank stress means", fields, "pair_auc")
    for steps in (1, 12):
        for half in (1, 0):
            print("Steps", steps, "half_rank", half)
            group = [tabulate(stress, range(850, 880), steps=steps, half_rank=half, hidden=h)
                     for h in (1, 0)]
            for label, r in zip(("pHTEMTL", "pHTEMTL-L0"), group):
                print(label, values(r, fields+" pair_auc").mean(0))
            gain(*group, "er auc pair_auc", [-1, 1, 1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--stress", action="store_true")
    actions.add_argument("--summary", action="store_true")
    actions.add_argument("--develop", action="store_true")
    actions.add_argument("--school", type=Path)
    parser.add_argument("-o", type=Path)
    args = parser.parse_args()
    if args.summary:
        summary(RESULTS)
    elif args.o is None:
        parser.error("Supply -o to save the output CSV")
    elif args.develop:
        write(develop(), args.o)
        print("Selected rates", select(args.o))
    elif args.stress:
        write(stress(), args.o)
    elif args.school:
        write(school(args.school), args.o)
    else:
        write(confirm(), args.o)
