"""Audit frozen School predictions by task size, without publishing pupil data."""
import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.school.school import candidates as previous
from experiments.school.school import load_school, transform
from experiments.school.school_centered import ABLATION, WithinSchool, candidates


def choices(path):
    """Recover the inner-CV settings. No error or timing fields enter refitting."""
    config = {}
    with path.open() as src:
        for row in csv.DictReader(src):
            methods = config.setdefault(int(row["seed"]), {}).setdefault(row["pipeline"], {})
            name = row["model"]
            if name in methods:
                raise ValueError("Duplicate setting")
            methods[name] = tuple(float(row[k]) for k in ("lam", "gamma", "beta"))
    return config


def residuals(training, test, config):
    """Return one vector of scores minus exam results per school."""
    tr, te, sy = transform(training, test, partial=.6)
    for name, hp, weights in previous(tr, config["v5"]):
        yield "v5", name, [sy * (a @ v - b) for a, b, v in zip(*te, weights.T)]
    data = WithinSchool(*training)
    best = config["centered"]
    matched = ABLATION + "-matched"
    if best[matched] != best["pHTEMTL"]:
        raise ValueError("Expected identical settings for the matched control")
    selected = {key: {hp} for key, hp in best.items() if key != matched}
    selected[ABLATION].add(best[matched])
    for name, hp, weights in candidates(data, selected=selected):
        w, offset = data.raw_parameters(weights)
        errors = [a @ v + intercept - b for a, b, v, intercept in zip(*test, w.T, offset)]
        if best[name] == hp:
            yield "centered", name, errors
        if name == ABLATION and hp == best[matched]:
            yield "centered", matched, errors


def summarize(sizes, errors):
    """Both pooled and school-weighted averages. Bins depend only on train sizes."""
    for label, keep in (("all", sizes > 0), ("small", sizes <= 50),
                        ("medium", (sizes > 50) & (sizes <= 100)), ("large", sizes > 100)):
        subset = [x for x, take in zip(errors, keep, strict=True) if take]
        if not subset:
            continue
        err = np.concatenate(subset)
        yield dict(group=label, schools=len(subset), pupils=len(err),
                   rmse=np.sqrt(np.mean(err**2)), mae=np.abs(err).mean(),
                   school_mean_rmse=np.mean([np.sqrt(np.mean(x**2)) for x in subset]),
                   school_mean_mae=np.mean([np.abs(x).mean() for x in subset]))


def study(path, settings):
    for seed, config in sorted(choices(settings).items()):
        tr, te = load_school(path, seed)
        sizes = np.asarray(list(map(len, tr[0])))
        for pipeline, name, errors in residuals(tr, te, config):
            for row in summarize(sizes, errors):
                yield dict(seed=seed, pipeline=pipeline, model=name, **row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("settings", type=Path)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    with args.o.open("w", newline="") as stream:
        for i, row in enumerate(study(args.path, args.settings)):
            if not i:
                writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
