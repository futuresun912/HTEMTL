"""Student-weighted School regression with identical calibration options for all fits."""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from time import process_time

import numpy as np

from experiments import RESULTS
from experiments.school.school import load_school, trial
from experiments.school.school_centered import ABLATION, WithinSchool, candidates
from experiments.school.school_centered import PENALTIES as REGULARIZERS
from experiments.school.school_cohorts import PENALTIES, _check, _effects, _folds, _sums
from experiments.school.school_consensus import pooled_shift

SEEDS = range(17000, 17010)
DEEP = "pHTEMTL"
MATCHED = ABLATION + "-matched"


def _parameters(data, stats, fits):
    """All candidate slopes, intercepts and training-only adjustments in raw units."""
    pars = [data.raw_parameters(w) for _, _, w in fits]
    slopes, offsets = (np.stack(a) for a in zip(*pars))
    n, zx, zy = stats
    sums = zy - np.einsum("tcd,mdt->mtc", zx, slopes) - n*offsets[..., None]
    effects = _effects(n, sums, PENALTIES)
    shift = pooled_shift(data, data.pooled(.001)[:, 0])
    return slopes, offsets, effects, shift


def _errors(parameters, x, y, tasks):
    """Validation RMSE indexed by slope fit, shift switch and cohort penalty."""
    slopes, offsets, effects, shift = parameters
    # Pack pupils by school, then by cohort, to avoid duplicating every
    # candidate's slopes for every pupil. Schools may have missing cohorts.
    group = 3*tasks + x[:, :3].argmax(axis=1)
    order = group.argsort(kind="stable")
    counts = np.bincount(group)
    ids = np.flatnonzero(counts)
    n = counts[ids]
    first = n.cumsum() - n
    school, cohort = divmod(ids, 3)

    # Batch the per-school matrix products with bounded padding. For
    # highly uneven schools, fall back to one contiguous block per school.
    sizes = np.bincount(tasks, minlength=slopes.shape[2])
    starts = sizes.cumsum() - sizes
    width = sizes.max()
    if width * len(sizes) <= 4*len(x):
        pupils = tasks[order]
        pos = np.arange(len(x)) - starts[pupils]
        features = np.zeros((len(sizes), width, x.shape[1]))
        features[pupils, pos] = x[order]
        pred = features @ slopes.transpose(2, 1, 0)
        residual = pred[pupils, pos] + offsets.T[pupils]
        del features, pred
    else:
        residual = np.empty((len(x), len(slopes)))
        for task in np.flatnonzero(sizes):
            rows = slice(starts[task], starts[task]+sizes[task])
            np.matmul(x[order[rows]], slopes[:, :, task].T, out=residual[rows])
            residual[rows] += offsets[:, task]
    residual -= y[order, None]

    # Both corrections are constant within each school/cohort. Its
    # centered sum of squares is shared by all 18 calibration settings.
    means = np.add.reduceat(residual, first, axis=0) / n[:, None]
    residual -= np.repeat(means, n, axis=0)
    within = np.einsum("nm,nm->m", residual, residual)
    adjusted = effects[:, :, school, cohort] + means.T
    plain = np.einsum("pmg,pmg,g->mp", adjusted, adjusted, n)
    adjusted += shift[school]
    shifted = np.einsum("pmg,pmg,g->mp", adjusted, adjusted, n)
    total = np.stack((plain, shifted), axis=1) + within[:, None, None]
    return np.sqrt(total / len(x))


def select(training, *, power=1., method=None):
    """Tune one grouped method or all methods on ten inner folds.

    Shuffle within each school first. For a single model, pass "HTEMTL",
    "pHTEMTL" or "pHTEMTL-L0". The default retains all comparison models.
    """
    if method is not None and method not in ("HTEMTL", DEEP, ABLATION):
        raise ValueError("Expected HTEMTL, pHTEMTL or pHTEMTL-L0")
    requested = None if method is None else {method: REGULARIZERS}
    x, y = _check(*training)
    errors = {}
    for xt, yt, xv, yv, tasks in _folds(x, y):
        data = WithinSchool(xt, yt)
        fits = list(candidates(data, power=power, selected=requested))
        grid = _errors(_parameters(data, _sums(xt, yt), fits), xv, yv, tasks)
        for (name, hp, _), scores in zip(fits, grid, strict=True):
            store = errors.setdefault(name, {})
            for switch, j in np.ndindex(scores.shape):
                key = (hp, switch, PENALTIES[j])
                store.setdefault(key, []).append(scores[switch, j])
    means = {name: {key: np.mean(v) for key, v in table.items()} for name, table in errors.items()}
    best = {name: min(table, key=table.get) for name, table in means.items()}
    return best, means


def _method(name):
    return ABLATION if name == MATCHED else name


def _refit(training, choices, power):
    """Fit each requested slope once, even if multiple calibrations need it."""
    x, y = _check(*training)
    data = WithinSchool(x, y)
    requested = {}
    for (name, _), (hp, _, _) in choices.items():
        requested.setdefault(_method(name), set()).add(hp)
    fits = list(candidates(data, selected=requested, power=power))
    slopes, offsets, effects, shift = _parameters(data, _sums(x, y), fits)
    index = {(name, hp): i for i, (name, hp, _) in enumerate(fits)}
    out = {}
    for key, (hp, switch, alpha) in choices.items():
        i = index[_method(key[0]), hp]
        a = slopes[i].copy()
        a[:3] += effects[PENALTIES.index(alpha), i].T
        out[key] = a, offsets[i] + switch*shift
    return out


def refit(training, best, *, power=1.):
    """Return raw slopes and intercepts for each selected configuration."""
    choices = {(name, "selected"): key for name, key in best.items()}
    return {name: model for (name, _), model in _refit(training, choices, power).items()}


@dataclass(frozen=True)
class SchoolPredictor:
    """Raw-unit model for the same schools in training order."""
    method: str
    settings: tuple
    cv_rmse: float
    slopes: np.ndarray
    intercepts: np.ndarray

    def predict(self, views):
        """Return one prediction vector per school, allowing empty queries."""
        if len(views) != len(self.intercepts):
            raise ValueError("Provide one query matrix per training school")
        scores = []
        for x, w, offset in zip(views, self.slopes.T, self.intercepts, strict=True):
            x = np.asarray(x)
            if (x.ndim != 2 or x.shape[1] != len(w) or x.dtype.kind not in "biuf"
                    or not np.isfinite(x).all()):
                raise ValueError("Expected finite real query rows in training feature order")
            z = x[:, :3]
            if not (((z == 0.) | (z == 1.)).all() and (z.sum(1) == 1.).all()):
                raise ValueError("Expected three one-hot cohort columns")
            with np.errstate(over="ignore", invalid="ignore"):
                score = x @ w + offset
            if not np.isfinite(score).all():
                raise ValueError("Nonfinite predictions. Rescale query rows.")
            scores.append(score)
        return scores


def fit_school(x, y, *, method=DEEP, power=1.):
    """Tune and refit one calibrated model on pre-shuffled training rows."""
    if method is None:
        raise ValueError("Choose one grouped method")
    best, means = select((x, y), power=power, method=method)
    a, b = refit((x, y), best, power=power)[method]
    key = best[method]
    return SchoolPredictor(method, key, float(means[method][key]), a, b)


def _updated(path, seed):
    training, test = load_school(path, seed)
    best, means = select(training)
    # Include the no-hidden fit at the deep model's exact settings and
    # the independently tuned models with calibration disabled.
    choices = {(name, "calibrated"): key for name, key in best.items()}
    for name, table in means.items():
        keys = [key for key in table if key[1:] == (0, np.inf)]
        choices[name, "plain"] = min(keys, key=table.get)
    choices[MATCHED, "calibrated"] = best[DEEP]
    models = _refit(training, choices, 1.)
    rows = []
    for (name, pipeline), (hp, switch, alpha) in choices.items():
        method = _method(name)
        a, b = models[name, pipeline]
        e = np.concatenate([u @ v + c - z for u, z, v, c in zip(*test, a.T, b, strict=True)])
        rows.append([seed, name, *hp, means[method][hp, switch, alpha],
                     np.sqrt(np.mean(e**2)), np.abs(e).mean(), pipeline, switch, alpha])
    return rows


def _original(path, seed):
    return [[i, ABLATION if name == "pHTEMTL_no_L" else name, *values, "original", 0, np.inf]
            for i, name, *values in trial((path, seed), ablate=True)]


def study(path):
    for seed in SEEDS:
        for method in (_original, _updated)[::1 if seed % 2 == 0 else -1]:
            start = process_time()
            rows = method(path, seed)
            elapsed = process_time() - start
            for row in rows:
                yield [*row, elapsed]


def report(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    times = []
    for pipeline in ("original", "plain", "calibrated"):
        for name in ("STL", "pooled", "HTEMTL", DEEP, ABLATION, MATCHED):
            if ((pipeline == "original" and name == "pooled")
                    or (pipeline != "calibrated" and name == MATCHED)):
                continue
            group = [r for r in rows if r["pipeline"] == pipeline and r["model"] == name]
            group.sort(key=lambda r: int(r["seed"]))
            if [int(r["seed"]) for r in group] != list(SEEDS):
                raise ValueError("Missing or duplicate results")
            values = np.array([[r["rmse"], r["mae"]] for r in group], float)
            print(pipeline, name, values.mean(0).round(6), "sd", values.std(0, ddof=1).round(6))
            if name == DEEP and pipeline != "plain":
                times.append(np.array([r["suite_cpu_s"] for r in group], float))
    print("Median CPU seconds", np.median(times, axis=1), "paired speedup",
          np.median(times[0]/times[1]), "wins", sum(times[0] > times[1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path)
    parser.add_argument("-o", type=Path)
    args = parser.parse_args()
    if bool(args.o) != bool(args.path):
        parser.error("Supply both school.mat and -o, or neither")
    if args.o:
        with args.o.open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["seed", "model", "lam", "gamma", "beta", "cv_rmse", "rmse", "mae",
                             "pipeline", "shift", "alpha", "suite_cpu_s"])
            for row in study(args.path):
                writer.writerow(row)
                f.flush()
    report(args.o or RESULTS / "school_update.csv")
