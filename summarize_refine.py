"""Summarize paired differences on the locked synthetic confirmation set."""
import csv
from pathlib import Path

import numpy as np


def report(scores, timings):
    records = {}
    with open(scores, newline='') as fp:
        for row in csv.DictReader(fp):
            block = records.setdefault((row['version'], row['model']), {})
            seed = int(row['seed'])
            if seed in block:
                raise ValueError("Duplicate seed")
            block[seed] = [float(row[k]) for k in ('er','auc','pair_auc_first','pair_auc_last')]
    data = {}
    for key, block in records.items():
        if set(block) != set(range(20, 40)):
            raise ValueError("Missing or unexpected seed")
        x = np.asarray([block[s] for s in sorted(block)])
        if not np.isfinite(x).all() or x.min() < 0. or x.max() > 1.:
            raise ValueError("Invalid metric")
        data[key] = x
        print(*key, "mean", x.mean(0), "sd", x.std(0, ddof=1))
    # Each seed supplies all methods. Draw entire paired trials together.
    idx = np.random.default_rng(165).integers(0, 20, size=(20000, 20))
    for name in ('initializer', 'HTEMTL', 'pHTEMTL'):
        v2 = data['v2', name]
        controls = [('v1', name)]
        if name != 'initializer':
            controls.extend([('v2', 'initializer'), ('v2', name+'-L0'), ('v2', name+'-I')])
        for key in controls:
            gain = (v2-data[key])[:, :2] * np.array([-1., 1.])
            bounds = np.quantile(gain[idx].mean(axis=1), [.025, .975], axis=0)
            print(name, "gain over", *key, gain.mean(0), "wins", (gain > 0).sum(0),
                  "95% paired bootstrap interval", bounds.tolist())
    runtimes = np.loadtxt(timings, skiprows=1, delimiter=',')
    if not np.isfinite(runtimes).all() or np.any(runtimes[:, 1:] <= 0):
        raise ValueError("Invalid CPU times")
    if not np.array_equal(runtimes[:, 0], np.arange(20, 40)):
        raise ValueError("Unpaired timing records")
    v1, v2 = np.median(runtimes[:, 1:], axis=0)
    print("Median CPU seconds", v1, v2, "ratio", v1 / v2)


def secondary(path):
    with open(path, newline='') as fp:
        rows = list(csv.DictReader(fp))
    for count in (100, 150, 200):
        for name in ('initializer', 'HTEMTL', 'pHTEMTL', 'pHTEMTL-L0'):
            block = [r for r in rows if int(r['train_n']) == count and r['model'] == name]
            if sorted(int(r['seed']) for r in block) != list(range(10)):
                raise ValueError("Unpaired secondary records")
            values = [[float(r[k]) for k in ('v1_er','v2_er','v1_auc','v2_auc')] for r in block]
            print("Secondary", count, name, "v1/v2 ER and v1/v2 AUC", np.mean(values, axis=0))


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    report(root / 'refine.csv', root / 'refine_time.csv')
    secondary(root / 'refine_secondary.csv')
