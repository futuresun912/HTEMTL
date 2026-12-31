"""Secondary checks only. Reuse v1's original ten seeds and nested training prefixes."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from experiments import RESULTS
from htemtl.model import metrics
from experiments.synthetic.refine import select
from experiments.synthetic import subspace
from experiments.synthetic.synthetic import synthetic


def evaluate(args):
    seed, n = args
    tr, va, te, _ = synthetic(seed)
    tr = (tr[0][:, :n], tr[1][:, :n])
    w, models = select(tr, va)
    if n == 200:
        path = (RESULTS / "subspace.csv")
        with path.open(newline="") as fp:
            baseline = {r["model"]: (float(r["er"]), float(r["auc"]))
                        for r in csv.DictReader(fp) if int(r["seed"]) == seed}
    else:
        # Change only the synthetic data provider inside this worker. Preserve
        # the original v1 selection, initializer, budgets and test scoring.
        with patch.object(subspace, 'synthetic', return_value=(tr, va, te, None)):
            baseline = {r[1]: (r[8], r[9]) for r in subspace.trial(seed)}
    predictions = {'initializer': w}
    predictions.update({name: model.W for name, (_, model) in models.items()
                        if name in baseline})
    return [[seed, n, name, *baseline[name], *metrics(*te, W)]
            for name, W in predictions.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", default="refine_secondary.csv")
    args = parser.parse_args()
    with open(args.out, 'w', newline='') as fp, ProcessPoolExecutor(args.jobs) as pool:
        writer = csv.writer(fp)
        writer.writerow(["seed", "train_n", "model", "v1_er", "v1_auc", "v2_er", "v2_auc"])
        trials = [(i, n) for n in (200, 100, 150) for i in range(10)]
        for rows in pool.map(evaluate, trials):
            writer.writerows(rows)
            fp.flush()


if __name__ == "__main__":
    main()
