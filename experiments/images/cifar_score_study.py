"""Audit predictions with one frozen CIFAR-10 split and different query layouts."""
import argparse
from pathlib import Path
from time import process_time

import numpy as np

from experiments.images.cifar_predict import fit_cifar
from experiments.images.cifar_signed import SELECTED, fit_all, prepare, signed, write
from htemtl.model import metrics
from experiments.images.image_experiment import load_images, pairs, pca


def run(folder):
    (x, y), (z, w) = load_images(folder, "cifar")
    rng = np.random.default_rng(17)
    pool = np.concatenate([rng.choice(np.flatnonzero(y == i), 900, replace=False)
                           for i in range(10)])
    tr, _, te = pairs(y[pool], w, 100, 400, np.random.default_rng(430))
    labels = np.tile(np.repeat([1., -1.], 100), (45, 1))
    test_y = np.tile(np.repeat([1., -1.], 400), (45, 1))
    model = fit_cifar(x[pool], tr, labels)
    bins, power, q = SELECTED
    a, b, e = pca(signed(x[pool], bins), signed(z, bins), 210)
    divisor = (e/e.mean())**power
    fold, mu, sd = prepare(a/divisor, tr, q)
    ref = dict(fit_all(fold, controls=False))["pHTEMTL"]
    expected = (b/divisor @ ref[:-1] - (ref[:-1].T*mu).sum(1))/sd + ref[-1]

    for size in (128, 512, 2048):
        start = process_time()
        actual = model.predict(z, batch_size=size)
        elapsed = process_time()-start
        pred = actual[te, np.arange(len(te))[:, None]]
        er, auc = metrics(pred[:, :, None], test_y, np.ones((1, len(te))))
        yield dict(seed=430, batch_size=size, rows=len(z), tasks=len(te), er=er, auc=auc,
                   max_abs_delta=np.max(np.abs(actual-expected)),
                   changed=int(np.count_nonzero((actual >= 0) != (expected >= 0))),
                   cpu_s=elapsed, parameters=model.weights.size + model.bias.size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    write(args.o, run(args.folder))
