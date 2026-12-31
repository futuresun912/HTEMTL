"""Compare encoding, fitting and predictions on matched 45-task draws."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments.images.fashion_fast import multiscale_fast
from experiments.images.fashion_kernel import SELECTED, multiscale, prepare
from experiments.images.fashion_rank import fit_all
from htemtl.model import metrics
from experiments.images.image_experiment import load_images, pairs


ENCODERS = {'original': multiscale, 'fast': multiscale_fast}


def order(seed):
    return reversed(ENCODERS) if seed % 2 else iter(ENCODERS)


def paired_cache(z):
    """Encode the held file once per arm in ten alternating blocks."""
    cached = {name: np.empty((len(z), 1568), np.float32) for name in ENCODERS}
    times = dict.fromkeys(ENCODERS, 0.)
    for f in ENCODERS.values():
        f(z[:128])
    max_delta = 0.
    for start in range(0, len(z), 1000):
        sl = slice(start, start+1000)
        for name in order(start//1000):
            begin = process_time()
            cached[name][sl] = ENCODERS[name](z[sl])
            times[name] += process_time() - begin
        diff = cached['original'][sl] - cached['fast'][sl]
        max_delta = max(max_delta, float(np.abs(diff).max()))
    return cached, times, max_delta


def trial(seed, tr, va, te, x, held, once, held_gap):
    _, temp, q = SELECTED
    outputs, inputs, decisions = {}, {}, {}
    for name in order(seed):
        start = process_time()
        sampled = ENCODERS[name](x[tr.ravel()])
        encoded = process_time()
        train, valid, test = prepare(sampled, held[name], tr.shape, va, te, temp, q)
        prepared = process_time()
        fits = list(fit_all(train, valid))
        end = process_time()
        inputs[name] = sampled
        decisions[name], outputs[name] = {}, {}
        for model, weights, hp in fits:
            val_er, val_auc = metrics(*valid, weights)
            er, auc = metrics(*test, weights)
            decisions[name][model] = np.stack([a @ b for a, b in zip(test[0], weights.T)])
            outputs[name][model] = dict(seed=seed, encoder=name, model=model,
                lam=hp[0], gamma=hp[1], beta=hp[2], val_er=val_er, val_auc=val_auc,
                er=er, auc=auc, held_once_cpu_s=once[name], encode_cpu_s=encoded-start,
                project_cpu_s=prepared-encoded, fit_cpu_s=end-prepared,
                pipeline_cpu_s=end-start, held_max_abs_delta=held_gap)
        del train, valid, test, fits
    gap = np.abs(inputs['original'] - inputs['fast']).max()
    for model in outputs['original']:
        a, b = (decisions[k][model] for k in ENCODERS)
        for name in ENCODERS:
            yield dict(**outputs[name][model], train_max_abs_delta=gap,
                       score_max_abs_delta=np.abs(a-b).max(),
                       changed_decisions=np.count_nonzero((a >= 0) != (b >= 0)))


def study(folder, seeds=range(410, 420)):
    (x, y), (z, w) = load_images(folder, 'fashion')
    held, once, gap = paired_cache(z)
    for seed in seeds:
        tr, va, te = pairs(y, w, 10, 100, np.random.default_rng(seed))
        yield from trial(seed, tr, va, te, x, held, once, gap)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('-o', required=True, type=Path)
    args = p.parse_args()
    with args.o.open('w', newline='') as stream:
        for i, row in enumerate(study(args.folder)):
            if i == 0:
                writer = csv.DictWriter(stream, fieldnames=row, lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
