"""Optional size-specific cohort penalties with one shared consensus strength."""
import numpy as np

from experiments.school.school_cohorts import PENALTIES, _adjust, _check, _sums
from experiments.school.school_consensus import fit_school_consensus
from experiments.school.school_consensus_study import GRID
from experiments.school.school_path import _select, _validation


def _bins(x):
    """Use the same training-size categories as school_sizes.summarize."""
    return np.searchsorted([50, 100], [len(a) for a in x])


def select_size_path(train):
    """Choose one shared eta and three alphas on the same inner folds.

    Each school's bin is fixed by its complete outer training sample count.
    The return value is ((eta, alphas), mean_errors). The latter are three
    rows of per-bin CV RMSE at this eta, with NaNs for missing bins.
    """
    bins = _bins(train[0])
    present = np.unique(bins)
    scores = np.zeros((len(GRID), len(PENALTIES)))
    groups = np.full((3, *scores.shape), np.nan)
    groups[present] = 0.
    for task, squared in _validation(train):
        scores += np.sqrt(squared.mean(axis=2)).T
        # The same nine-by-nine matrix for every bin. The common eta is
        # selected before consulting any of the separate alpha profiles.
        ids = bins[task]
        for group in present:
            groups[group] += np.sqrt(squared[:, :, ids == group].mean(axis=2)).T
    (eta, common), _ = _select(train, scores/10.)
    profile = groups[:, GRID.index(eta), :]/10.
    chosen = [common]*3
    for group in present:
        row = profile[group]
        j = row.argmin()
        # Prefer the common penalty if the alternatives are tied.
        if row[PENALTIES.index(common)] - row[j] > 1.e-8*max(1., row[j]):
            chosen[group] = PENALTIES[j]
    return (eta, tuple(chosen)), profile


def fit_size_path(x, y, *, eta, alphas):
    """Refit the selected slopes, cohort effects and school intercepts."""
    x, y = _check(x, y)
    alphas = np.asarray(alphas)
    if alphas.shape != (3,) or alphas.dtype.kind not in 'iuf' or not (alphas > 0.).all():
        raise ValueError("Supply three positive penalties, using infinity to disable")
    m, a, b = fit_school_consensus(x, y, eta=eta)
    corrections = _adjust(_sums(x, y), a, b, alphas)
    a[:3] += corrections[_bins(x), np.arange(len(x))].T
    return m, a, b
