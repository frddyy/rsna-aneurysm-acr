"""Historical series-level metrics. No fitting or model execution."""
from math import comb, erfc, sqrt
from statistics import NormalDist

import numpy as np


def sigmoid(logits):
    return np.exp(-np.logaddexp(0.0, -logits))


def ratio(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray(a) / b


def interval(values):
    finite = np.asarray(values)[np.isfinite(values)]
    if not finite.size:
        return None, None, 0
    return *np.quantile(finite, [.025, .975]), len(finite)


def intervals(name, values, count_field="_ci_valid_replicates", empty_count=0):
    lo, hi, count = interval(values)
    return {name + "_ci_lower": lo, name + "_ci_upper": hi,
            name + count_field: count if count else empty_count}


def draws_for(groups, rng, n_draws=2000):
    unique, inverse = np.unique(groups, return_inverse=True)
    n = len(unique)
    return rng.multinomial(n, np.full(n, 1 / n), n_draws).astype(float)[:, inverse]


def matched(a, b, target=.8, tolerance=.02):
    return all(np.isfinite([a, b])) and max(abs(a-target), abs(b-target), abs(a-b)) <= tolerance + 1e-12


def operating_point(y, pred, draws):
    n = len(y)
    terms = np.column_stack(((pred & y).sum(1), (pred & ~y).sum(1), y.sum(1)))
    tp, fp, pos = terms.sum(0)
    tn = y.size - pos - fp
    metrics = dict(tp=tp, fp=fp, fn=pos-tp, tn=tn, sensitivity=ratio(tp, pos).item(),
                   fp_per_series=fp/n, precision=ratio(tp, tp+fp).item(),
                   specificity=ratio(tn, y.size-pos).item(), f1=ratio(2*tp, pos+tp+fp).item())
    boot_tp, boot_fp, boot_pos = (draws @ terms).T
    distributions = dict(sensitivity=ratio(boot_tp, boot_pos), fp_per_series=boot_fp / n,
                         f1=ratio(2*boot_tp, boot_pos+boot_tp+boot_fp))
    return metrics, distributions


def score_metrics(y, score, weights):
    """One row per draw. At each tied score, credit half of positive/negative ties."""
    order = np.argsort(-score, kind="stable")
    ranked = score[order]
    ends = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    counts = weights[:, order]
    tp = np.cumsum(counts * y[order], axis=1)[:, ends]
    fp = np.cumsum(counts * ~y[order], axis=1)[:, ends]
    dp, dn = (np.diff(arr, axis=1, prepend=0) for arr in (tp, fp))
    pos, neg = tp[:, -1], fp[:, -1]
    eligible = (pos > 0) & (neg > 0)
    auc = ratio((dn * (tp - dp / 2)).sum(1), pos * neg)
    ap = ratio((dp * tp / np.maximum(tp + fp, 1)).sum(1), pos)
    auc[~eligible] = np.nan
    ap[~eligible] = np.nan
    residual = y - score
    bins = np.minimum((score * 15).astype(int), 14)
    errors = weights @ (residual[:, None] * (bins[:, None] == np.arange(15)))
    size = weights.sum(1)
    return dict(roc_auc=auc, average_precision=ap, brier=(weights @ residual**2)/size,
                ece_15=np.abs(errors).sum(1)/size), pos


def wilson(successes, n):
    z = NormalDist().inv_cdf(.975)
    p = successes/n
    center = p + z*z/(2*n)
    width = z * sqrt(p*(1-p)/n + z*z/(4*n*n))
    return tuple((center + sign*width)/(1+z*z/n) for sign in (-1, 1))


def mcnemar(a_only, b_only):
    n = a_only + b_only
    return min(1, 2 * sum(comb(n, i) for i in range(min(a_only, b_only)+1)) / 2**n)


def delong(y, a, b):
    """Paired DeLong from positive and negative placement values."""
    placements = []
    for score in (a, b):
        margin = score[y, None] - score[None, ~y]
        placements.append((margin > 0) + .5 * (margin == 0))
    diff = placements[0] - placements[1]
    delta = diff.mean()
    se = sqrt(diff.mean(1).var(ddof=1)/diff.shape[0] + diff.mean(0).var(ddof=1)/diff.shape[1])
    z = delta/se
    width = NormalDist().inv_cdf(.975)*se
    return delta, delta-width, delta+width, z, erfc(abs(z)/sqrt(2))
