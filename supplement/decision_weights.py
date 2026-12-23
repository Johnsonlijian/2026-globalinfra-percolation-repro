"""Loss limits, referral and exact integration over a uniform target band."""
from math import ceil
import numpy as np

# Unit-scale probabilities can acquire a few ulps when complemented or subtracted.
ROUND_OFF = 8 * np.finfo(float).eps


def fraction(x, band=(.15, .55)):
    a, b = band
    if not 0 <= a < b <= 1 or not np.isfinite(x).all():
        raise ValueError("Invalid band or non-finite cutoff")
    return np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0., 1.)


def allowance(errors, level=.95):
    x = np.asarray(errors, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Supply a vector of absolute errors")
    k = ceil((len(x) + 1) * level)
    if not 1 <= k <= len(x):
        raise ValueError("Rank unavailable")
    return float(np.sort(x)[k - 1])


def accepts(limit, target):
    """Equality accepts, including round-off in 1 - retention."""
    if not np.isfinite(limit).all() or not np.isfinite(target).all():
        raise ValueError("Non-finite decision input")
    return np.asarray(limit, float) - np.asarray(target, float) >= -ROUND_OFF


def allocation(predicted, reference, q, band=(.15, .55)):
    """Per-window [retained agreement, false accept, false reject, referred].
    Values are fractions of all targets. The endpoints have measure zero.
    Use abs(predicted-target) <= q for a decision at an individual target.
    """
    x, y = np.asarray(predicted, float), np.asarray(reference, float)
    if x.shape != y.shape or x.size == 0 or not np.isfinite(q) or q < 0:
        raise ValueError("Unmatched windows or invalid allowance")
    lo, hi, truth = [fraction(v, band) for v in (x - q, x + q, y)]
    correct = np.minimum(lo, truth) + (1 - np.maximum(hi, truth))
    return np.stack((correct, np.maximum(lo - truth, 0.),
                     np.maximum(truth - hi, 0.), hi - lo), axis=-1)


def workload(predicted, reference, target, q):
    x, y = np.asarray(predicted, float), np.asarray(reference, float)
    if x.shape != y.shape or not np.isfinite(q) or q < 0:
        raise ValueError("Unmatched windows or invalid allowance")
    referred = accepts(q, np.abs(x - target))
    reversed_choice = accepts(x, target) != accepts(y, target)
    return referred, referred & reversed_choice
