"""Explicit FTCS stability limit for constant diffusivity."""
import math


def max_stable_dt(alpha, *spacing):
    if not spacing or not all(math.isfinite(v) and v > 0 for v in (alpha, *spacing)):
        raise ValueError('Positive finite diffusivity and spacing required')
    return 1 / (2 * alpha * sum(1 / h**2 for h in spacing))


def stable_dt(alpha, *spacing, requested=0.1, safety=0.9):
    if not math.isfinite(requested) or requested <= 0 or not 0 < safety <= 1:
        raise ValueError('Invalid requested step or safety factor')
    return min(requested, safety * max_stable_dt(alpha, *spacing))
