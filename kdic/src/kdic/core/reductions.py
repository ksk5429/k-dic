"""Fixed-order compensated sums for statistics (ARCH 3 `core/reductions.py`; P2:188; ARCH 6.3 rule 5).

Provenance: written from Neumaier's improved Kahan-Babuska summation (A. Neumaier, "Rundungsfehleranalyse einiger
Verfahren zur Summation endlicher Summen", ZAMM 54 (1974) 39-51): the running sum s is the naive sum, and c
collects the rounding error of each addition from whichever operand is larger in magnitude. No third-party code.

Every sum runs serially in index order inside one thread (no cross-thread reduction), so its bits do not depend
on the thread count. The result equals math.fsum to within an ulp or two on data of moderate condition number.
Non-finite input follows the naive running sum: inf stays inf, NaN (or inf - inf) gives NaN.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(nogil=True, cache=True)
def neumaier_add(s, c, x):
    """One compensated step: returns the new (s, c) after adding x; the sum is s + c."""
    t = s + x
    if abs(s) >= abs(x):
        c += (s - t) + x
    else:
        c += (x - t) + s
    return t, c


@njit(nogil=True, cache=True)
def neumaier_sum(x):
    """Compensated sum of a 1-D float64 array in index order (0.0 for an empty array)."""
    s = 0.0
    c = 0.0
    for i in range(x.size):
        s, c = neumaier_add(s, c, x[i])
    if not math.isfinite(s):
        return s
    return s + c


@njit(nogil=True, cache=True)
def neumaier_mean(x):
    """neumaier_sum(x) / x.size; NaN for an empty array."""
    if x.size == 0:
        return np.nan
    return neumaier_sum(x) / x.size
