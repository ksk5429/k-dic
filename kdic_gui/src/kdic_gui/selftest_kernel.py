"""numba self-test kernel for `kdic-gui --smoke` (plan S9g C3 and C4).

One parallel, cached, GIL-free kernel: the smoke asserts the omp threading layer (C4) and, on a second run with
the same cache folder, a cache hit (C3). The sum is of multiples of 0.5 far below 2**53, so it is exact in any
reduction order: sum_{i < 100000} (i mod 7) / 2 = (14285 * 21 + 10) / 2 = 149997.5.
"""
from __future__ import annotations

from numba import njit, prange


@njit(parallel=True, cache=True, nogil=True)
def weighted_sum(n):
    acc = 0.0
    for i in prange(n):
        acc += (i % 7) * 0.5
    return acc
