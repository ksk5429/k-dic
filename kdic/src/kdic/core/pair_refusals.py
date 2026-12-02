"""The pre-run refusals of `core.pairsolve.build`'s image and full-scale rules (S7 checks 6, CW-7; ANALYSE review r3,
R3-W2).

Provenance: moved unchanged from `core.pairsolve` by the MERGE3B integrator (13 Nov 2026), a pure move that keeps
`core/pairsolve.py` within KR-155's 400 lines after the merge of unit X1-CHAN; `core.pairsolve` imports both names
back, so every caller (`pairsolve.finite_refusals`, `pairsolve.full_scale_refusals`) is unchanged. No third-party code.
"""
from __future__ import annotations

import numpy as np

from kdic.core import screen


def finite_refusals(name: str, values) -> list[str]:
    """The refusal of `build`'s rule for an image without a finite pixel (S6's `screen._filled`, which fills each NaN or
    infinite pixel with the mean of the finite ones), stated before a run starts (S7 check 6, CW-7). `values`: the
    grey levels `build` would take; integer data is always finite. [] when the image can be built."""
    a = np.asarray(values)
    if a.dtype.kind != "f":
        return []
    try:
        screen._filled(a)
    except ValueError as exc:
        return [f"{name}: {exc} (all {a.size} pixels are NaN or infinite); S6 fills each NaN or infinite pixel with the "
                "mean of the finite ones before the B-spline prefilter (screen.ImagePair.build), so an image needs at "
                "least one finite pixel; fix: give the image with finite grey levels (export it again from its "
                "source), or leave it out of the series"]
    return []


def full_scale_refusals(names, scales, plan, full_scale=None) -> list[str]:
    """The refusals of `build`'s full-scale rule for every pair of `plan` ((current, reference) indices), stated before
    a run starts (ANALYSE review r3, R3-W2): the given full_scale must be a finite number of grey levels > 0 (S6's
    `screen._full_scale`); without one, each pair's reference must carry its own (`scales[i]`: 2^bits - 1 for integer
    data, None for float data; KR-012 (d): the FLAT threshold is per bit depth). [] when every pair can be built."""
    fix = "fix: give full_scale in grey levels, for example 65535 for 16-bit data (k-dic analyse --full-scale GL)"
    if full_scale is not None:
        try:
            screen._full_scale((), full_scale)
        except (ValueError, TypeError, OverflowError) as exc:
            return [f"full scale: full_scale must be a finite number of grey levels > 0 ({exc}); {fix}"]
        return []
    floats = sorted({r for _, r in plan if scales[r] is None})
    if not floats:
        return []
    listed = ", ".join(names[r] for r in floats)
    return [f"full scale: {listed} hold float grey levels, which carry no full scale, and the FLAT threshold is per bit "
            f"depth (KR-012 (d)); {fix}, or use integer images"]
