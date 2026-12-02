"""Virtual strain gauge (VSG) size: GPG2 Eqn 7.3 and 7.4 and the per-method forms of App. C (KR-071).

Provenance: written clean-room by the plan S5 track A builder from KR-071 (Statement, Acceptance) and
validation/GPG_NOTES.md section 5.5 (GN:177-193: GPG2:4895-4902 Eqn 7.3, GPG2:4976-4992 Eqn 7.4, App. C.1
GPG2:6153-6160, C.3 GPG2:6196-6204, C.6 GPG2:6276, global GPG2:4909-4911). No oracle or third-party code. The C.2 form
("FE_triangle") was added by the plan S8 track F builder from KR-071's C.2 line after KR merge 1 (D-99b).

Eqn 7.3: L_VSG = (L_window - 1) L_step + L_subset, the window in data points; Eqn 7.4: L*_window =
(L_window - 1) L_step in px. The VSG is an estimate (ten parameters set it, GPG2:3213-3215), so every value
carries its label: "App. C.1 estimate", "Eqn. 7.3 estimate", "App. C.2 estimate", an [Inf] composition, or
"not estimated".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

METHODS = ("WG", "WG+filter", "CD", "PLS", "window+filter", "global", "FE_triangle")
LABEL_C1 = "App. C.1 estimate"
LABEL_EQN73 = "Eqn. 7.3 estimate"
LABEL_COMPOSED = "[Inf] composition (L_sw - 1 + L_fw - 1) L_step + L_subset; the GPG gives no composition rule"
LABEL_GLOBAL = "not estimated (global DIC; GPG2:4909-4911)"
LABEL_C2 = "App. C.2 estimate"                     # KR-071's C.2 line [Inf] (KR merge 1; D-99b)
_METHOD_SOURCE = {
    "WG": "GPG2 App. C.1: approximately the subset size (GPG2:6153-6155)",
    "WG+filter": "GPG2 App. C.1 with a post-filter: Eqn 7.3 with the filter window (GPG2:6158-6160)",
    "CD": "GPG2 App. C.6: L_window = 3, since 2h = L*_window = 2 L_step (GPG2:6276)",
    "PLS": "GPG2 App. C.3: Eqn 7.3 with L_window = 2m + 1 (GPG2:6196-6204)",
    "window+filter": "KR-071: strain window then post-filter, composed [Inf]",
    "global": "GPG2:4909-4911",
    "FE_triangle": "GPG2 App. C.2 (KR-071, KR-070 (d)): Eqn 7.3 with L_window = 3, 2 L_step + L_subset, since the "
                   "mean over a point's six triangles spans 2 L_step along x and y (GPG2:6171-6172)",
}


@dataclass(frozen=True)
class VSGEstimate:
    """One VSG estimate with its inputs (px, data points) and label; `mm` only with an image scale."""

    px: int | None
    method: str
    label: str
    subset_px: int
    step_px: int | None
    window_points: int | None
    window_px: int | None
    filter_points: int | None
    mm: float | None
    source: str


def _int(name: str, value, low: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < low:
        raise ValueError(f"{name} must be an integer >= {low}, got {value!r}")
    return int(value)


def _subset(value) -> int:
    size = _int("L_subset", value, 3)
    if size % 2 == 0:
        raise ValueError(f"L_subset must be odd (KR-026), got {size}")
    return size


def eqn_7_3(subset_px: int, step_px: int, window_points: int) -> int:
    """GPG2 Eqn 7.3: L_VSG = (L_window - 1) L_step + L_subset (px), the window in data points."""
    return (_int("L_window", window_points, 1) - 1) * _int("L_step", step_px, 1) + _subset(subset_px)


def eqn_7_4(step_px: int, window_points: int) -> int:
    """GPG2 Eqn 7.4: the window in px, L*_window = (L_window - 1) L_step."""
    return (_int("L_window", window_points, 1) - 1) * _int("L_step", step_px, 1)


def pls_window_points(half_width: int) -> int:
    """A PLS window of half-width m nodes holds L_window = 2m + 1 data points (KR-071)."""
    return 2 * _int("the PLS half-width m", half_width, 1) + 1


def _mm(px: int | None, px_per_mm: float | None) -> float | None:
    if px_per_mm is None:
        return None
    scale = float(px_per_mm)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"the image scale must be > 0 px/mm (KR-103), got {px_per_mm!r}")
    return None if px is None else px / scale


def _window(method: str, window_points, half_width) -> int:
    if (window_points is None) == (half_width is None):
        raise ValueError(f"{method} needs its strain window: window_points or half_width, exactly one")
    return pls_window_points(half_width) if window_points is None else _int("L_window", window_points, 1)


def vsg(method: str, subset_px: int, step_px: int | None = None, window_points: int | None = None,
        filter_points: int | None = None, half_width: int | None = None, px_per_mm: float | None = None
        ) -> VSGEstimate:
    """The VSG of one strain output by its method (KR-071):
    - "WG": about L_subset (App. C.1; Eqn 7.3 does not apply without a window);
    - "WG+filter": Eqn 7.3 with the post-filter window (filter_points);
    - "CD": Eqn 7.3 with L_window = 3;
    - "PLS": Eqn 7.3 with the strain window (window_points, or half_width m giving 2m + 1);
    - "window+filter": (L_sw - 1 + L_fw - 1) L_step + L_subset, labelled [Inf];
    - "global": not estimated (px None);
    - "FE_triangle": Eqn 7.3 with L_window = 3, labelled "App. C.2 estimate" (no strain or filter window).
    `px_per_mm` (KR-103 stores px/mm) adds the value in mm (Eqn 7.3 Note 3)."""
    if method not in METHODS:
        raise ValueError(f"unknown strain method {method!r}; choose one of {METHODS}")
    subset = _subset(subset_px)
    if method in ("WG", "global"):
        if window_points is not None or filter_points is not None or half_width is not None:
            raise ValueError(f"{method} takes no strain or filter window")
        px = subset if method == "WG" else None
        label = LABEL_C1 if method == "WG" else LABEL_GLOBAL
        step = None if step_px is None else _int("L_step", step_px, 1)
        return VSGEstimate(px, method, label, subset, step, None, None, None, _mm(px, px_per_mm),
                           _METHOD_SOURCE[method])
    step = _int("L_step", step_px, 1)
    if method == "WG+filter":
        if window_points is not None or half_width is not None:
            raise ValueError("WG+filter takes the filter window only (filter_points)")
        points = _int("L_fw (filter window)", filter_points, 1)
        px, label, fpoints = eqn_7_3(subset, step, points), LABEL_EQN73, points
    elif method == "CD":
        if window_points not in (None, 3) or half_width is not None or filter_points is not None:
            raise ValueError("CD has a 3-point window (GPG2:6276) and no filter")
        points, fpoints = 3, None
        px, label = eqn_7_3(subset, step, points), LABEL_EQN73
    elif method == "FE_triangle":
        if window_points is not None or half_width is not None or filter_points is not None:
            raise ValueError("FE_triangle (KR-070 (d)) has no strain window and no post-filter")
        points, fpoints = 3, None
        px, label = eqn_7_3(subset, step, points), LABEL_C2
    elif method == "PLS":
        if filter_points is not None:
            raise ValueError("PLS with a post-filter is the 'window+filter' method")
        points, fpoints = _window(method, window_points, half_width), None
        px, label = eqn_7_3(subset, step, points), LABEL_EQN73
    else:  # window+filter
        points = _window(method, window_points, half_width)
        fpoints = _int("L_fw (filter window)", filter_points, 1)
        px, label = (points - 1 + fpoints - 1) * step + subset, LABEL_COMPOSED
    window_px = None if method == "WG+filter" else eqn_7_4(step, points)
    return VSGEstimate(px, method, label, subset, step, None if method == "WG+filter" else points, window_px,
                       fpoints, _mm(px, px_per_mm), _METHOD_SOURCE[method])


# ---------------------------------------------------------------- one image scale for strain (lead ruling 25 (l))
EQUAL_SCALES = "strain needs equal scales in x and y in this release"


class UnequalScalesError(ValueError):
    """Lead ruling 25 (l): strain refused because Scale y differs from Scale x (the words in `EQUAL_SCALES`)."""


def _shown(a: float, b: float) -> str:
    """`a` as :g, or in full when :g would print `b` the same: a near-equal pair is refused (exact inequality) and
    must read as two numbers (ruling 105 (b) (2))."""
    return f"{a:g}" if f"{a:g}" != f"{b:g}" else repr(a)


class BandPitchError(ValueError):
    """A band whose rows and columns are at different pitches (MET-1): its cause and its one fix, kept apart so a
    command can state them in its own refusal form (T7-21 E9)."""

    def __init__(self, cause: str, fix: str) -> None:
        super().__init__(f"{cause}; fix: {fix}")
        self.cause, self.fix = cause, fix


def one_pitch(points):
    """`points`, refused when it is a band whose rows (1 px) and columns are at different pitches: strain takes one
    step for both axes (MET-1). `metrology.strain`'s settings check asks it first, for every method (T7-21 E9)."""
    if points.kind == "band" and points.spacing != 1 and points.m > 0:
        raise BandPitchError(f"strain on a band: its rows are 1 px apart and its columns {points.spacing} px apart "
                             "(row A7), and the strain computation takes one step for both axes",
                             "use a band of spacing 1 or a lattice")
    return points


def check_equal_scales(scale) -> None:
    """Refuse strain when the image scales differ (lead ruling 25 (l); ruling 99 (z) (1)). A strain's gradients are px
    over px, so under s_x != s_y px/mm the specimen's du/dY is (s_y / s_x) times the px one and dv/dX (s_x / s_y)
    times: exy would mix the two frames. `scale`: a settings Scale, an (x, y) px/mm pair or None (no scale)."""
    if scale is None:
        return
    sx, sy = (scale.px_per_mm_x, scale.px_per_mm_y) if hasattr(scale, "px_per_mm_x") else tuple(scale)
    sx, sy = float(sx), float(sy)
    if sx != sy:
        raise UnequalScalesError(
            f"{EQUAL_SCALES} (lead ruling 25 (l)): Scale x is {_shown(sx, sy)} px/mm and Scale y is {_shown(sy, sx)} "
            f"px/mm; the strain of the px gradients would need du/dY times s_y/s_x = {_shown(sy / sx, 1.0)} and dv/dX "
            f"times s_x/s_y = {_shown(sx / sy, 1.0)}, which this release does not apply, so exy would be wrong; fix: "
            "set Scale y equal to Scale x (one scale for both axes)")


def strain_vsg_mm(vsg_px, px_per_mm) -> tuple[float, float] | None:
    """A strain's VSG in mm along x and y, None without a scale; unequal x and y refused (`check_equal_scales`)."""
    check_equal_scales(px_per_mm)
    return None if px_per_mm is None else (vsg_px / float(px_per_mm[0]), vsg_px / float(px_per_mm[1]))
