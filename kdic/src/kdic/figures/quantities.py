"""What a figure shows, as numbers: values on K-DIC's lattice, no-value cells, marks by failure class, counts,
colour limits, the dot-hatch threshold, strain and the floor (spec 004 FR-007, FR-009-FR-015, FR-020, FR-026-FR-028,
FR-048). Pure numpy; strain and the floor are K-DIC's own (`kdic.metrology`), never re-implemented.

Provenance: written by the lane FIG builder from spec 004; the lattice is `metrology.strain.lattice_indices` and
`to_grid` (`strain.py:302-320`); one fixed, symmetric scale per quantity for the whole run saturating at its ends
follows paper5's field maps (`F5:lib/fields.py:62-65`, rule re-implemented); no third-party code.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from kdic.figures import style
from kdic.metrology.strain import NO_WINDOW, STRAIN_OK, lattice_indices, strain_for_result, to_grid
from kdic.status import Flag, Status

PERCENTILE = 99                  # SFIG.colour_limit_percentile (Q6, D-76)
NEG_FRACTION = 0.1               # SFIG.negative_hatch_fraction (Q10 (a), D-76)
SCALEBAR_FRACTION = 0.2          # SFIG.scalebar_fraction_max
MICRO = 1e6                      # strain to microstrain (FR-021)
SIGNED = ("u", "v", "exx", "eyy", "exy")
SIGMAS = ("sigma_u", "sigma_v")
STRAINS = ("exx", "eyy", "exy")
STATUS_NAMES = {int(s): s.name for s in Status}
WORDS = {"u": "Horizontal displacement u", "v": "Vertical displacement v",
         "sigma_u": f"Predicted uncertainty {style.SIGMA}u", "sigma_v": f"Predicted uncertainty {style.SIGMA}v",
         "exx": f"Normal strain {style.GREEK_EPS}xx", "eyy": f"Normal strain {style.GREEK_EPS}yy",
         "exy": f"Shear strain {style.GREEK_EPS}xy", "status": "Status of each point"}


def nice_ceil(x: float) -> float:
    """The smallest 1-2-5 value at or above x > 0."""
    e = math.floor(math.log10(x))
    return min(c for c in (float(f"{m}e{k}") for k in (e - 1, e, e + 1) for m in (1, 2, 5)) if c >= x)


def nice_floor(x: float) -> float:
    """The largest 1-2-5 value at or below x > 0."""
    e = math.floor(math.log10(x))
    return max(c for c in (float(f"{m}e{k}") for k in (e - 1, e, e + 1) for m in (1, 2, 5)) if c <= x)


def number(x: float):
    """A float that is a whole number as an int (so that 50.0 prints as 50)."""
    return int(x) if float(x).is_integer() else float(x)


def ticks(lo: float, hi: float, n: int = 6) -> list:
    step = nice_ceil((hi - lo) / n)
    first = math.ceil(lo / step)
    return [number(round(k * step, 12)) for k in range(first, math.floor(hi / step) + 1)]


@dataclass(frozen=True, eq=False)
class Grid:
    ix: np.ndarray
    iy: np.ndarray
    shape: tuple[int, int]          # (ny, nx)
    step: int
    x0: float
    y0: float
    row_step: int | None = None     # rows apart, when not `step`: a band's rows are 1 px apart (core/grid.py; FIG-A3)

    @classmethod
    def of(cls, x, y, step: int, row_step: int | None = None) -> Grid:
        dy = int(step) if row_step is None else int(row_step)
        ix, iy, shape = lattice_indices(x, np.asarray(y, dtype=float) * (step / dy), step)    # rows as if `step` apart
        return cls(ix, iy, shape, int(step), float(np.min(x)), float(np.min(y)), dy)

    @classmethod
    def of_run(cls, run) -> Grid:
        """The run's own lattice: a band's columns `spacing` px apart and its rows 1 px apart (FIG-A3)."""
        p = run.effective.points
        return cls.of(run.view.x, run.view.y, p.spacing, 1 if p.kind == "band" else p.spacing)

    @property
    def dy(self) -> int:
        return self.step if self.row_step is None else self.row_step

    def put(self, values) -> np.ndarray:
        return to_grid(values, self.ix, self.iy, self.shape)

    @property
    def x_edges(self) -> np.ndarray:
        return self.x0 - self.step / 2 + self.step * np.arange(self.shape[1] + 1)

    @property
    def y_edges(self) -> np.ndarray:
        return self.y0 - self.dy / 2 + self.dy * np.arange(self.shape[0] + 1)

    @property
    def has_point(self) -> np.ndarray:
        return np.isfinite(self.put(np.ones(self.ix.size)))

    @property
    def missing(self) -> tuple[np.ndarray, np.ndarray]:
        """x, y of the lattice nodes without a point (row by row)."""
        iy, ix = np.nonzero(~self.has_point)
        return self.x0 + self.step * ix.astype(float), self.y0 + self.dy * iy.astype(float)

    @property
    def n_holes(self) -> int:
        return int(self.shape[0] * self.shape[1] - self.ix.size)


@dataclass(frozen=True, eq=False)
class MapData:
    quantity: str
    k: int                           # result frame (0-based)
    image: int                       # image index (frame_index[k])
    unit: str
    kind: str                        # "diverging" | "sequential" | "status"
    grid: Grid
    point_values: np.ndarray         # (P,), NaN at every no-value point
    status: np.ndarray               # (P,) status codes of the frame
    marks: dict                      # mark class -> point indices
    limit: float | None
    limit_rule: str
    threshold: float | None          # dot hatch below it (diverging maps)
    counts: dict = field(default_factory=dict)
    warned: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))   # T8-FLAGS: values with a mark

    @property
    def values(self) -> np.ndarray:
        return self.grid.put(self.point_values)

    @property
    def no_value(self) -> np.ndarray:
        if self.kind != "status":
            return ~np.isfinite(self.values)
        return ~(self.grid.put((self.status == 0).astype(float)) == 1.0)

    @property
    def hatched_points(self) -> np.ndarray:
        if self.threshold is None:
            return np.zeros(self.point_values.shape, bool)
        with np.errstate(invalid="ignore"):
            return np.isfinite(self.point_values) & (self.point_values < self.threshold)


def label(quantity: str, unit: str) -> str:
    if quantity == "status":
        return WORDS["status"]
    return f"{WORDS[quantity]} ({unit})"


def unit_of(quantity: str, units: str) -> str:
    return style.STRAIN_UNIT if quantity in STRAINS else units


def displacement_values(run, quantity: str, units: str) -> np.ndarray:
    """(F, P) values of u, v, sigma_u or sigma_v; NaN where invalid; mm by each component's own axis (FR-020)."""
    a = np.array(run.arrays[quantity], dtype=float)
    if units == "mm":
        s = run.scale
        a = a / (s.px_per_mm_x if quantity in ("u", "sigma_u") else s.px_per_mm_y)
    return a


def strain_field(run):
    """K-DIC's strain of the run with its effective settings (FR-007), or None for a displacement-only run."""
    if not run.effective.qoi.has_strain:
        return None
    return strain_for_result(run.view, run.effective)


def strain_values(sf, quantity: str) -> np.ndarray:
    ok = np.asarray(sf.status) == STRAIN_OK
    return np.where(ok, np.asarray(getattr(sf.strain, quantity), float), np.nan) * MICRO


def all_frames(run, quantity: str, units: str, sf=None) -> np.ndarray:
    return strain_values(sf, quantity) if quantity in STRAINS else displacement_values(run, quantity, units)


def colour_limit(values: np.ndarray, given: float | None) -> tuple[float, str, bool]:
    """(L, rule, every valid value is 0) for one quantity over all frames (FR-014, FR-015)."""
    if given is not None:
        return float(given), "given by the member (--limit)", False
    good = np.abs(values[np.isfinite(values)])
    if good.size == 0 or float(good.max()) == 0.0:
        return 1.0, "every valid value is 0: the scale is +-1 unit", good.size > 0
    p = float(np.percentile(good, PERCENTILE))
    if p == 0.0:
        return nice_ceil(float(good.max())), "the 99th percentile of the values is 0: L from the largest |value|", False
    return nice_ceil(p), "", False


def failure_marks(status: np.ndarray) -> dict:
    out = {}
    for cls, names in style.FAILURE_CLASSES.items():
        codes = [int(Status[n]) for n in names]
        idx = np.flatnonzero(np.isin(status, codes))
        if idx.size:
            out[cls] = idx
    return out


def warned_points(run, k: int) -> np.ndarray:
    """The valid points of result frame k that carry a warning mark of the register (`kdic.flag_words`): drawn
    with style.WARNING_MARK, never like an unmarked value (T8-FLAGS item 4; D-167e)."""
    import kdic.flag_words as flag_words  # noqa: PLC0415  (by full name: kdic.__getattr__ loads kdic.api)
    flags = run.arrays.get("flags")
    if flags is None:
        return np.zeros(0, np.int64)
    return np.flatnonzero(flag_words.marked(flags[k], np.asarray(run.arrays["valid"][k], bool)))


def strain_warned(sf, k: int) -> np.ndarray:
    """Bool per point of result frame k: a strain value whose strain field's own flags carry a warning mark (an
    off-centre PLS1 window; T9-PLSWARN, T9-PLSREAD; D-167e): the strain maps and cuts draw it with the mark."""
    import kdic.flag_words as flag_words  # noqa: PLC0415  (by full name, as warned_points)
    return flag_words.marked(np.asarray(sf.flags[k]), np.asarray(sf.status[k]) == STRAIN_OK)


def _mark_counts(flags, valid) -> dict:
    """n_marked, n_unmarked and, by name, the warning marks and the information bits of the valid points."""
    import kdic.flag_words as flag_words  # noqa: PLC0415
    fl = np.zeros(valid.shape, np.uint16) if flags is None else np.asarray(flags)
    marked = int(flag_words.marked(fl, valid).sum())
    return {"n_marked": marked, "n_unmarked": int(valid.sum()) - marked,
            "per_mark": flag_words.mark_counts(fl, valid)[0],
            "per_information": flag_words.information_counts(fl, valid)[0]}


def frame_counts(run, k: int) -> dict:
    status = np.asarray(run.arrays["status"][k])
    flags = run.arrays.get("flags")
    per_reason = {STATUS_NAMES[c]: int((status == c).sum()) for c in sorted(set(status.tolist())) if c not in (0, 11)}
    per_class = {cls: int(np.isin(status, [int(Status[n]) for n in names]).sum())
                 for cls, names in style.FAILURE_CLASSES.items()}
    return {"n_points": int(status.size), "n_valid": int(np.asarray(run.arrays["valid"][k]).sum()),
            "n_failed": int(((status != 0) & (status != int(Status.MASKED))).sum()), "per_reason": per_reason,
            "per_class": {c: n for c, n in per_class.items() if n}, "n_masked": int((status == Status.MASKED).sum()),
            "n_saturated_flag": 0 if flags is None else int(((flags[k] & int(Flag.SATURATED)) != 0).sum()),
            **_mark_counts(None if flags is None else flags[k], np.asarray(run.arrays["valid"][k], bool))}


def map_data(run, quantity: str, k: int, units: str, limits: dict | None, grid: Grid, sf=None) -> MapData:
    """The map of one quantity of result frame k: values, marks, counts, the run-wide limit (FR-009-FR-015)."""
    status = np.asarray(run.arrays["status"][k]).astype(int)
    counts = frame_counts(run, k)
    counts["n_holes"] = grid.n_holes
    if quantity == "status":
        return MapData("status", k, int(run.view.frame_index[k]), "", "status", grid,
                       np.where(status == 0, 0.0, np.nan), status, failure_marks(status), None, "", None, counts,
                       warned_points(run, k))
    every = all_frames(run, quantity, units, sf)
    return value_map(run, quantity, k, unit_of(quantity, units), grid, every, counts, (limits or {}).get(quantity),
                     sf)


def value_map(run, quantity: str, k: int, unit: str, grid: Grid, every: np.ndarray, counts: dict,
              given: float | None, sf=None) -> MapData:
    """A signed or sequential map of `every[k]` (all frames for the limit), failed points never coloured."""
    status = np.asarray(run.arrays["status"][k]).astype(int)
    marks = failure_marks(status)
    vals = np.array(every[k], dtype=float)
    vals[status != 0] = np.nan
    limit, rule, zero = colour_limit(every, given)
    if not rule:
        rule = style.LIMIT_RULE.format(p=PERCENTILE, q=quantity)
    counts["all_zero"] = zero
    warned = warned_points(run, k)
    if quantity in STRAINS:
        sst = np.asarray(sf.status[k])
        no_window = np.flatnonzero((status == 0) & (sst == NO_WINDOW))
        if no_window.size:
            marks[style.STRAIN_FAILURE] = no_window
        flags = np.asarray(sf.flags[k])
        counts["n_strain_failed"] = int(no_window.size)
        counts["n_reduced_window"] = int(((sst == STRAIN_OK) & ((flags & int(Flag.REDUCED_WINDOW)) != 0)).sum())
        # T9-PLSWARN (D-199c, D-167e): a strain value that carries a warning mark of the strain field's own flags (an
        # off-centre PLS1 window) is drawn with the mark too
        own = strain_warned(sf, k)
        warned = np.union1d(warned, np.flatnonzero(own))
        counts["n_strain_marked"] = int((own & np.isfinite(vals)).sum())     # T9-PLSREAD: drawn, so counted
    kind = "diverging" if quantity in SIGNED else "sequential"
    good = np.isfinite(vals)
    over = np.abs(vals[good]) > limit if kind == "diverging" else vals[good] > limit
    counts["n_saturated_colour"] = int(over.sum())
    threshold = -limit * NEG_FRACTION if kind == "diverging" else None
    md = MapData(quantity, k, int(run.view.frame_index[k]), unit, kind, grid, vals, status, marks, limit, rule,
                 threshold, counts, warned[np.isfinite(vals[warned])])          # a value drawn: its mark too
    counts["n_hatched"] = int(md.hatched_points.sum())
    counts["n_coloured"] = int(good.sum())
    return md


def floor_frames(floor, units: str, sf=None) -> dict:
    """Per component, the floor run's (F, P) values minus each frame's mean over its valid points (FR-028), and the
    subtracted means."""
    out = {}
    comps = ["u", "v"] + (list(STRAINS) if sf is not None else [])
    for c in comps:
        a = all_frames(floor, c, units, sf)
        means = np.array([float(np.mean(f[np.isfinite(f)])) if np.isfinite(f).any() else math.nan for f in a])
        out[c] = (a - means[:, None], means)
    return out


def floor_report(floor):
    """K-DIC's floor of the floor run with its own effective settings (FR-027): `floor_from_result`."""
    from kdic.metrology.floors import floor_from_result  # noqa: PLC0415
    return floor_from_result(floor.effective, floor.view)


def floor_binding(report, run):
    """K-DIC's binding between the two runs' effective settings (FR-027); FloorMismatchError when it refuses."""
    return report.binding(run.effective)


def band_sigmas(report) -> dict:
    """Per component, the band's sigma: that component's own floor, ComponentFloor.summary_sigma (FR-026)."""
    return {c.component: float(c.summary_sigma) for c in report.floor.components}


def scalebar(width_px: float, px_per_mm: float | None) -> tuple[float, float | None]:
    """(length in px, length in mm or None): the largest 1-2-5 length not above a fifth of the width (FR-022)."""
    if px_per_mm is None:
        px = nice_floor(width_px * SCALEBAR_FRACTION)
        return number(px), None
    mm = nice_floor(width_px * SCALEBAR_FRACTION / px_per_mm)
    return mm * px_per_mm, number(mm)


def scales_differ(scale) -> bool:
    return scale is not None and scale.px_per_mm_x != scale.px_per_mm_y


def kr103_flag(scale) -> bool:
    """KR-103: the x and y scales differ by more than twice their combined uncertainty. No comparison when an
    uncertainty was not given (None; ruling 104 (b)); a stated 0 is compared."""
    if scale is None or scale.u_x is None or scale.u_y is None:
        return False
    return abs(scale.px_per_mm_x - scale.px_per_mm_y) > 2 * math.hypot(scale.u_x, scale.u_y)


def floors_unit(component: str) -> str:
    """The floor's own unit of a component: px for u and v, 1 for the strains (metrology/floors.py UNITS)."""
    return "px" if component in ("u", "v") else "1"
