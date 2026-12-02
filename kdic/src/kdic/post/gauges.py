"""Virtual gauges: rectangles, polygons, extensometers and gauge grids in mm (KR-112; D-81i; plan S8 track G).

Provenance: I0 stub written by the S8 I0 agent from plans/S8_S9_TRACKS.md section 2 (interface stubs); bodies written
by the S8 track G builder from KR-112, KR-223 and the plan's G1 and G2 (specification level); no third-party code.

- Membership (INSIDE_RULE): a gauge is a closed region; a data point on an edge or a vertex is inside. A rectangle
  is x0 <= x <= x1 and y0 <= y <= y1 (px, y down); a polygon is its edges plus its even-odd interior.
- A gauge value is, per frame, the numpy mean of each strain component (exx, eyy, exy of the strain field's measure)
  over the frame's valid points inside the gauge: a point with a strain value whose displacement is CONVERGED with
  no flag of `status.STRAIN_EXCLUDED_FLAGS` or SATURATED, so MASKED, SATURATED and DISCONTINUITY points take no
  part (plan contract rule (5)). `n_points` is the largest per-frame count; a count that varies is labelled.
- Each gauge reports its region (vertices and area, in px and with a scale in mm) and the VSG of the underlying
  strain: a gauge average is a further spatial filter (KR-112, GPG2:3200-3201).
- The extensometer reports |X1 + u1 - X0 - u0| - |X1 - X0| per frame between the given points snapped to the nearest
  data points whose displacement is valid in every frame (ties: the lower point index), in px and with a scale in mm
  (each axis divided by its px/mm before the norm).
- Sigma (KR-223 (c); plan rule 3): a gauge of the small-strain or gradient measure is a linear form in u and v, the
  mean of B's strain operator rows of its points (`gauge_forms`); the extensometer's first-order form is the deformed
  unit vector on its two points (`extensometer_form`); each form's sigma comes from A's
  `metrology.propagate.linear_operator_sigma` with A's label. A nonlinear measure's gauge sigma is first order and a
  WG gauge's sigma the upper bound sum_i |w_i| sigma_i, each labelled (lead ruling 51 1.11 (e)). The forms and the
  sigma live in `post.gauge_sigma`.
- Marks (TRAIN8 unit T8-READERS, lead ruling 251 (b)5; D-167e: no doubtful value is shown without a mark): a gauge
  value whose input carries a warning mark of the register (`kdic.flag_words`, read at call time; RECOVERED and
  HIGH_UNCERTAINTY can, the other marks keep their point out above) carries the mark too, as the robust strain does,
  and is kept: leaving it out would move the value. The input of an area gauge at a frame is the set of points it
  averages there, the extensometer's its two snapped points. `marks` holds per frame each mark's number of input
  points, `marked` the frames with any; one label per marked gauge names them (`k-dic gauges` writes the labels).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

import kdic.flag_words as flag_words  # by full name: `from kdic import` would load kdic.api (kdic.__getattr__)
from kdic.post import gauge_sigma as gs
from kdic.post.gauge_sigma import COMPONENTS, LinearForm, extensometer_form, gauge_forms  # noqa: F401  (API)
from kdic.status import STRAIN_EXCLUDED_FLAGS, Flag, Status

INSIDE_RULE = "closed region: a data point on an edge or a vertex of the gauge is inside it"
NO_POINT = "no valid point"
_FIX = "fix: give a gauge with a positive area (or two distinct extensometer points) in px of the reference image"


def _xy(p, what: str) -> tuple[float, float]:
    try:
        x, y = (float(v) for v in p)
    except (TypeError, ValueError):
        raise ValueError(f"{what}: a point is two numbers (x, y) in px; {_FIX}") from None
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"{what}: the point ({x}, {y}) is not finite; {_FIX}")
    return x, y


def _area(vertices) -> float:
    x, y = np.asarray(vertices, dtype=float).T
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))) / 2


@dataclass(frozen=True)
class RectGauge:
    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        (x0, y0), (x1, y1) = _xy((self.x0, self.y0), "rectangle gauge"), _xy((self.x1, self.y1), "rectangle gauge")
        if not (x1 > x0 and y1 > y0):
            raise ValueError(f"rectangle gauge: needs x0 < x1 and y0 < y1, got ({x0}, {y0}, {x1}, {y1}); {_FIX}")
        for name, value in zip(("x0", "y0", "x1", "y1"), (x0, y0, x1, y1)):
            object.__setattr__(self, name, value)

    @property
    def vertices(self) -> tuple[tuple[float, float], ...]:
        return (self.x0, self.y0), (self.x1, self.y0), (self.x1, self.y1), (self.x0, self.y1)


@dataclass(frozen=True)
class PolygonGauge:
    vertices: Any

    def __post_init__(self) -> None:
        verts = tuple(_xy(p, "polygon gauge") for p in self.vertices)
        if len(verts) < 3 or _area(verts) == 0:
            raise ValueError(f"polygon gauge: needs at least 3 vertices enclosing a positive area; {_FIX}")
        object.__setattr__(self, "vertices", verts)


@dataclass(frozen=True)
class Extensometer:
    p0: Any
    p1: Any

    def __post_init__(self) -> None:
        p0, p1 = _xy(self.p0, "extensometer"), _xy(self.p1, "extensometer")
        if p0 == p1:
            raise ValueError(f"extensometer: its two points are the same point {p0}; {_FIX}")
        object.__setattr__(self, "p0", p0)
        object.__setattr__(self, "p1", p1)


@dataclass(frozen=True, eq=False)
class StrainInput:
    """What a gauge reads of a strain field: the components (F, P), where a strain value exists, the method,
    measure and window, the VSG in px, the gradients (dudx, dudy, dvdx, dvdy) when known (a nonlinear measure's
    first-order sigma) and the field itself when known (A's WG sigma). `from_field` takes all from a
    `metrology.strain.StrainField`."""

    exx: np.ndarray
    eyy: np.ndarray
    exy: np.ndarray
    ok: np.ndarray
    method: str
    measure: str
    window_points: int | None
    vsg_px: float | None
    grad: Any = None
    field: Any = None

    @classmethod
    def from_field(cls, field) -> StrainInput:
        from kdic.metrology.strain import STRAIN_OK  # noqa: PLC0415  (scipy: imported when a gauge is computed)
        s = field.strain
        return cls(s.exx, s.eyy, s.exy, np.asarray(field.status) == STRAIN_OK, field.method, s.measure,
                   s.window_points, field.vsg.px, (s.dudx, s.dudy, s.dvdx, s.dvdy), field)


@dataclass(frozen=True, eq=False)
class AreaValue:
    id: str
    kind: str
    vertices_px: tuple
    vertices_mm: tuple | None
    area_px2: float
    area_mm2: float | None
    n_points: int
    vsg_px: float | None
    values: Mapping[str, np.ndarray]
    sigma: Mapping[str, np.ndarray] | None
    sigma_label: str | None
    reason: str | None
    marks: tuple = ()           # per frame: warning mark -> input points that carry it (module docstring, Marks)

    @property
    def marked(self) -> np.ndarray:
        """(F,) bool: the frames whose value carries a warning mark."""
        return np.array([bool(m) for m in self.marks], bool)


@dataclass(frozen=True, eq=False)
class ExtensometerValue:
    id: str
    p0_given: tuple
    p1_given: tuple
    p0: tuple
    p1: tuple
    length_px: float
    length_mm: float | None
    elongation_px: np.ndarray
    elongation_mm: np.ndarray | None
    sigma_px: np.ndarray | None
    sigma_label: str | None
    reason: str | None
    marks: tuple = ()           # per frame: warning mark -> snapped points that carry it

    @property
    def marked(self) -> np.ndarray:
        return np.array([bool(m) for m in self.marks], bool)


@dataclass(frozen=True, eq=False)
class GaugeResult:
    gauges: tuple
    scale: tuple[float, float] | None
    method: str
    measure: str
    window_points: int | None
    vsg_px: float | None
    labels: tuple[str, ...]


# ------------------------------------------------------------------ geometry
def _on_segment(x, y, a, b) -> np.ndarray:
    (ax, ay), (bx, by) = a, b
    cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
    return (cross == 0) & (np.minimum(ax, bx) <= x) & (x <= np.maximum(ax, bx)) & \
        (np.minimum(ay, by) <= y) & (y <= np.maximum(ay, by))


def members(gauge, x, y) -> np.ndarray:
    """(P,) bool: the data points (x, y) inside the rectangle or polygon gauge under INSIDE_RULE."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if isinstance(gauge, RectGauge):
        return (gauge.x0 <= x) & (x <= gauge.x1) & (gauge.y0 <= y) & (y <= gauge.y1)
    verts = gauge.vertices
    edge, odd = np.zeros(x.shape, bool), np.zeros(x.shape, bool)
    for a, b in zip(verts, verts[1:] + verts[:1]):
        edge |= _on_segment(x, y, a, b)
        (ax, ay), (bx, by) = a, b
        if ay != by:
            crosses = (ay > y) != (by > y)
            with np.errstate(divide="ignore", invalid="ignore"):
                xc = ax + (y - ay) * (bx - ax) / (by - ay)
            odd ^= crosses & (x < xc)
    return edge | odd


def _scale(scale) -> tuple[float, float] | None:
    if scale is None:
        return None
    if hasattr(scale, "px_per_mm_x"):
        return float(scale.px_per_mm_x), float(scale.px_per_mm_y)
    sx, sy = (float(v) for v in scale)
    if not (sx > 0 and sy > 0 and math.isfinite(sx) and math.isfinite(sy)):
        raise ValueError(f"image scale: px/mm must be positive and finite, got ({sx}, {sy})")
    return sx, sy


def gauge_grid_mm(nx, ny, w_mm, h_mm, *, origin_mm, scale) -> tuple[RectGauge, ...]:
    """nx x ny rectangle gauges of w_mm x h_mm, row-major (row = y, down), the first one's top-left corner at
    origin_mm (mm from the image's pixel (0, 0), image axes), converted to px with the image scale (KR:1055)."""
    sc = _scale(scale)
    if sc is None:
        raise ValueError("gauge grid: a grid in mm needs the image scale (px/mm, settings.scale) and this run has "
                         "none; fix: give the image scale, or give the gauges in px (--rect)")
    for name, n in (("nx", nx), ("ny", ny)):
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError(f"gauge grid: {name} is a whole number of gauges >= 1, got {n!r}")
    w, h = float(w_mm), float(h_mm)
    if not (w > 0 and h > 0 and math.isfinite(w) and math.isfinite(h)):
        raise ValueError(f"gauge grid: the gauge size in mm must be positive, got {w_mm} x {h_mm}")
    ox, oy = _xy(origin_mm, "gauge grid origin (mm)")
    sx, sy = sc
    return tuple(RectGauge((ox + c * w) * sx, (oy + r * h) * sy, (ox + (c + 1) * w) * sx, (oy + (r + 1) * h) * sy)
                 for r in range(int(ny)) for c in range(int(nx)))


# ------------------------------------------------------------------ values
def _displacement_ok(result) -> np.ndarray:
    ok = (np.asarray(result.status) == Status.CONVERGED) & np.isfinite(result.u) & np.isfinite(result.v)
    if result.flags is not None:
        ok &= (np.asarray(result.flags) & int(STRAIN_EXCLUDED_FLAGS | Flag.SATURATED)) == 0
    return ok


def _marks(result, take) -> tuple[dict[str, int], ...]:
    """Per frame: each warning mark of the register -> the input points (`take`, (F, P) bool) that carry it."""
    if result.flags is None:
        return tuple({} for _ in range(np.shape(take)[0]))
    return tuple(flag_words.mark_counts(result.flags, take))


def _mark_label(gid: str, marks) -> str | None:
    """The one label of a marked gauge, or None: in how many frames, each mark with its largest point count."""
    hit = [m for m in marks if m]
    if not hit:
        return None
    most = {name: max(m.get(name, 0) for m in hit) for name in flag_words.warning_names()}
    names = ", ".join(f"{name} on up to {n} point{'s' * (n > 1)}" for name, n in most.items() if n)
    return (f"gauge {gid}: an input point carries a warning mark in {len(hit)} of {len(marks)} frames ({names}); "
            "the value is kept and carries the mark")


def _named(gauges) -> list[tuple[str, Any]]:
    if isinstance(gauges, Mapping):
        return [(str(k), g) for k, g in gauges.items()]
    count, out = {}, []
    for g in gauges:
        kind = {RectGauge: "rect", PolygonGauge: "poly", Extensometer: "ext"}.get(type(g))
        if kind is None:
            raise ValueError(f"not a gauge: {g!r}; give RectGauge, PolygonGauge or Extensometer objects")
        count[kind] = count.get(kind, 0) + 1
        out.append((f"{kind}-{count[kind]}", g))
    return out


def _area_value(gid, gauge, result, strain, ok, sc, rows, labels) -> AreaValue:
    take = members(gauge, result.x, result.y)[None] & ok
    counts = take.sum(axis=1)
    values = {c: np.array([np.mean(getattr(strain, c)[f][take[f]]) if counts[f] else np.nan
                           for f in range(take.shape[0])]) for c in COMPONENTS}
    if counts.min() != counts.max():
        labels.append(f"gauge {gid}: its valid point count varies over the frames ({counts.min()} to {counts.max()})")
    sigma, label, reason = (None, None, NO_POINT) if not counts.max() else gs.area_sigma(result, rows, take, counts)
    verts = gauge.vertices
    area = _area(verts)
    mm = None if sc is None else tuple((x / sc[0], y / sc[1]) for x, y in verts)
    return AreaValue(gid, "rectangle" if isinstance(gauge, RectGauge) else "polygon", tuple(verts), mm, area,
                     None if sc is None else area / (sc[0] * sc[1]), int(counts.max()), strain.vsg_px, values,
                     sigma, label, reason, _marks(result, take))


def _snap(result, ok_all, p) -> int:
    cand = np.flatnonzero(ok_all)
    if cand.size == 0:
        raise ValueError("extensometer: no data point is valid in every frame; fix: choose points in the "
                         "correlated region")
    d2 = (result.x[cand] - p[0]) ** 2 + (result.y[cand] - p[1]) ** 2
    return int(cand[np.argmin(d2)])


def _extensometer(gid, ext, result, sc) -> ExtensometerValue:
    ok_all = _displacement_ok(result).all(axis=0)
    i0, i1 = _snap(result, ok_all, ext.p0), _snap(result, ok_all, ext.p1)
    if i0 == i1:
        raise ValueError(f"extensometer {gid}: both points snap to the same data point "
                         f"({result.x[i0]:g}, {result.y[i0]:g}); fix: place the points further apart")
    lx, ly = result.x[i1] - result.x[i0], result.y[i1] - result.y[i0]
    dx, dy = lx + (result.u[:, i1] - result.u[:, i0]), ly + (result.v[:, i1] - result.v[:, i0])
    length = float(np.hypot(lx, ly))
    el_mm = len_mm = None
    if sc is not None:
        len_mm = float(np.hypot(lx / sc[0], ly / sc[1]))
        el_mm = np.hypot(dx / sc[0], dy / sc[1]) - len_mm
    sigma, label, reason = gs.propagate_form(result, extensometer_form(result, i0, i1), np.full(result.n_frames, i0))
    take = np.zeros(np.shape(result.u), bool)
    take[:, [i0, i1]] = True
    return ExtensometerValue(gid, ext.p0, ext.p1, (float(result.x[i0]), float(result.y[i0])),
                             (float(result.x[i1]), float(result.y[i1])), length, len_mm, np.hypot(dx, dy) - length,
                             el_mm, sigma, label, reason, _marks(result, take))


def gauge_values(result, field, gauges, settings, *, scale=None):
    """Mean strain and sigma over the valid points of each gauge (sigma through track A's
    linear_operator_sigma), with its region and the VSG of the underlying strain.

    result: the run's DisplacementResult; field: a `metrology.strain.StrainField` of it (or a `StrainInput`);
    gauges: a sequence of RectGauge, PolygonGauge and Extensometer (ids rect-1, poly-1, ext-1, ...) or a mapping
    id -> gauge; settings: the run's AnalysisSettings (B's operator reads them); scale: px/mm (a Scale or (x, y)),
    default settings.scale. Returns a GaugeResult."""
    strain = field if isinstance(field, StrainInput) else StrainInput.from_field(field)
    if np.shape(strain.exx) != np.shape(result.u):
        raise ValueError(f"the strain field has shape {np.shape(strain.exx)} and the result {np.shape(result.u)}: "
                         "they are not of one run; fix: give the strain of this result")
    sc = _scale(settings.scale if scale is None else scale)
    ok = _displacement_ok(result) & strain.ok
    for c in COMPONENTS:
        ok &= np.isfinite(getattr(strain, c))
    named, labels = _named(gauges), [f"gauge membership: {INSIDE_RULE}"]
    if any(not isinstance(g, Extensometer) for _, g in named):   # an area gauge reports strain (lead ruling 25 (l))
        from kdic.metrology.vsg import check_equal_scales  # noqa: PLC0415
        check_equal_scales(sc)
    rows = None
    out = []
    for gid, g in named:
        if isinstance(g, Extensometer):
            out.append(_extensometer(gid, g, result, sc))
        elif not isinstance(g, (RectGauge, PolygonGauge)):
            raise ValueError(f"gauge {gid}: not a gauge ({g!r})")
        else:
            if rows is None:
                rows = gs.sigma_context(result, settings, strain)
            out.append(_area_value(gid, g, result, strain, ok, sc, rows, labels))
        said = _mark_label(gid, out[-1].marks)
        if said is not None:
            labels.append(said)
    if not out:
        raise ValueError("no gauge given; fix: give at least one rectangle, polygon, extensometer or gauge grid")
    return GaugeResult(tuple(out), sc, strain.method, strain.measure, strain.window_points, strain.vsg_px,
                       tuple(labels))
