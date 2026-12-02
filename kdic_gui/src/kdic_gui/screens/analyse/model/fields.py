# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""What the results view shows of a run (data-model §8; FR-020, FR-022, FR-023). No engine maths: values are read
from the engine's result, strain and noise floor as they are.

A failed point is never a value: every quantity holds NaN there and the probe gives the reason in words. Strain
views name the measure, the method and the VSG. Each uncertainty says whether it is predicted or measured.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from kdic_gui.screens.analyse.model.units import Units

LIMITATION = "Cracks and sudden jumps are not detected in this release: such a region shows smooth or failed points."
PREDICTED = "predicted; random part only; bias not included"
NOT_MEASURED = "noise floor: not measured (no static images)"
MEASURE_NAMES = {"small": "small (engineering) strain", "green_lagrange": "Green-Lagrange strain",
                 "almansi": "Almansi strain", "hencky": "Hencky (logarithmic) strain", "gradient": "displacement gradient"}
# K-DIC reports the tensor shear (kdic/conventions.py, its convention block's "shear": "tensor"): exy is half the
# engineering shear gamma_xy. The GUI shows the engine's exy as it is (times the unit's factor), and in % or µε names
# it so (GAUGE item 7). The GUI imports kdic only in backend.py, so a test checks ENGINE_SHEAR against kdic's block.
ENGINE_SHEAR = "tensor"
SHEAR_NAME = "exy (tensor shear = engineering gamma_xy / 2)"
STRAINS = ("exx", "eyy", "exy")


@dataclass(frozen=True)
class Quantity:
    key: str
    title: str                           # in the engine's own unit
    unit: str                            # the engine's own unit
    axis: str | None = None              # the image axis whose scale converts a length: x (u, sigma_u), y (v, sigma_v)
    kind: str = "plain"                  # length | strain | plain | code (what a display unit may convert, P4)
    name: str = ""                       # the title without its unit


def _q(key: str, name: str, unit: str, kind: str, axis: str | None = None) -> Quantity:
    return Quantity(key, f"{name} [{unit}]", unit, axis, kind, name)


class Fields:
    def __init__(self, result, *, strain=None, floor=None, scale, status_text: Callable[[int], str]) -> None:
        self.result, self.strain, self.floor, self.scale = result, strain, floor, scale
        self._status_text = status_text
        self._failed = ~np.asarray(result.valid, dtype=bool)

    # ---------------------------------------------------------------- what can be shown
    def quantities(self) -> list[Quantity]:
        out = [_q("u", "u", "px", "length", "x"), _q("v", "v", "px", "length", "y")]
        if self.strain is not None:
            out += [_q(k, k, "1", "strain") for k in ("exx", "eyy", "exy")]
        out.append(Quantity("status", "status [code; failed points marked]", "code", None, "code", "status"))
        out.append(_q("zncc", "ZNCC", "1", "plain"))
        for k, axis in (("sigma_u", "x"), ("sigma_v", "y")):
            if getattr(self.result, k, None) is not None:
                out.append(_q(k, f"{k} (predicted)", "px", "length", axis))
        return out

    def quantity(self, key: str) -> Quantity:
        return next(q for q in self.quantities() if q.key == key)

    def title(self, key: str, units: Units) -> str:
        q = self.quantity(key)
        if q.kind not in ("length", "strain"):
            return q.title
        name = SHEAR_NAME if key == "exy" and units.strain != "1" else q.name
        return f"{name} [{units.unit(q.kind, q.unit)}]"

    def factor(self, key: str, units: Units) -> float:
        q = self.quantity(key)
        return units.factor(q.kind, q.axis, self.scale)

    def shown(self, key: str, k: int, units: Units) -> np.ndarray:
        """The engine's values of frame k in the display units (a factor only; NaN stays NaN)."""
        return self.values(key, k) * self.factor(key, units)

    @property
    def n_frames(self) -> int:
        return int(self.result.n_frames)

    def frame_label(self, k: int) -> str:
        images = self.result.images
        idx = int(self.result.frame_index[k])
        ref = int(self.result.pair_ref_index[k])
        return f"{Path(images[idx]).name} (against reference {Path(images[ref]).name})"

    @property
    def x(self) -> np.ndarray:
        return np.asarray(self.result.x)

    @property
    def y(self) -> np.ndarray:
        return np.asarray(self.result.y)

    def failed(self, k: int) -> np.ndarray:
        return self._failed[k]

    def no_converged(self) -> bool:
        return bool(self._failed.all())

    def values(self, key: str, k: int) -> np.ndarray:
        if key == "status":
            return np.asarray(self.result.status[k], dtype=np.float64)
        source = self.strain if key in ("exx", "eyy", "exy") else self.result
        arr = np.array(getattr(source, key)[k], dtype=np.float64)
        arr[self.failed(k)] = np.nan          # never a value at a failed point, whatever the source holds
        return arr

    def strain_flags(self, key: str, k: int) -> np.ndarray | None:
        """The strain value's own flags (the engine's Strain.flags) of frame k when `key` is a strain quantity, 0
        where no strain value is shown; None for any other quantity or a strain without flags (T9-PLSREAD)."""
        flags = getattr(self.strain, "flags", None) if key in STRAINS else None
        if flags is None:
            return None
        return np.where(np.isfinite(self.values(key, k)), np.asarray(flags[k]).astype(np.uint16), np.uint16(0))

    def reason(self, k: int, i: int) -> str:
        code = int(self.result.status[k][i])
        return "converged" if code == 0 else f"failed: {self._status_text(code)}"

    # ---------------------------------------------------------------- probe and captions
    def nearest(self, x: float, y: float) -> int:
        return int(np.argmin((self.x - x) ** 2 + (self.y - y) ** 2))

    def _value_text(self, q: Quantity, v: float, units: Units) -> str:
        if np.isnan(v):
            return "no value (failed point)"
        if q.kind == "length" and units.length == "px":
            return f"{v:.5f} px" + (f" ({v / self.scale.px_per_mm(q.axis):.6f} mm)" if self.scale.given else "")
        if q.kind == "length":
            return f"{v * self.factor(q.key, units):.6g} {units.length} ({v:.5f} px)"
        if q.kind == "strain" and units.strain != "1":
            return f"{v * self.factor(q.key, units):.6g} {units.strain}"
        return f"{v:.6g}"

    def _position_text(self, px: float, py: float, units: Units) -> str:
        if units.length == "px":
            return f"x {self.scale.length_text(px, 'x')}, y {self.scale.length_text(py, 'y')}"
        fx, fy = (units.factor("length", a, self.scale) for a in ("x", "y"))
        return f"x {px * fx:.6g} {units.length} ({px:.1f} px), y {py * fy:.6g} {units.length} ({py:.1f} px)"

    def probe(self, k: int, x: float, y: float, units: Units = Units()) -> dict:
        i = self.nearest(x, y)
        values = {self.title(q.key, units): self._value_text(q, self.values(q.key, k)[i], units)
                  for q in self.quantities() if q.key != "status"}
        position = self._position_text(float(self.x[i]), float(self.y[i]), units)
        return {"index": i, "position": position, "status": self.reason(k, i), "values": values}

    def strain_caption(self) -> str:
        if self.strain is None:
            return "Strain: not computed in this run (choose a strain method under row A9)."
        s = self.strain
        vsg = " x ".join(f"{v:g}" for v in s.vsg_px)
        window = f", window {s.window_points} points" if s.window_points else ""
        return (f"Strain: {MEASURE_NAMES.get(s.measure, s.measure)} ({s.measure}); method GPG {s.gpg_method}{window}; "
                f"VSG {vsg} px.")

    def _floor_text(self, values, units: Units) -> str:
        """A floor's components: a displacement in the shown length unit with px beside it (px alone when px is
        shown), any other component as the engine gives it."""
        parts = []
        for k, v in (values or {}).items():
            axis = {"u_px": "x", "v_px": "y"}.get(k)
            if axis is None or units.length == "px":
                parts.append(f"{k} {v:.5f}")
            else:
                shown = v * units.factor("length", axis, self.scale)
                parts.append(f"{k[0]} {shown:.6f} {units.length} ({v:.5f} px)")
        return ", ".join(parts)

    def uncertainty_caption(self, units: Units = Units()) -> str:
        parts = [f"sigma_u, sigma_v: predicted per point ({PREDICTED})."]
        floor = self.floor
        if floor is None or floor.status != "measured":
            parts.append(NOT_MEASURED if floor is None else f"noise floor: {floor.status}")
            return self._with_floor_labels(parts)
        parts.append(f"Noise floor measured from {floor.n_static} static images with this run's settings: "
                     f"spatial {self._floor_text(floor.spatial, units)}.")
        if floor.temporal:
            parts.append(f"temporal {self._floor_text(floor.temporal, units)}.")
        else:
            parts.append("temporal: not measured (it needs at least two static images besides the reference).")
        return self._with_floor_labels(parts)

    def _with_floor_labels(self, parts: list[str]) -> str:
        """Every label of the noise floor's report, in the engine's words (lead ruling 112 (a)); one the caption
        already says is not repeated."""
        said = " ".join(parts)
        labels = [lab for lab in getattr(getattr(self.floor, "report", None), "labels", None) or ()
                  if lab not in said]
        if labels:
            parts.append("Noise floor labels: " + "; ".join(labels) + ".")
        return " ".join(parts)


def strain_marked(own: np.ndarray, register, chosen: str | None = None) -> np.ndarray:
    """Bool per point: a strain value whose own flags carry a warning mark of the engine's register (`chosen`: that
    mark only; None: any). An information bit (REDUCED_WINDOW) is never drawn as a mark (T9-PLSREAD; D-167e)."""
    bits = sum(1 << i for i in range(16) if (names := register.warning_names_of(1 << i)) and chosen in (None, *names))
    return (np.asarray(own).astype(np.int64) & bits) != 0


def strain_words(own: np.ndarray | None, i: int, register) -> str:
    """The probe's words for the own flags of point i's strain value, by class in the register's words; "" when it
    has none (T9-PLSREAD)."""
    value = 0 if own is None else int(own[i])
    warn, info = register.warning_names_of(value), register.information_names_of(value)
    parts = ([f"a warning mark: {', '.join(map(register.label, warn))}"] if warn else []) + \
        ([f"information, not a warning: {', '.join(map(register.label, info))}"] if info else [])
    return f"; its strain value: {'; '.join(parts)}" if parts else ""


def valid_points(result) -> list[tuple[str, int, int]]:
    """(image name, valid points, points) of every analysed image of a run, in the run's order (lead ruling 61 (b))."""
    valid = np.asarray(result.valid, dtype=bool)
    return [(Path(str(result.images[int(result.frame_index[k])])).name, int(valid[k].sum()), int(valid.shape[1]))
            for k in range(valid.shape[0])]


def valid_points_text(rows: list[tuple[str, int, int]]) -> str:
    def pct(k: int, n: int) -> str:          # never "100" or "0" unless every point or none is valid
        return "100" if n and k == n else "0" if k == 0 else f"{100.0 * k / n:.1f}"
    parts = [f"{name}: {pct(k, n)} % ({k} of {n})" for name, k, n in rows]
    return "Valid points per image: " + "; ".join(parts) + "."


def empty_images(rows: list[tuple[str, int, int]]) -> list[str]:
    return [name for name, k, _n in rows if k == 0]


@dataclass(frozen=True)
class LineCut:
    index: np.ndarray        # the result's points the line crosses, in order along it
    distance: np.ndarray     # from the line's start, along it, in distance_unit
    values: np.ndarray       # the result's own values there (in value_unit); NaN (a gap) at a failed point
    distance_unit: str = "px"
    value_unit: str = ""


def line_cut(fields: Fields, key: str, k: int, p0, p1, half_width: float | None = None,
             units: Units = Units()) -> LineCut:
    """The points within half a step of the segment p0-p1 (no interpolation: the result's values as they are).
    The points are picked in px; the distance and the values are then given in `units` (P4), the distance with
    each component of the line's direction converted by its own axis's scale."""
    x0, y0 = map(float, p0)
    dx, dy = float(p1[0]) - x0, float(p1[1]) - y0
    length = float(np.hypot(dx, dy))
    if length == 0:
        raise ValueError("a line cut needs two distinct points")
    ux, uy = dx / length, dy / length
    rx, ry = fields.x - x0, fields.y - y0
    along, across = rx * ux + ry * uy, np.abs(-rx * uy + ry * ux)
    if half_width is None:
        spacing = np.diff(np.unique(fields.x))
        half_width = float(spacing.min()) / 2 if spacing.size else 0.5
    pick = np.flatnonzero((across <= half_width + 1e-9) & (along >= 0) & (along <= length))
    order = pick[np.argsort(along[pick], kind="stable")]
    q = fields.quantity(key)
    return LineCut(order, along[order] * units.along(ux, uy, fields.scale), fields.shown(key, k, units)[order],
                   units.length, units.unit(q.kind, q.unit))
