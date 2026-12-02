"""A figure request and its checks, all before any file is written (spec 004 FR-004-FR-006, FR-014, FR-020, FR-024,
FR-044; contract §2, §9).

Provenance: written by the lane FIG builder from spec 004 and contract §2 and §9; no third-party code. Three groups of
checks, each returning every refusal it finds: the options alone, the options against the run (frames, quantities,
scale, lines) and the output folder. `make_figures` raises them together (FR-005).
"""
from __future__ import annotations

import dataclasses
import math
import numbers
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from kdic.figures.refusals import AUTO, QUANTITIES, SETS, UNITS, Refusal, refusal

CUT_EPS_PX = 1e-9               # the Analyse screen's rounding allowance (kdic_gui model/fields.py:154; SFIG id)
LIMIT_QUANTITIES = ("u", "v", "sigma_u", "sigma_v", "exx", "eyy", "exy")
STRAIN = ("exx", "eyy", "exy")
MAX_LIMIT = np.finfo(float).max / 2  # the largest colour limit whose range, twice it, is a finite float


@dataclass(frozen=True)
class FigureRequest:
    run_dir: Path
    out: Path | None
    frames: Any                  # None (the last), "all" or a tuple of image indices
    quantities: tuple[str, ...] | None
    cuts: tuple[tuple[tuple[float, float], tuple[float, float]], ...] | None
    floor_run: Path | None
    units: str
    limits: dict[str, float] | None
    figure_set: str

    @classmethod
    def make(cls, run_dir, out=None, *, frames=None, quantities=None, cuts=None, floor_run=None, units=AUTO,
             limits=None, figure_set="all") -> FigureRequest:
        fr = frames if frames is None or isinstance(frames, str) else _tuple(frames)
        qs = None if quantities is None else tuple(str(q) for q in quantities)
        cs = None if cuts is None else tuple(_line(c) for c in cuts)
        lim = None if limits is None else {str(k): _real(v) for k, v in dict(limits).items()}
        return cls(Path(run_dir), None if out is None else Path(out), fr, qs, cs,
                   None if floor_run is None else Path(floor_run), str(units), lim, str(figure_set))

    def to_dict(self) -> dict:
        frames = self.frames if self.frames is None or isinstance(self.frames, str) else list(self.frames)
        return {"frames": frames, "quantities": None if self.quantities is None else list(self.quantities),
                "cuts": None if self.cuts is None else [[list(p) for p in c] for c in self.cuts], "units": self.units,
                "limits": self.limits, "figure_set": self.figure_set, "floor_run": self.floor_run is not None}


def _tuple(frames) -> Any:
    """The frames as a tuple; a numpy integer as a plain int, so caption.json can hold it (ruling 84 (b))."""
    try:
        frames = tuple(frames)
    except TypeError:
        frames = (frames,)
    return tuple(int(f) if isinstance(f, np.integer) else f for f in frames)


def _real(value) -> Any:
    """A real number (numpy's too, FIG-A8) as a Python float; anything else, or a number too large for a float
    (ruling 84 (b)), as given, for option_refusals."""
    if not isinstance(value, numbers.Real) or isinstance(value, bool):
        return value
    try:
        return float(value)
    except OverflowError:
        return value


def _limit_cause(q: str, value) -> str | None:
    """Why `value` is not a colour limit for q, or None when it is one. Twice the limit, the span -L to L of a signed
    map and the sum the colour bar takes of its ends, must be a finite float too (ruling 87 (b), FR-005)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):   # every other real is a float by now
        return f"the limit for {q} must be finite and above 0"
    try:
        ok = math.isfinite(value) and value > 0
    except OverflowError:
        return f"the limit for {q} is too large for a float; it must be finite and above 0"
    if ok and not math.isfinite(2.0 * value):
        return (f"the limit for {q} is too large: the colour range it implies (twice the limit) is not a finite float; "
                f"it must be finite, above 0 and at most {MAX_LIMIT:.4g}")
    return None if ok else f"the limit for {q} must be finite and above 0"


def _line(c) -> tuple[tuple[float, float], tuple[float, float]]:
    try:
        (x0, y0), (x1, y1) = c
        return (float(x0), float(y0)), (float(x1), float(y1))
    except (TypeError, ValueError):
        return (math.nan, math.nan), (math.nan, math.nan)


def line_text(c) -> str:
    (x0, y0), (x1, y1) = c
    return f"the line ({x0:g}, {y0:g})-({x1:g}, {y1:g})"


def option_refusals(req: FigureRequest) -> list[Refusal]:
    out = []
    if req.units not in UNITS and req.units != AUTO:
        out.append(refusal("figures unit", f"unknown unit {req.units!r} (px or mm)", subject="units"))
    if req.figure_set not in SETS:
        out.append(refusal("figures set", f"unknown set {req.figure_set!r}", subject="figure_set"))
    for q in req.quantities or ():
        if q not in QUANTITIES:
            out.append(refusal("figures quantity", f"unknown quantity {q!r}", subject=q))
    if req.quantities and "floor" in req.quantities and req.floor_run is None:
        out.append(refusal("figures quantity", "floor is asked for without a floor run (--floor)", subject="floor"))
    for q, value in (req.limits or {}).items():
        if q not in LIMIT_QUANTITIES:
            out.append(refusal("figures quantity", f"no colour limit applies to {q!r}", subject=q))
        elif (cause := _limit_cause(q, value)) is not None:
            out.append(refusal("figures limit", cause, subject=q))
    for c in req.cuts or ():
        (x0, y0), (x1, y1) = c
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or (x0, y0) == (x1, y1):
            out.append(refusal("figures cut", f"{line_text(c)} needs two distinct end points in px",
                               subject=line_text(c)))
    if req.frames is not None and req.frames != "all":
        if isinstance(req.frames, str) or not req.frames:
            out.append(refusal("figures frame", f"frames must be all or image indices, got {req.frames!r}",
                               subject="frames"))
        else:
            for f in req.frames:
                if isinstance(f, bool) or not isinstance(f, (int, np.integer)) or f < 1:
                    out.append(refusal("figures frame", f"frame {f} is not an image index of 1 or more (0 is the "
                                       "reference)", subject=f"frame {f}"))
    return out


def available(run) -> tuple[str, ...]:
    """The quantities this run holds (FR-006): sigma only with sigma arrays, strain only when row A9 asks for it,
    the summary figure only for a lattice or band run (ruling 84 (b))."""
    out = ["u", "v", "status"]
    if "sigma_u" in run.arrays:
        out += ["sigma_u", "sigma_v"]
    if run.effective.qoi.has_strain:
        out += list(STRAIN)
    return tuple(out + ["cuts", "floor"] + ([] if run.effective.points.kind == "line" else ["summary"]))


def _not_in_run(q: str, run) -> str:
    if q in STRAIN:
        return f"{q} is not in this run (strain not computed, GPG row A9: displacement)"
    return f"{q} is not in this run"


def _factors(scale) -> tuple[float, float] | None:
    return None if scale is None else (scale.px_per_mm_x, scale.px_per_mm_y)


def resolve_units(req: FigureRequest, run, floor) -> FigureRequest:
    """The request with the unit "auto" replaced by the one that is drawn (RQ6, D-166c): mm when the run has an
    image scale (and its floor run, if any, has the same one), else px. An explicit px or mm is left as asked, so
    the figure's document always records a unit, never "auto"."""
    if req.units != AUTO:
        return req
    mm = run.scale is not None and (floor is None or _factors(floor.scale) == _factors(run.scale))
    return dataclasses.replace(req, units="mm" if mm else "px")


def run_refusals(req: FigureRequest, run, floor) -> list[Refusal]:
    out = []
    frames = [int(i) for i in run.view.frame_index.tolist()]
    if isinstance(req.frames, tuple):
        for f in req.frames:
            if isinstance(f, (int, np.integer)) and not isinstance(f, bool) and f >= 1 and f not in frames:
                out.append(refusal("figures frame", f"frame {f} does not exist (frames {min(frames)} to "
                                   f"{max(frames)})", subject=f"frame {f}"))
    have = available(run)
    asked = list(req.quantities or ()) + [q for q in (req.limits or {}) if q in LIMIT_QUANTITIES]
    for q in dict.fromkeys(asked):
        if q == "summary" and run.effective.points.kind == "line":                 # FIG-A5, its own rule
            out.append(refusal("figures summary", "the summary figure needs a lattice or band run, not a line",
                               subject="summary"))
        elif q in QUANTITIES and q not in have:
            out.append(refusal("figures quantity", _not_in_run(q, run), subject=q))
    if req.units == "mm" and run.scale is None:
        out.append(refusal("figures unit", "mm needs an image scale; this run has none", subject="units"))
    elif req.units == "mm" and floor is not None and _factors(floor.scale) != _factors(run.scale):     # FIG-A2
        has = "none" if floor.scale is None else "another one"
        out.append(refusal("figures unit", f"mm with a floor run needs the run's image scale in the floor run too; "
                           f"the floor run has {has}", subject="units",
                           fix="Use px, or analyse the static images with the run's scale."))
    h, w = run.image_shape
    x, y = run.view.x, run.view.y
    from kdic.figures.cuts import half_step, line_cut  # noqa: PLC0415
    for c in req.cuts or ():
        (x0, y0), (x1, y1) = c
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or (x0, y0) == (x1, y1):
            continue
        if min(x0, x1) < -0.5 or max(x0, x1) > w - 0.5 or min(y0, y1) < -0.5 or max(y0, y1) > h - 0.5:
            out.append(refusal("figures cut", f"{line_text(c)} leaves the image ({w} x {h} px)",
                               subject=line_text(c)))
            continue
        half = half_step(run.effective.points, c)[0] + CUT_EPS_PX
        if line_cut(x, y, np.zeros_like(x), (x0, y0), (x1, y1), half).index.size == 0:
            out.append(refusal("figures cut", f"{line_text(c)} crosses no point", subject=line_text(c)))
    return out


def name_refusals(run, floor) -> list[Refusal]:
    """FR-033, D-53b: the names a figure prints (the run folder's and the floor run folder's in the notes and the
    index, the images' in the notes and caption.json) are checked before anything is written, with the pattern
    `save.refuse_private` applies to every text after drawing (review round 1, W3)."""
    from kdic.figures.save import private_matches  # noqa: PLC0415
    out = []
    for data, which in ((run, "run"), (floor, "floor run")):
        if data is None:
            continue
        tags = private_matches(data.name)
        if tags:
            out.append(refusal("figures private name", f"the {which} folder's name {data.name} holds {tags[0]!r}, "
                               "which looks like a session folder tag or a path; every figure prints it",
                               subject=data.name, fix=f"Copy the {which} folder under a name without it."))
        bad = [e.name for e in data.entries if private_matches(e.name)]
        if bad:
            more = f" and {len(bad) - 1} more" if len(bad) > 1 else ""
            out.append(refusal("figures private name", f"image {bad[0]}{more} of the {which} holds "
                               f"{private_matches(bad[0])[0]!r}, which looks like a session folder tag or a path; "
                               "the figures print image names", subject=bad[0],
                               fix=f"Rename the images without it, analyse them again and use that {which}."))
    return out


def out_refusals(out: Path, run_dir: Path, floor_dir: Path | None, image_dirs) -> list[Refusal]:
    out = Path(out).resolve()
    name = out.name
    bad = lambda cause: [refusal("figures output folder", cause, subject=name)]  # noqa: E731
    run = Path(run_dir).resolve()
    if out == run or out.is_relative_to(run):
        return bad(f"{name} lies inside the run folder")
    if floor_dir is not None:
        floor = Path(floor_dir).resolve()
        if out == floor or out.is_relative_to(floor):
            return bad(f"{name} lies inside the floor run")
    for d in image_dirs:
        d = Path(d).resolve()
        if out == d or out.is_relative_to(d):
            return bad(f"{name} lies in an image folder")
    if out.is_dir() and any(out.iterdir()):
        return bad(f"{name} is not empty (figures were made before)")
    return []
