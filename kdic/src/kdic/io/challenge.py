"""DIC Challenge writers: the 2.0 line-cut CSV and the 1.0 5-px grid (plan S7b track W, W1; KR-061 (a), (b)).

* ``write_challenge2(path, result, *, frame, columns, header)``: the 2.0 line cut of ``frame`` (R22:491-507): header
  rows (the release identity, KR-201, in one cell, its items "key=value" joined by "; ", so that no header row is
  wider than the format's three columns, which the participant reader would read as empty data columns, lead ruling
  112 (b)(1); settings_id, result_digest; each ``header`` item, its ``Subset`` row last), then
  the row ``Pixel,noise floor,deformed`` and one row per column of the whole image row 0..W-1 (lead ruling 105
  (c)(1): the participant reader infers the index base from the range alone, so a body starting at the first solved
  column reads every column 1 px off), NaN where K-DIC holds no value; W is the result's ``blocks["grid"]["shape"]``
  (h, w), else the row up to the last point's column. Values written exactly (the shortest
  round-trip decimal): the 1-px column index (base 0: x is the
  column), the noise-floor value from ``columns["floor_frame"]`` (NaN with a header row "noise floor,no floor frame"
  when None; STAGE_B_SEAMS J13) and the deformed value. ``columns["quantity"]`` is "v" (px) or "dv_dy" ([-], the
  subset shape function's dV/dY).
* ``write_challenge1(path, result, *, grid, frame, strain=None)``: the 1.0 file the official evaluator reads (ASCII,
  LF, tab-delimited, the one header line ``x y u v Exx Eyy Exy``, x slowest, every node of the 5-px ``grid``,
  unsolved nodes the literal ``NaN``, 9 significant digits, strain in [-]); its release identity, result_digest,
  settings_id and the file's sha256 go into the sidecar ``<file>.release.json``, never into the grid file (KR-201).
* ``read_challenge1(path)``: the arrays of such a file.
Every frame argument (``frame``, ``columns["floor_frame"]``) is an image number 1..F, the result's row frame - 1 (the
refresults/2 convention: ``images[0]`` is the reference; lead ruling 51 1.2 (f), 1.6 (b)); any other value is refused.
Values are written for CONVERGED points only; every other status is NaN. A file is never rewritten.
Provenance: written from plans/S7B_TRACKS.md track W (W1), KDIC_REQUIREMENTS.md KR-061 and KR-201, R22:491-507 and
validation/nversion/ORACLE_API_CARD.md sections 2.3, 2.5 and 5.1 (the formats the readers expect); no third-party code.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

import numpy as np

from kdic.status import Status

if TYPE_CHECKING:
    from kdic.result import DisplacementResult, StrainResult

STATE = "built"
STUBS = ()
DICC1_HEADER = ("x", "y", "u", "v", "Exx", "Eyy", "Exy")
QUANTITIES = {"v": "v", "dv_dy": "sf_dvdy"}               # 2.0 columns: displacement (px) or dV/dY ([-])
SIDECAR_SCHEMA = "kdic-challenge1-release/1"


@dataclass(frozen=True)
class GridSpec:
    """A DIC Challenge 1.0 output grid: x0..x1 and y0..y1 inclusive in px, every `step` px."""

    x0: int
    x1: int
    y0: int
    y1: int
    step: int

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        return (np.arange(self.x0, self.x1 + 1, self.step, dtype=float),
                np.arange(self.y0, self.y1 + 1, self.step, dtype=float))


DICC1_GRIDS = {"sample14": GridSpec(0, 2045, 0, 585, 5), "sample15": GridSpec(0, 1995, 0, 995, 5)}   # KR-061


def _new(path) -> Path:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; results are never rewritten (KR-061)")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _num(value: float, digits: int | None = 9) -> str:
    """The literal NaN, or the value with 9 significant digits (the 1.0 format), or exactly (digits None)."""
    if not np.isfinite(value):
        return "NaN"
    return repr(float(value)) if digits is None else format(float(value), f".{digits}g")


def _row(result: DisplacementResult, frame, writer: str, name: str = "frame") -> int:
    """The result's row of image number `frame` (1..F): frame - 1; anything else refused (lead ruling 51 1.6 (b))."""
    n_f = result.n_frames
    if isinstance(frame, bool) or int(frame) != frame or not 1 <= int(frame) <= n_f:
        raise ValueError(f"{writer}: {name} {frame} is not an image number of the result (1..{n_f}; the result's row "
                         f"is frame - 1, image 0 is the reference); fix: give an image number 1..{n_f}")
    return int(frame) - 1


def _values(result: DisplacementResult, attr: str, row: int) -> np.ndarray:
    a = getattr(result, attr)
    if a is None:
        raise ValueError(f"the result has no {attr} array")
    return np.where(result.status[row] == Status.CONVERGED, a[row], np.nan)


def _ids(result: DisplacementResult) -> tuple[str | None, str | None]:
    blocks = result.blocks or {}
    return (blocks.get("settings") or {}).get("settings_id"), blocks.get("result_digest")


def _row_width(result: DisplacementResult, x: np.ndarray) -> int:
    """The image width W of the line cut: the result's grid block shape (h, w), else the row up to its last column."""
    shape = ((result.blocks or {}).get("grid") or {}).get("shape")
    width = int(x[-1]) + 1 if shape is None else int(shape[1])
    if x[0] < 0 or x[-1] > width - 1:
        raise ValueError(f"challenge2: the line cut's columns {int(x[0])}..{int(x[-1])} lie outside the image row "
                         f"0..{width - 1} (the 2.0 file is the whole row, KR-061 (a)); fix: export the run's own "
                         "result, whose grid block holds its image shape")
    return width


def write_challenge2(path, result: DisplacementResult, *, frame: int, columns: Mapping, header: Mapping) -> Path:
    """The DIC Challenge 2.0 line-cut CSV of `frame` (KR-061 (a); module docstring)."""
    quantity, floor = columns.get("quantity"), columns.get("floor_frame")
    if quantity not in QUANTITIES:
        raise ValueError(f"challenge2: quantity {quantity!r} is not one of {sorted(QUANTITIES)}")
    row = _row(result, frame, "challenge2")
    floor_row = None if floor is None else _row(result, floor, "challenge2", "floor_frame")
    x = np.asarray(result.x)
    if np.unique(result.y).size != 1 or not np.array_equal(x, np.arange(x[0], x[0] + x.size)) or x[0] != int(x[0]):
        raise ValueError("challenge2: the result is not a 1 px line cut on one image row (integer columns, 1 px "
                         "apart); fix: run k-dic analyse --line ROW")
    width = _row_width(result, x)
    from kdic.release import release_identity  # noqa: PLC0415
    sid, digest = _ids(result)
    rows = [["K-DIC", "DIC Challenge 2.0 line cut", f"row {float(result.y[0]):g}"],
            ["release", "; ".join(f"{k}={v}" for k, v in release_identity().items())],   # one cell (112 (b)(1))
            ["settings_id", str(sid)], ["result_digest", str(digest)], ["quantity", quantity]]
    if floor is None:
        rows.append(["noise floor", "no floor frame"])
    items = dict(header)
    subset = items.pop("Subset", None)
    rows += [[str(k), str(v)] for k, v in items.items()]
    if subset is not None:
        rows.append(["Subset", str(subset), str(subset)])         # the length parameter, just above Pixel
    rows.append(["Pixel", "noise floor", "deformed"])
    attr = QUANTITIES[quantity]
    cols = x.astype(int)
    noise, deformed = np.full(width, np.nan), np.full(width, np.nan)
    if floor_row is not None:
        noise[cols] = _values(result, attr, floor_row)
    deformed[cols] = _values(result, attr, row)
    rows += [[str(xi), _num(n, None), _num(d, None)] for xi, n, d in zip(range(width), noise, deformed)]
    path = _new(path)
    path.write_text("".join(",".join(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    return path


def write_challenge1(path, result: DisplacementResult, *, grid: GridSpec, frame: int,
                     strain: StrainResult | None = None) -> Path:
    """The DIC Challenge 1.0 file on the 5-px `grid`, NaN-padded, with its release sidecar (KR-061 (b); KR-201)."""
    row = _row(result, frame, "challenge1")
    path = Path(path)
    side = path.with_name(path.name + ".release.json")
    if side.exists():
        raise FileExistsError(f"{side} exists; results are never rewritten (KR-061)")
    xs, ys = grid.axes()
    ix, iy = (result.x - grid.x0) / grid.step, (result.y - grid.y0) / grid.step
    on = (ix == np.round(ix)) & (iy == np.round(iy)) & (ix >= 0) & (iy >= 0) & (ix < xs.size) & (iy < ys.size)
    if not on.all():
        raise ValueError(f"challenge1: {int((~on).sum())} result points are off the 5 px grid {grid}; fix: run "
                         "k-dic analyse --step 5 on the grid's origin")
    node = ix.astype(int) * ys.size + iy.astype(int)              # x slowest
    cols = {"u": _values(result, "u", row), "v": _values(result, "v", row)}
    for name, attr in (("Exx", "exx"), ("Eyy", "eyy"), ("Exy", "exy")):
        cols[name] = (np.full(result.x.size, np.nan) if strain is None
                      else np.where(result.status[row] == Status.CONVERGED, getattr(strain, attr)[row], np.nan))
    table = np.full((xs.size * ys.size, len(DICC1_HEADER)), np.nan)
    table[:, 0], table[:, 1] = np.repeat(xs, ys.size), np.tile(ys, xs.size)
    for k, name in enumerate(DICC1_HEADER[2:], start=2):
        table[node, k] = cols[name]
    text = "\t".join(DICC1_HEADER) + "\n" + "".join("\t".join(_num(v) for v in row) + "\n" for row in table)
    path = _new(path)
    path.write_bytes(text.encode("utf-8"))
    from kdic.release import release_identity  # noqa: PLC0415
    sid, digest = _ids(result)
    doc = {"schema": SIDECAR_SCHEMA, "file": path.name, "file_sha256": hashlib.sha256(text.encode()).hexdigest(),
           "release": release_identity(), "settings_id": sid, "result_digest": digest, "frame": int(frame),
           "grid": {"x0": grid.x0, "x1": grid.x1, "y0": grid.y0, "y1": grid.y1, "step": grid.step},
           "strain_unit": "1", "strain": None if strain is None else {"measure": strain.measure,
                                                                    "gpg_method": strain.gpg_method}}
    side.write_text(json.dumps(doc, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n")
    return path


def read_challenge1(path) -> dict:
    """{x, y, u, v, Exx, Eyy, Exy} as float64 arrays from a file written by `write_challenge1`."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines or tuple(lines[0].split("\t")) != DICC1_HEADER:
        raise ValueError(f"{path}: not a DIC Challenge 1.0 file of K-DIC's writer (header {DICC1_HEADER})")
    data = np.array([[float(v) for v in line.split("\t")] for line in lines[1:]], dtype=np.float64)
    data = data.reshape(-1, len(DICC1_HEADER))
    return {name: data[:, k].copy() for k, name in enumerate(DICC1_HEADER)}
