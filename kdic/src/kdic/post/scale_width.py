"""The image scale from a known width, or from a stated px per mm, with its source in words (RQ6 (d); D-166c,
D-166d; KR-103).

Provenance: written by the TRAIN8 RQ6 builder from D-166c ("in results i want not as px but as mm for
displacement"), D-166d (the 11 Nov 2026 records take their scale from the nominal specimen width: dog-bone neck
6 mm, plates 20 mm) and KR-103 (s_x and s_y in px/mm, each with an uncertainty and its source); plain arithmetic, no
oracle or third-party code.

Known width. The specimen's width W (mm) is measured in the reference image as two edge positions per row (px,
along the axis the width runs along); n rows give n widths w_k = |b_k - a_k| and the scale s = mean(w) / W px/mm.
One width gives one number, so the same scale is stored for x and y (square pixels are assumed, and said so).
Uncertainty, a standard uncertainty in px/mm, built only from what is known:
- rows: with n >= 2 the standard error of the mean width, sd(w) / sqrt(n);
- edges: `edge_u_px`, when given, as sqrt(2) edge_u_px (two edges per width; not reduced by n: an edge criterion
  errs the same way in every row);
- width: `width_u_mm`, when given (a printed TPU part may differ from its nominal dimension);
  u = s hypot(u_px / mean(w), width_u_mm / W). With none of the three it is None: not given, and it stays unknown
  (lead ruling 104 (b)), never 0.
The settings' `Scale.source` keeps KR-103's three kinds; a known distance between two image features is
"fiducials", and the words (what was measured, where it came from) go into `Scale.note`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from kdic.settings import Scale

SCHEMA = "kdic-scale/1"
SOURCE_TEXT_MAX = 300
ASSUMPTION = "one scale for x and y (square pixels assumed); an ROI average (KR-103)"


@dataclass(frozen=True)
class ScaleEstimate:
    """`px_per_mm`, its standard uncertainty `u` (None: not given), the settings `scale` and the `document`."""

    px_per_mm: float
    u: float | None
    scale: Scale
    document: dict


def _text(source_text) -> str:
    if not isinstance(source_text, str) or not source_text.strip() or "\n" in source_text or "\r" in source_text \
            or len(source_text) > SOURCE_TEXT_MAX:
        raise ValueError(f"the scale's source text must be one line of 1 to {SOURCE_TEXT_MAX} characters saying "
                         f"where the scale comes from, got {source_text!r}")
    return source_text.strip()


def _positive(name: str, value, *, zero_ok: bool = False) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = math.nan
    if not math.isfinite(v) or v < 0 or (v == 0 and not zero_ok):
        raise ValueError(f"{name} must be a finite number {'>= 0' if zero_ok else '> 0'}, got {value!r}")
    return v


def scale_from_width(edges, width_mm, *, source_text: str, axis: str = "x", width_u_mm=None,
                     edge_u_px=None) -> ScaleEstimate:
    """The scale from `edges`, one (a, b) pair of edge positions in px per row, across a width of `width_mm`."""
    text = _text(source_text)
    if axis not in ("x", "y"):
        raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
    width = _positive("the width in mm", width_mm)
    rows = [(float(a), float(b)) for a, b in edges]
    if not rows:
        raise ValueError("give at least one pair of edge positions in px")
    if not all(math.isfinite(a) and math.isfinite(b) and a != b for a, b in rows):
        raise ValueError(f"every row needs two different, finite edge positions in px, got {rows!r}")
    widths = [abs(b - a) for a, b in rows]
    n = len(widths)
    mean = sum(widths) / n
    sd = None if n < 2 else math.sqrt(sum((w - mean) ** 2 for w in widths) / (n - 1))
    terms = ([] if sd is None else [sd / math.sqrt(n)]) + \
        ([] if edge_u_px is None else [math.sqrt(2.0) * _positive("edge_u_px", edge_u_px, zero_ok=True)])
    u_mm = None if width_u_mm is None else _positive("width_u_mm", width_u_mm, zero_ok=True)
    s = mean / width
    u = None if not terms and u_mm is None else \
        s * math.hypot((math.hypot(*terms) if terms else 0.0) / mean, (u_mm or 0.0) / width)
    spread = "" if sd is None else f", {n} rows, spread {sd:g} px"
    tolerance = "" if u_mm is None else f" (stated uncertainty {u_mm:g} mm)"
    note = f"known width {width:g} mm{tolerance} over {mean:g} px along {axis}{spread}: {text}"
    doc = {"schema": SCHEMA, "method": "known width", "px_per_mm": s, "u_px_per_mm": u, "source": "fiducials",
           "source_text": text, "note": note, "axis": axis, "width_mm": width, "width_u_mm": u_mm,
           "edge_u_px": None if edge_u_px is None else float(edge_u_px), "edges_px": [list(r) for r in rows],
           "width_px": {"mean": mean, "rows": widths, "spread": sd}, "assumption": ASSUMPTION}
    return ScaleEstimate(s, u, Scale(s, s, u, u, "fiducials", note=note), doc)


def scale_from_px_per_mm(px_per_mm, *, source_text: str, u=None) -> ScaleEstimate:
    """A scale stated directly in px per mm (for example read off a rule in the image), with its source text."""
    text = _text(source_text)
    s = _positive("px per mm", px_per_mm)
    uu = None if u is None else _positive("the scale's uncertainty", u, zero_ok=True)
    note = f"stated {s:g} px/mm: {text}"
    doc = {"schema": SCHEMA, "method": "px per mm", "px_per_mm": s, "u_px_per_mm": uu, "source": "fiducials",
           "source_text": text, "note": note, "assumption": ASSUMPTION}
    return ScaleEstimate(s, uu, Scale(s, s, uu, uu, "fiducials", note=note), doc)


def from_document(doc: dict) -> ScaleEstimate:
    """The estimate a kdic-scale/1 document states, recomputed from its own inputs; ValueError when the document is
    of another kind or its scale does not follow from its inputs (an edited file)."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} document (k-dic scale writes one)")
    try:
        if doc.get("method") == "known width":
            est = scale_from_width(doc["edges_px"], doc["width_mm"], source_text=doc["source_text"],
                                   axis=doc.get("axis", "x"), width_u_mm=doc.get("width_u_mm"),
                                   edge_u_px=doc.get("edge_u_px"))
        elif doc.get("method") == "px per mm":
            est = scale_from_px_per_mm(doc["px_per_mm"], source_text=doc["source_text"], u=doc.get("u_px_per_mm"))
        else:
            raise ValueError(f"unknown method {doc.get('method')!r}")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"the {SCHEMA} document lacks or garbles {exc}") from exc
    if est.document["px_per_mm"] != doc.get("px_per_mm") or est.document["u_px_per_mm"] != doc.get("u_px_per_mm"):
        raise ValueError(f"the {SCHEMA} document's scale ({doc.get('px_per_mm')!r} px/mm, uncertainty "
                         f"{doc.get('u_px_per_mm')!r}) does not follow from its inputs ({est.px_per_mm!r}, "
                         f"{est.u!r}); fix: write it again with k-dic scale")
    return est


def load_scale(path) -> Scale:
    """The settings `Scale` of the kdic-scale/1 file `path`."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read the scale file {path}: {exc}") from exc
    return from_document(doc).scale
