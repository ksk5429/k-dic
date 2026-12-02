"""R22's line-cut measurement resolution n (KR-082 statement item 2; MD F3) and floor.json's `r22` block (lead
ruling 170, T7-21 B4j).

Provenance: `r22_n` was written by the S8 track A builder into metrology/floors.py from MD F3 and KR-082
(specification level); AUD2-ENGINE round 4 moved it here unchanged but for a result without a blocks mapping (its
refusal names the rule) and added `r22_block` and `r22_line` (KR-155's module length). floors re-exports every
name. No oracle or third-party code.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

R22_LABEL = "n (R22) = noise floor at k = 1 on one line cut"            # KR-082
_R22_COMPONENTS = {"u": "u", "v": "v", "dudx": "sf_dudx", "dudy": "sf_dudy", "dvdx": "sf_dvdx", "dvdy": "sf_dvdy"}
R22_COLUMNS = (44, 46)          # MD F1 item 1 (F0 STAR_COLUMNS): the common columns x in [44, W - 46], F3 item 1


def _r22_columns(result) -> tuple[int, int]:
    shape = ((getattr(result, "blocks", None) or {}).get("grid") or {}).get("shape")
    if not shape or len(shape) != 2:
        raise ValueError("rule: R22's n is taken on the common columns x in [44, W - 46] of the deformed cut (MD F3 "
                         "item 1); cause: the result names no image width (its grid block has no shape); fix: pass "
                         "the result of k-dic analyse or load_run, which carries the grid block")
    return R22_COLUMNS[0], int(shape[1]) - R22_COLUMNS[1]


def r22_n(result, row, component="v") -> float:
    """R22's line-cut n (KR-082; MD F3), labelled R22_LABEL: the QOI (u, v, or a gradient such as dvdy, MD F4 item
    4) at the points of image row `row` that are valid (CONVERGED, finite), on the common columns x in [44, W - 46]
    of the deformed cut (F3 item 1, F1 item 1; W from the result's grid block). One floor frame: the standard
    deviation (ddof 1) over those points (F3 item 1). Several: the per-column standard deviation (ddof 1) over the
    frames, columns with at least two valid frames, averaged over the columns (F3 item 2). ValueError names the rule."""
    if component not in _R22_COMPONENTS:
        raise ValueError(f"unknown component {component!r} for R22's n; choose from {tuple(_R22_COMPONENTS)}")
    values = getattr(result, _R22_COMPONENTS[component])
    if values is None:
        raise ValueError(f"the result holds no {component} ({_R22_COMPONENTS[component]}); R22's n needs it")
    first, last = _r22_columns(result)
    x = np.asarray(result.x)
    on = (np.asarray(result.y) == row) & (x >= first) & (x <= last)
    if not on.any():
        raise ValueError(f"no point of the result lies on image row {row}; R22's n is taken on one line cut")
    a = np.array(values, dtype=float)[:, on]
    a[~np.asarray(result.valid)[:, on]] = np.nan
    if a.shape[0] == 1:
        good = a[0][np.isfinite(a[0])]
        if good.size < 2:
            raise ValueError(f"row {row} holds fewer than two valid points; R22's n needs two valid points")
        return float(np.std(good, ddof=1))
    per = [np.std(col[np.isfinite(col)], ddof=1) for col in a.T if np.isfinite(col).sum() >= 2]
    if not per:
        raise ValueError(f"no column of row {row} is valid in two valid floor frames; R22's temporal n needs two")
    return float(np.mean(per))


R22_NO_LINE = ("not computed: R22's n is taken on one line cut (MD F3), and the floor run's points are a {kind}, "
               "not a line or a band; fix: analyse with --line ROW (or --band ROW HALF) at the row the case's F3 "
               "rule names")


def r22_block(settings, result) -> dict:
    """floor.json's `r22` (KR-082 statement item 2; lead ruling 170, T7-21 B4j): R22's n (`r22_n`) labelled
    R22_LABEL, per component the floor run's result holds (u, v and the subset gradients), at the run's line row: the
    row of a line, or of a band. Another point set gives no row and the reason; a component whose n cannot be taken
    gives null with `r22_n`'s refusal as its reason."""
    pts = settings.points
    if pts.kind not in ("line", "band"):
        return {"label": R22_LABEL, "row": None, "components": [], "reason": R22_NO_LINE.format(kind=pts.kind)}
    out = []
    for c, field in _R22_COMPONENTS.items():
        if getattr(result, field, None) is None:
            continue
        try:
            out.append({"component": c, "n": r22_n(result, pts.row, c), "reason": None})
        except ValueError as exc:
            out.append({"component": c, "n": None, "reason": str(exc)})
    return {"label": R22_LABEL, "row": int(pts.row), "components": out, "reason": None}


def r22_line(block: Mapping) -> str:
    """The report's line for floor.json's `r22` block."""
    if block["row"] is None:
        return f"{block['label']}: {block['reason']}."
    parts = [f"{c['component']} {c['n']:.6g} {'px' if c['component'] in ('u', 'v') else '1'}" if c["n"] is not None
             else f"{c['component']} {c['reason']}" for c in block["components"]]
    return f"{block['label']}, image row {block['row']}: " + "; ".join(parts) + "."
