"""`k-dic solve-points`: the command line's point list and its --json document (plan S6).

Provenance: `_pairs`, `_cli_points`, `_num` and `_document` were moved here unchanged from
`commands/solve_points.py` by unit RQ-MERGE2 (KR-155: solve_points.py had grown to 401 lines); written by the plan
S6 track 2 builder; no third-party code. `commands/solve_points.py` imports `_cli_points` and `_document` back.
"""
from __future__ import annotations

import csv
import math

import numpy as np

from kdic.result import DisplacementResult
from kdic.status import Status


def _pairs(text: str, what: str) -> tuple[float, float]:
    parts = text.split(",")
    if len(parts) != 2:
        raise ValueError(f"{what} must be two comma-separated numbers, got {text!r}")
    return float(parts[0]), float(parts[1])


def _cli_points(args) -> tuple[np.ndarray, np.ndarray | None]:
    if args.points:
        if args.point or args.guess is not None:
            raise ValueError("--points gives the points and their guesses, so --point and --guess cannot go with it; "
                             "fix: give one or the other")
        with open(args.points, newline="", encoding="utf-8-sig") as fh:      # Excel's "CSV UTF-8" starts with a BOM
            rows = [r for r in csv.reader(fh) if r and not r[0].strip().lower().startswith("x")]
        if not rows:
            raise ValueError(f"--points {args.points} holds no point; fix: give at least one row x,y")
        table = np.array([[float(v) for v in r] for r in rows])
        if table.shape[1] not in (2, 4):
            raise ValueError(f"--points {args.points} has {table.shape[1]} columns; fix: give the columns x,y or "
                             "x,y,u,v")
        return table[:, :2], (table[:, 2:4] if table.shape[1] == 4 else None)
    if not args.point:
        raise ValueError("give --point X,Y (repeatable) or --points CSV")
    pts = np.array([_pairs(t, "--point") for t in args.point])
    guess = None if args.guess is None else np.tile(_pairs(args.guess, "--guess"), (len(pts), 1))
    return pts, guess


def _num(v: float) -> float | None:
    v = float(v)
    return v if math.isfinite(v) else None


def _document(res: DisplacementResult) -> dict:
    names = {int(s): s.name for s in Status}
    pts = [{"x": float(res.x[i]), "y": float(res.y[i]), "status": names[int(res.status[0, i])],
            "u": _num(res.u[0, i]), "v": _num(res.v[0, i]), "iterations": int(res.iterations[0, i]),
            "zncc": _num(res.zncc[0, i]), "znssd_ratio": _num(res.znssd_ratio[0, i]),
            "sigma_u": _num(res.sigma_u[0, i]), "sigma_v": _num(res.sigma_v[0, i])} for i in range(res.n_points)]
    return {"points": pts, "settings_id": res.blocks["settings"]["settings_id"],
            "acceptance": res.blocks["acceptance"], "record": res.blocks["record"], "labels": res.blocks["labels"],
            "cap_note": res.blocks["solver"]["cap_note"], "result_digest": res.blocks["result_digest"]}
