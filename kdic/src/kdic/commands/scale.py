"""`k-dic scale`: the image scale from a known width or from a stated px per mm, written as a kdic-scale/1 file that
`k-dic analyse --scale FILE` and `k-dic fields --scale FILE` take (RQ6 (d); D-166c, D-166d; KR-103).

Provenance: written by the TRAIN8 RQ6 builder from D-166c and D-166d; the arithmetic is `kdic.post.scale_width`; no
third-party code.

  k-dic scale --width-mm 20 --edges 1390.4,1750.9 [--edges A,B ...] [--axis x|y] [--width-u-mm U] [--edge-u-px U]
              --source "where the width comes from" --out scale.json
  k-dic scale --px-per-mm 18.02 [--u 0.05] --source "..." --out scale.json

`--edges A,B` is one row: the two edge positions of the specimen in px in the reference image, along the axis the
width runs along; several rows give the mean width and its spread. `--source` is required: every result that uses
the scale repeats these words. The file is new (never rewritten). Exit codes: 0 written, 1 bad input.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

COMMAND = "scale"
API = ("scale_from_width", "scale_from_px_per_mm", "load_scale")
HELP = "the image scale (px per mm) from a known specimen width or a stated value, with its source text"
EXIT_FAILED = 1

__all__ = ["COMMAND", "API", "HELP", "add_parser", "run", "scale_from_width", "scale_from_px_per_mm", "load_scale"]


def scale_from_width(edges, width_mm, *, source_text, axis="x", width_u_mm=None, edge_u_px=None):
    """`kdic.post.scale_width.scale_from_width`: a ScaleEstimate (px_per_mm, u, scale, document)."""
    from kdic.post import scale_width  # noqa: PLC0415
    return scale_width.scale_from_width(edges, width_mm, source_text=source_text, axis=axis, width_u_mm=width_u_mm,
                                        edge_u_px=edge_u_px)


def scale_from_px_per_mm(px_per_mm, *, source_text, u=None):
    """`kdic.post.scale_width.scale_from_px_per_mm`: a ScaleEstimate."""
    from kdic.post import scale_width  # noqa: PLC0415
    return scale_width.scale_from_px_per_mm(px_per_mm, source_text=source_text, u=u)


def load_scale(path):
    """The settings Scale of a kdic-scale/1 file."""
    from kdic.post import scale_width  # noqa: PLC0415
    return scale_width.load_scale(path)


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help=HELP, description=HELP)
    p.add_argument("--width-mm", type=float, metavar="W", help="the known width in mm (with --edges)")
    p.add_argument("--edges", action="append", metavar="A,B", help="one row: the two edge positions in px (may "
                   "repeat; several rows give the mean width and its spread)")
    p.add_argument("--axis", choices=("x", "y"), default="x", help="the image axis the width runs along (default x)")
    p.add_argument("--width-u-mm", type=float, metavar="U", help="standard uncertainty of the known width in mm")
    p.add_argument("--edge-u-px", type=float, metavar="U", help="standard uncertainty of one edge position in px")
    p.add_argument("--px-per-mm", type=float, metavar="S", help="a scale stated directly, in px per mm")
    p.add_argument("--u", type=float, metavar="U", help="standard uncertainty of --px-per-mm, in px per mm")
    p.add_argument("--source", required=True, metavar="TEXT", help="where the scale comes from, in one line")
    p.add_argument("--out", required=True, metavar="FILE", help="a new kdic-scale/1 file (never rewritten)")


def _pair(text: str) -> tuple[float, float]:
    parts = text.split(",")
    try:
        if len(parts) != 2:
            raise ValueError(text)
        return float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise ValueError(f"--edges {text!r} is not A,B (two positions in px, e.g. --edges 1390.4,1750.9)") from exc


def _estimate(args):
    by_width = args.width_mm is not None or bool(args.edges)
    if by_width and args.px_per_mm is not None:
        raise ValueError("give either --width-mm with --edges, or --px-per-mm, not both")
    if args.px_per_mm is not None:
        if args.width_u_mm is not None or args.edge_u_px is not None:
            raise ValueError("--width-u-mm and --edge-u-px go with --width-mm and --edges; with --px-per-mm use --u")
        return scale_from_px_per_mm(args.px_per_mm, source_text=args.source, u=args.u)
    if args.width_mm is None or not args.edges:
        raise ValueError("give --width-mm W together with one or more --edges A,B, or give --px-per-mm S")
    if args.u is not None:
        raise ValueError("--u goes with --px-per-mm; with a known width use --width-u-mm and --edge-u-px")
    return scale_from_width([_pair(e) for e in args.edges], args.width_mm, source_text=args.source, axis=args.axis,
                            width_u_mm=args.width_u_mm, edge_u_px=args.edge_u_px)


def run(args) -> int:
    out = Path(args.out)
    try:
        if out.exists():
            raise ValueError(f"{out} exists; a scale file is never rewritten (name a new file with --out)")
        est = _estimate(args)
        text = json.dumps(est.document, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        with open(out, "x", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    except (ValueError, OSError) as exc:
        print(f"k-dic scale: {exc}", file=sys.stderr)
        return EXIT_FAILED
    u = "uncertainty not given" if est.u is None else f"standard uncertainty {est.u:g} px/mm"
    print(f"k-dic scale: {est.px_per_mm:g} px/mm ({u}); {est.scale.note}")
    print(f"k-dic scale: wrote {out}; use it with k-dic analyse --scale {out}")
    return 0
