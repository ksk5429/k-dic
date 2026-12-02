"""`k-dic figures RUN` and `kdic.make_figures`: honest, deterministic figures of a complete run folder (spec 004,
lane FIG; D-74f, D-76; contract §1, §2, §6).

Provenance: written by the lane FIG builder from spec 004 and its contract; no third-party code. Discovery imports
every command module (`commands/__init__.py:27`), so this module imports no plotting library: `make_figures`
imports `kdic.figures.build` inside the call, and a missing matplotlib becomes the refusal "figures dependency"
(FR-043). Exit codes as `k-dic report`: 0 done, 1 failed, 3 refused.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from kdic.figures.refusals import QUANTITIES, FiguresRefused, refusal

COMMAND = "figures"
API = ("make_figures", "FiguresRefused")
HELP = "draw maps, line cuts and the noise floor of a complete run folder into a new figures folder"
EXIT_FAILED, EXIT_REFUSED = 1, 3


def _need_matplotlib() -> None:
    try:
        found = importlib.util.find_spec("matplotlib") is not None
        if found:
            import matplotlib  # noqa: F401, PLC0415
    except ImportError:
        found = False
    if not found:
        raise FiguresRefused([refusal("figures dependency", "k-dic figures needs the plotting library matplotlib, "
                                      "which is not installed", subject="matplotlib")])


def make_figures(run_dir, out=None, *, frames=None, quantities=None, cuts=None, floor_run=None, units="auto",
                 limits=None, figure_set="all", progress=None, cancel=None):
    """Draw the figures of the complete run folder `run_dir` into the new or empty folder `out` (default:
    `<run_dir>-figures` beside it) and return a `FigureSet`. Raises `FiguresRefused` with every refusal before
    anything is written; a set `cancel` stops between figures (the folder then has no manifest). `units`: "auto"
    (the default: displacement in mm when the run has an image scale, else px; D-166c), "px" or "mm"."""
    _need_matplotlib()
    from kdic.figures import build  # noqa: PLC0415  (matplotlib loads here, never at discovery)
    return build.make_figures(run_dir, out, frames=frames, quantities=quantities, cuts=cuts, floor_run=floor_run,
                              units=units, limits=limits, figure_set=figure_set, progress=progress, cancel=cancel)


def _frames(text: str | None):
    if text is None:
        return None
    if text == "all":
        return "all"
    try:
        return tuple(int(t) for t in text.split(","))
    except ValueError:
        return text


def _cut(text: str):
    try:
        x0, y0, x1, y1 = (float(t) for t in text.split(","))
    except ValueError:
        return ((float("nan"), float("nan")), (float("nan"), float("nan")))
    return ((x0, y0), (x1, y1))


def _limits(items) -> dict | None:
    if not items:
        return None
    out = {}
    for item in items:
        q, _, value = item.partition("=")
        try:
            out[q.strip()] = float(value)
        except ValueError:
            out[q.strip()] = float("nan")
    return out


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help=HELP, description=HELP)
    p.add_argument("run_dir", help="a complete run folder written by k-dic analyse")
    p.add_argument("--out", help="a new or empty folder (default: <run folder>-figures beside it)")
    p.add_argument("--frames", help="image indices N[,N...] or 'all' (default: the last frame)")
    p.add_argument("--quantities", help=f"a subset of {', '.join(QUANTITIES)} (default: every one the run has)")
    p.add_argument("--cut", action="append", help="a line X0,Y0,X1,Y1 in px (may repeat; default: horizontal and "
                   "vertical lines through the middle of the valid points)")
    p.add_argument("--floor", help="a floor run folder: static images analysed with the run's settings")
    p.add_argument("--units", default="auto", help="auto (default: mm when the run has an image scale, else px), "
                   "px, or mm (needs the run's image scale)")
    p.add_argument("--limit", action="append", help="a colour limit Q=L in the figure's unit (may repeat)")
    p.add_argument("--set", dest="figure_set", default="all", help="all (default) or summary")


def run(args) -> int:
    options = dict(frames=_frames(args.frames),
                   quantities=None if args.quantities is None else tuple(args.quantities.split(",")),
                   cuts=None if not args.cut else tuple(_cut(c) for c in args.cut), floor_run=args.floor,
                   units=args.units, limits=_limits(args.limit), figure_set=args.figure_set)
    try:
        _need_matplotlib()
        from kdic.figures import build  # noqa: PLC0415
        if options["frames"] == "all":
            print(f"figures to write: {build.count(args.run_dir, out=args.out, **options)}", flush=True)
        fs = build.make_figures(args.run_dir, args.out, **options)
    except FiguresRefused as exc:
        for r in exc.refusals:
            print(f"k-dic figures: {r.line()}", file=sys.stderr)
        return EXIT_REFUSED
    except (OSError, ValueError) as exc:
        print(f"k-dic figures: {exc}", file=sys.stderr)
        return EXIT_FAILED
    for p in sorted(fs.out.iterdir()):
        print(f"wrote {p.name}")
    print(f"figures folder: {Path(fs.out).name}")
    return 0
