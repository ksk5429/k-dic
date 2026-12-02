"""`k-dic fields RUN [--out DIR] [--window N] [--min-points N] [--measure M] [--no-outliers] [--fill] [--scale FILE]
[--maps [FRAMES]] [--format csv,npz]`: the robust fields of a run folder (RQ6; D-166 to D-166e).

Provenance: written by the TRAIN8 RQ6 builder from D-166 ("we can carry out analysis and give results (displacement
fields or strain fields) even if raw data are bad or imperfect"), D-166c (mm) and D-166e; the run is read by
`commands.strain.load_run` (one reader of a run's canonical record), the fields are `kdic.post.robust_fields`, the
files `kdic.io.fields_export`; no third-party code.

What the folder (default `<RUN>-fields` beside the run; new, never inside a run or image folder) holds:
fields.npz and fields.csv (per frame and point: the measured displacement in mm, when the run has an image scale,
and in px; the record's status and flags; `post_flags` with OUTLIER, DOUBTFUL, INTERPOLATED and the strain bits; the
quality weight and the outlier ratio; strain on incomplete windows with its status, its enlargement factors and,
with per-point sigma, its sigma; with `--fill` the display fill in columns of its own), fields.json (the
kdic-robust-fields/1 document: every parameter, statement, count and reason) and manifest.json, written last. With
`--maps` it also holds fields_f<image index>.png per asked frame: u, v, the marks of every point and the three
strains, every OUTLIER, filled value and flagged strain marked (`kdic.post.robust_maps`).

`--scale FILE` (a kdic-scale/1 file of `k-dic scale`) states the results of a run that has no image scale in mm;
the document says that the scale was given after the run and is not part of its record. A run that has one keeps
it. The run folder itself is never changed. Exit codes: 0 done, 1 failed, 3 refused.
"""
from __future__ import annotations

import dataclasses
import sys
import warnings
from pathlib import Path

COMMAND = "fields"
API = ("robust_fields",)
HELP = ("robust displacement and strain fields of a run folder: every point kept with its flags, strain on "
        "incomplete windows with a stated uncertainty, mm when the run has an image scale")
EXIT_FAILED, EXIT_REFUSED = 1, 3
NEXT = "run k-dic fields again"
DEFAULT_WINDOW = 5                                         # KR-070: PLS order 1, m = 2
FORMATS = ("csv", "npz")

__all__ = ["COMMAND", "API", "HELP", "add_parser", "run", "robust_fields"]


class Refused(Exception):
    """A refusal with its rule, cause, fix and next step (exit 3)."""

    def __init__(self, rule: str, cause: str, fix: str, next_step: str = NEXT) -> None:
        super().__init__(f"refused: rule: {rule}; cause: {cause}; fix: {fix}; next: {next_step}")


def robust_fields(result, settings, **options):
    """`kdic.post.robust_fields.robust_fields`: outlier marks, quality weights, strain on incomplete windows, the
    optional display fill and the unit of displacement of a `DisplacementResult`, as a `RobustFields`."""
    from kdic.post import robust_fields as rf  # noqa: PLC0415
    return rf.robust_fields(result, settings, **options)


def add_parser(sub) -> None:
    from kdic.result import MEASURES  # noqa: PLC0415
    p = sub.add_parser(COMMAND, help=HELP, description=HELP)
    p.add_argument("run", metavar="RUN", help="a complete run folder of `k-dic analyse`")
    p.add_argument("--out", default=None, metavar="DIR", help="a new folder (default <RUN>-fields beside RUN)")
    p.add_argument("--window", type=int, default=DEFAULT_WINDOW, metavar="N",
                   help=f"strain and fill window in data points (odd, default {DEFAULT_WINDOW})")
    p.add_argument("--min-points", type=int, default=None, metavar="N",
                   help="the least number of usable points in a window (default 5)")
    p.add_argument("--measure", choices=MEASURES, default=None,
                   help="strain measure (default: the run's own, else green_lagrange)")
    p.add_argument("--no-outliers", action="store_true",
                   help="do not run the outlier test (by default OUTLIER points are flagged, kept and left out of "
                        "the strain fits)")
    p.add_argument("--fill", action="store_true",
                   help="also write display-only filled values (INTERPOLATED, columns of their own)")
    p.add_argument("--scale", default=None, metavar="FILE",
                   help="a kdic-scale/1 file of k-dic scale, for a run that has no image scale")
    p.add_argument("--maps", nargs="?", const="last", default=None, metavar="FRAMES",
                   help="also draw fields_f<N>.png (u, v, marks and the strains, every flag marked): the last "
                        "frame, or image indices N[,N...], or all")
    p.add_argument("--format", default="csv,npz", metavar="csv,npz", help="the files to write (comma list)")


def _load(run: Path):
    from kdic.commands import strain as strain_cmd  # noqa: PLC0415
    from kdic.settings import AnalysisSettings, GPGRuleWarning  # noqa: PLC0415
    try:
        result, block, record = strain_cmd.load_run(run)
    except strain_cmd.Refused as exc:                      # the reader's own words, under this command's name
        text = str(exc).replace("k-dic strain", "k-dic fields")
        err = Refused.__new__(Refused)
        Exception.__init__(err, text)
        raise err from exc
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)    # the run's own settings: warned when it was made
        settings = AnalysisSettings.from_document(result.blocks["settings"])
    return result, settings, block, [str(i) for i in record["images"]], _flag_table(record)


def _flag_table(record) -> dict:
    """The run's own `meta.flag_bits` (bit index as text -> name), so a doubt bit its build named counts as one
    (`post.quality.doubt_mask`; TRAIN8 fix unit FIX-STRAIN2); {} when the record does not hold a readable one."""
    import json  # noqa: PLC0415
    try:
        table = json.loads(str(record["meta_json"][()])).get("flag_bits")
    except (KeyError, TypeError, ValueError, AttributeError):
        return {}
    return table if isinstance(table, dict) else {}


def _out_folder(run: Path, out, images) -> Path:
    target = (run.parent / f"{run.name}-{COMMAND}") if out is None else Path(out)
    t = target.resolve()
    if target.exists() and any(target.iterdir()):
        raise Refused("output folder", f"{target} exists and is not empty", "name a new or empty folder with --out")
    for parent, what in [(run.resolve(), "the run folder")] + [(Path(i).resolve().parent, "an image folder")
                                                               for i in images]:
        if t == parent or parent in t.parents:
            raise Refused("output folder", f"{target} lies inside {what} {parent} (results are never rewritten)",
                          "write the fields folder outside the run and image folders")
    return target


def _scaled(settings, path):
    """(settings, where the scale comes from): the run's own scale, or the one of `--scale FILE`."""
    if path is None:
        return settings, (None if settings.scale is None else "the run's own settings")
    if settings.scale is not None:
        raise Refused("fields scale", f"--scale {path}: the run already has an image scale "
                      f"({settings.scale.px_per_mm_x:g} px/mm along x), which its results use",
                      "leave --scale out")
    from kdic.post.scale_width import load_scale  # noqa: PLC0415
    from kdic.settings import GPGRuleWarning  # noqa: PLC0415
    try:
        scale = load_scale(path)
    except ValueError as exc:
        raise Refused("fields scale", f"--scale {path}: {exc}", "give a kdic-scale/1 file written by k-dic scale") \
            from exc
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)
        return dataclasses.replace(settings, scale=scale), (
            f"given to k-dic fields with --scale {Path(path).name} after the run; not part of the run's record")


def _options(args) -> tuple[dict, tuple[str, ...]]:
    if isinstance(args.window, bool) or args.window < 3 or args.window % 2 == 0:
        raise Refused("fields window", f"--window {args.window} is not an odd number of data points >= 3",
                      "give an odd window, e.g. --window 5")
    formats = tuple(t.strip() for t in str(args.format).split(",") if t.strip())
    if not formats or any(f not in FORMATS for f in formats):
        raise Refused("fields format", f"--format {args.format!r} names a file this command does not write",
                      f"give a comma list of {', '.join(FORMATS)}")
    options = {"outliers": not args.no_outliers, "fill": bool(args.fill), "half_width": (args.window - 1) // 2,
               "measure": args.measure}
    if args.min_points is not None:
        options["min_points"] = args.min_points
    return options, formats


def _map_frames(text, result):
    """The result frames (0-based) of `--maps`: None (no map), the last one, every one, or the named image indices."""
    import importlib.util  # noqa: PLC0415
    if text is None:
        return None
    if importlib.util.find_spec("matplotlib") is None:
        raise Refused("fields maps", "--maps needs the plotting library matplotlib, which is not installed",
                      "install K-DIC's figures extra, or leave --maps out")
    index = [int(i) for i in result.frame_index]
    if text == "last":
        return [len(index) - 1]
    if text == "all":
        return list(range(len(index)))
    try:
        return [index.index(int(t)) for t in dict.fromkeys(text.split(","))]
    except ValueError as exc:
        raise Refused("fields maps", f"--maps {text!r} is not 'all' or image indices among {index[0]} to {index[-1]}",
                      "give --maps alone (the last frame), --maps all, or --maps N[,N...]") from exc


def fields_folder(run_dir, args) -> tuple[Path, dict]:
    """Compute and write the fields folder of `run_dir` for the parsed arguments; (folder, document)."""
    from kdic.io.fields_export import write_fields  # noqa: PLC0415
    run = Path(run_dir)
    options, formats = _options(args)
    result, settings, block, images, table = _load(run)
    out = _out_folder(run, args.out, images)
    frames = _map_frames(args.maps, result)
    settings, origin = _scaled(settings, args.scale)
    try:
        fields = robust_fields(result, settings, **options, flag_table=table)
    except ValueError as exc:
        raise Refused("fields options", str(exc), "give a window of at least 3 and --min-points of at least 4") \
            from exc
    doc = {**fields.document, "displacement": {**fields.document["displacement"], "scale_origin": origin},
           "requested": {"window": args.window, "min_points": args.min_points, "measure": args.measure,
                         "outliers": not args.no_outliers, "fill": bool(args.fill), "maps": args.maps,
                         "scale": None if args.scale is None else Path(args.scale).name}}
    write_fields(out, result, settings, dataclasses.replace(fields, document=doc), run=block, formats=formats,
                 map_frames=frames)
    return out, doc


def run(args) -> int:
    try:
        out, doc = fields_folder(args.run, args)
    except Refused as exc:
        print(f"k-dic fields: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except (FileNotFoundError, FileExistsError, ValueError, OSError) as exc:
        print(f"k-dic fields: failed: {exc}", file=sys.stderr)
        return EXIT_FAILED
    strain = doc["strain"]
    print(f"k-dic fields: displacement in {doc['displacement']['statement']}")
    print("k-dic fields: strain " + (strain["label"] if strain["state"] == "computed"
                                     else f"not computed: {strain['reason']}"))
    from kdic.post.strain_gaps import lines  # noqa: PLC0415  (FIX-STRAIN2: wider windows, frames without strain)
    for line in lines(strain):
        print(f"k-dic fields: {line}")
    print(f"k-dic fields: wrote {out}")
    return 0
