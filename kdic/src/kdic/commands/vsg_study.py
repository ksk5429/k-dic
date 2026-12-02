"""`k-dic vsg-study IMAGES... --settings FILE [--static IMAGES...] [--windows 3:31:2] [--line X0,Y0,X1,Y1]
[--select N] [--mask PATH] --out DIR`:
the GPG VSG study with its tables and figure data, saved as kdic-vsg-study/2 (KR-204; D-81k; plan S8 track B, B8
and B10; /2 from lane VSG-CONTRACT, lead rulings 105 (g) and 112 (d)).

Provenance: I0 stub written by the S8 I0 agent from plans/S8_S9_TRACKS.md sections 1 and 2; the command written by
the S8 track B builder from section 1 ("Every S8 command writes a new folder ..."); no third-party code.
`vsg_study` is metrology.vsg_study's (one owner).

The output folder is new (default `<first image's folder>-vsg-study` beside it), never inside an image folder, and
holds vsg_study.json and manifest.json (written last). `--line` takes a polyline X0,Y0,X1,Y1[,X2,Y2...] in px;
`--frame N` picks the frame (default: the highest 99th percentile of |grad strain|); `--select N` names the user's
setting, a 1-based VSG index of the table, written as `selected` (KR-204, KR:1715; lead ruling 51 1.9 (j)).
A mask ROI's mask image (lead ruling 58 1.28 (e)) is read from the run folder of `--settings` (a run's settings.json:
run_info.json's recorded path and sha256, written by `kdic.run_analysis`, or roi_mask.json's, written by `k-dic analyse
--roi-mask`), or given by `--mask PATH`, whose sha256 must
equal the settings' ROI; otherwise the study is refused with the fix "--mask PATH". Both go through track A's
`metrology.run_mask.mask_of_run`, as `k-dic strain --sigma exact` does. Exit codes: 0 done, 1 failed, 3 refused (rule,
cause, fix, next step).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from kdic.metrology.vsg_study import SCHEMA, vsg_study

COMMAND = "vsg-study"
API = ("vsg_study",)
HELP = "run the GPG VSG study on a series (KR-204)"
EXIT_FAILED, EXIT_REFUSED = 1, 3

__all__ = ["COMMAND", "API", "HELP", "add_parser", "run", "vsg_study"]


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help=HELP, description=HELP)
    p.add_argument("images", nargs="+", metavar="IMAGES", help="the series; the first is the reference")
    p.add_argument("--settings", required=True, metavar="FILE", help="a kdic-settings/1 document with a strain QOI")
    p.add_argument("--static", nargs="+", default=None, metavar="IMAGES", help="static images for the floor")
    p.add_argument("--windows", default=None, metavar="A:B:C", help="PLS windows (odd data points), e.g. 3:31:2")
    p.add_argument("--line", default=None, metavar="X0,Y0,X1,Y1", help="the line cut (a polyline), px")
    p.add_argument("--frame", type=int, default=None, metavar="N", help="the frame (1-based) to study")
    p.add_argument("--select", type=int, default=None, metavar="N",
                   help="the selected setting: a VSG index of the table (1-based)")
    p.add_argument("--mask", default=None, metavar="PATH", help="the mask image of a mask ROI (sha256 checked)")
    p.add_argument("--out", default=None, metavar="DIR", help="a new folder")


def _refuse(rule, cause, fix) -> int:
    print(f"k-dic vsg-study: refused: rule: {rule}; cause: {cause}; fix: {fix}; next: run k-dic vsg-study again",
          file=sys.stderr)
    return EXIT_REFUSED


def _windows(text):
    a, b, c = (int(t) for t in text.split(":"))
    return list(range(a, b + 1, c))


def _line(text):
    v = [float(t) for t in text.split(",")]
    if len(v) < 4 or len(v) % 2:
        raise ValueError(text)
    return [(v[k], v[k + 1]) for k in range(0, len(v), 2)]


def _mask(settings, doc, run_dir, path):
    """(the mask array or None, the refusal's (rule, cause, fix) or None) of a mask ROI (lead ruling 58 1.28 (e)):
    track A's mask_of_run reads the run folder's record or checks --mask PATH."""
    from kdic.io.images import read_image
    from kdic.metrology import run_mask
    roi, rule = settings.roi, "mask ROI (KR-204; lead ruling 58 1.28 (e))"
    if roi is None or roi.kind != "mask":
        return None, None if path is None else (rule, "--mask was given, but the settings' ROI is not a mask image",
                                                  "drop --mask, or give the settings of a mask-ROI run")
    try:
        found = run_mask.mask_of_run(run_dir, doc, path)
    except run_mask.MaskRefused as exc:
        return None, (rule, exc.cause, exc.fix)
    return read_image(found).data != 0, None


def run(args) -> int:
    from kdic.io.runstore import sha256_file
    from kdic.metrology.vsg_study import study_json
    from kdic.settings import AnalysisSettings
    first = Path(args.images[0])
    out = Path(args.out) if args.out else first.parent.parent / f"{first.parent.name}-vsg-study"
    if out.exists() and any(out.iterdir()):
        return _refuse("output folder", f"{out} exists and is not empty", "name a new or empty folder with --out")
    t = out.resolve()
    for img in list(args.images) + list(args.static or []):
        folder = Path(img).resolve().parent
        if t == folder or folder in t.parents:
            return _refuse("output folder", f"{out} lies inside the image folder {folder}",
                           "write the study outside the image folders")
    try:
        windows = None if args.windows is None else _windows(args.windows)
        line = None if args.line is None else _line(args.line)
    except ValueError:
        return _refuse("arguments", f"--windows {args.windows!r} or --line {args.line!r} cannot be read",
                       "give --windows A:B:C (odd windows) and --line X0,Y0,X1,Y1[,...] in px")
    try:
        doc = json.loads(Path(args.settings).read_text(encoding="utf-8"))
        settings = AnalysisSettings.from_document(doc)
    except (OSError, ValueError, KeyError) as exc:
        return _refuse("settings", f"{args.settings}: {exc}", "give a kdic-settings/1 document (a run's settings.json)")
    mask, refusal = _mask(settings, doc, Path(args.settings).parent, args.mask)
    if refusal is not None:
        return _refuse(*refusal)
    try:
        study = vsg_study(list(args.images), settings, static=args.static, windows=windows, line=line,
                          frame=args.frame, select=args.select, roi_mask_image=mask)
    except ValueError as exc:
        return _refuse("VSG study (KR-204)", str(exc).replace("; fix:", ";"), "see the cause")
    except (FileNotFoundError, NotImplementedError) as exc:
        print(f"k-dic vsg-study: failed: {exc}", file=sys.stderr)
        return EXIT_FAILED
    from kdic.metrology import floors_io
    errors = floors_io.check_document(SCHEMA, study.document)       # track A's check (B-e)
    if errors:
        print(f"k-dic vsg-study: failed: the {SCHEMA} document fails its contract "
              f"(kdic_s8_outputs.schema.json): {'; '.join(errors)}", file=sys.stderr)
        return EXIT_FAILED
    out.mkdir(parents=True, exist_ok=True)
    (out / "vsg_study.json").write_text(study_json(study), encoding="utf-8", newline="\n")
    files = {"vsg_study.json": sha256_file(out / "vsg_study.json")}
    (out / "manifest.json").write_text(json.dumps({"files": files}, indent=1, sort_keys=True) + "\n",
                                       encoding="utf-8", newline="\n")
    print(f"k-dic vsg-study: wrote {out}")
    return 0
