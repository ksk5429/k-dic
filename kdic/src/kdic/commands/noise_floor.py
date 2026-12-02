"""`k-dic noise-floor STATIC... --settings RUN\\settings.json --out FLOOR [--mask PATH] [--rigour R] [--target V --k K
--why TEXT]`:
the noise floor of static images with a run's settings, saved as kdic-noise-floor/1 (KR-202; plan S8 track A, A1
and A9).

Provenance: I0 stub written by the S8 I0 agent from plans/S8_S9_TRACKS.md sections 1 and 2; the command written by the
S8 track A builder from section 1 ("Every S8 command writes a new folder ...") and KR-202; no third-party code.
`save_floor` and `load_floor` are metrology.floors_io's (one owner).

The static images (the first is the floor's reference) are analysed with exactly the settings document given
(D-64c; `floors.static_floor`), and the floor is stamped with that floor run's effective settings (the applied
PROVISIONAL k_acc in place of the default's), as `k-dic calibrate` stamps it, so one floor has one floor_id (lead
ruling 105 (c)(7)); its settings_id is the run's effective one, and A10 binds it to the run's settings; the
target (a displacement floor at k with its justification, KR:1659) is written with its verdict. A mask-ROI run's
floor takes the run's mask (lead ruling 105 (c)(8)), read as `k-dic strain --sigma exact` reads it
(`metrology.run_mask`): the path run_info.json or roi_mask.json records in the settings document's folder (lead ruling
118 (b) CW-1), or `--mask PATH`, each checked
against the settings' ROI sha256; without one the command refuses with the fix "--mask PATH". FLOOR is a new
folder, never inside an image folder: floor.json, then manifest.json. Exit codes: 0 done, 1 failed, 3 refused.
"""
from __future__ import annotations

import dataclasses
import json
import sys
import warnings
from pathlib import Path

from kdic.metrology.floors_io import load_floor, save_floor

COMMAND = "noise-floor"
API = ("save_floor", "load_floor")
HELP = "measure the noise floor of static images with a run's settings (KR-202)"
EXIT_FAILED, EXIT_REFUSED = 1, 3
NEXT = "run k-dic noise-floor again"

__all__ = ["COMMAND", "API", "HELP", "add_parser", "run", "save_floor", "load_floor"]


class Refused(Exception):
    """A refusal with its rule, cause, fix and next step (exit 3)."""

    def __init__(self, rule: str, cause: str, fix: str, next_step: str = NEXT) -> None:
        super().__init__(f"refused: rule: {rule}; cause: {cause}; fix: {fix}; next: {next_step}")


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help=HELP, description=HELP)
    p.add_argument("static", nargs="+", metavar="STATIC", help="static images, the floor's reference first")
    p.add_argument("--settings", required=True, metavar="FILE", help="the run's settings document (settings.json)")
    p.add_argument("--out", required=True, metavar="FLOOR", help="a new folder for floor.json")
    p.add_argument("--mask", default=None, metavar="PATH", help="a mask-ROI run's mask image (its sha256 checked; "
                   "default: the path the run folder's run_info.json or roi_mask.json records)")
    p.add_argument("--rigour", default="abbreviated", help="the floor's rigour level (default abbreviated)")
    p.add_argument("--target", type=float, default=None, metavar="V", help="a displacement floor target in px")
    p.add_argument("--k", type=float, default=None, metavar="K", help="the target's coverage factor (1 to 3)")
    p.add_argument("--why", default=None, metavar="TEXT", help="the target's justification (KR-202)")


def _settings(path):
    from kdic.settings import AnalysisSettings, GPGRuleWarning
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", GPGRuleWarning)       # the run's own settings: warned when it was made
            return AnalysisSettings.from_document(doc)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Refused("the floor uses exactly the run's settings (D-64c)", f"{path} is not a kdic-settings/1 "
                      f"document ({exc})", "give the run folder's settings.json with --settings") from exc


def _target(args):
    from kdic.metrology.floors_io import FloorTarget
    if args.target is None:
        if args.k is not None or args.why is not None:
            raise Refused("a floor target is a value with its k and its justification (KR:1659)",
                          "--k or --why without --target", "give --target V --k K --why TEXT, or none of them")
        return None
    if args.k is None or not args.why:
        raise Refused("a floor target is a value with its k and its justification (KR:1659)",
                      "--target without --k and --why", "give --target V together with --k and --why")
    return FloorTarget(args.target, args.k, "displacement", args.why)


def _mask(args, settings):
    """The mask image of a mask-ROI run (None for another ROI): `metrology.run_mask`'s rule, in this command's words."""
    from kdic.metrology import run_mask
    rule = "the floor uses exactly the run's settings, and a mask ROI needs the run's mask image (D-64c; KR-202)"
    if getattr(args, "mask", None) is not None and (settings.roi is None or settings.roi.kind != "mask"):
        raise Refused(rule, "--mask given, but the run's ROI is not a mask", "leave --mask out for this run")
    try:
        return run_mask.mask_of_run(Path(args.settings).parent, settings.to_dict(), getattr(args, "mask", None))
    except run_mask.MaskRefused as exc:
        raise Refused(rule, exc.cause, run_mask.FIX, "run k-dic noise-floor again with --mask PATH") from exc


def _out(out, images) -> Path:
    target = Path(out)
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise Refused("output folder", f"{target} exists and is not empty", "name a new or empty folder with --out")
    t = target.resolve()
    for parent in {Path(i).resolve().parent for i in images}:
        if t == parent or parent in t.parents:
            raise Refused("output folder", f"{target} lies inside the image folder {parent}",
                          "write the floor folder outside the image folders")
    return target


def floor_folder(args) -> Path:
    """Analyse the static images with the settings, measure the floor and write it; raises Refused or ValueError."""
    import kdic
    from kdic.metrology import floors
    if len(args.static) < 2:
        raise Refused("a noise floor needs at least two static images (KR-202)", f"{len(args.static)} given",
                      "give the floor's reference and at least one more static image")
    settings, target = _settings(args.settings), _target(args)
    mask = _mask(args, settings)
    out = _out(args.out, args.static)
    extra = {} if mask is None else {"roi_mask_image": str(mask)}
    try:
        report = floors.static_floor(args.static, settings, analyse=kdic.analyse, rigour=args.rigour, **extra)
    except floors.FloorError as exc:
        raise Refused("noise floor (KR-202)", str(exc), "give the static images the rule asks for") from exc
    return save_floor(dataclasses.replace(report, target=target), out).parent


def run(args) -> int:
    try:
        out = floor_folder(args)
    except Refused as exc:
        print(f"k-dic noise-floor: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"k-dic noise-floor: failed: {exc}", file=sys.stderr)
        return EXIT_FAILED
    print(f"k-dic noise-floor: wrote {out}")
    from kdic.metrology.vsg import EQUAL_SCALES  # the strain parts refused under unequal scales (ruling 105 (b) (3))
    for lab in load_floor(out).labels:
        if EQUAL_SCALES in lab:
            print(f"k-dic noise-floor: {lab}")
    return 0
