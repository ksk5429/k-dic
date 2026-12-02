"""`k-dic bias [--static FLOOR_RUN] [--times CSV] [--out-of-plane RUN --dz LIST] [--expected-dz MM --standoff MM]
[--rigid RUN... --stage CSV] --out DIR`: the bias ledger, saved as kdic-bias/1 (KR-203; plan S8 track A, A6-A9).

A user and dev command: at S10 no job hands it stage positions or any other input derived from truth
(STAGE_B_SEAMS J11; ruling 24 item 6).

Provenance: I0 stub written by the S8 I0 agent from plans/S8_S9_TRACKS.md sections 1 and 2; the facade and command
written by the S8 track A builder from section 1, A6-A8 and the kdic-bias/1 contract; no third-party code. Run
folders are read through `commands.calibrate.load_folder` (track B's reader of a run's canonical record).

Every item of records.BIAS_ITEMS is listed, NOT_EVALUATED with its reason unless its input is given: drift from the
static floor run (one time per floor frame from --times, else the frame index); the S-curve from a budget and the
low-pass item from a VSG study (facade only: the CLI line of plan section 1 has no option for them); out-of-plane
MEASURED from --out-of-plane with one dZ per frame, else ESTIMATED from --expected-dz and --standoff through S9 D's
`false_strain` (KR-085) against the static floor; lens distortion from --rigid runs and --stage offsets. Exit codes:
0 done, 1 failed, 3 refused.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

COMMAND = "bias"
API = ("bias_check",)
HELP = "write the bias ledger of a measurement (KR-203)"
EXIT_FAILED, EXIT_REFUSED = 1, 3

__all__ = ["COMMAND", "API", "HELP", "add_parser", "run", "bias_check"]


def _floor(static):
    if static is None:
        return None
    import warnings

    from kdic.metrology import floors
    from kdic.settings import AnalysisSettings, GPGRuleWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)
        settings = AnalysisSettings.from_document(static.blocks["settings"])
    return floors.floor_from_result(settings, static).floor


def _items(*, static=None, times=None, ultimate=None, vsg=None, out_of_plane=None, dz_mm=None, expected_dz_mm=None,
           standoff_mm=None, rigid=None) -> tuple[dict, dict]:
    """(items, details) of the given inputs; the others stay out (the ledger fills them NOT_EVALUATED)."""
    from kdic.metrology import bias
    items, details, floor = {}, {}, _floor(static)
    if static is not None:
        fit = bias.drift_fit(static, times)
        items["drift"] = bias.drift(static, times)
        details["drift"] = {"times": list(fit.times), "slope": fit.slope, "se": fit.se,
                            "thirds": {c: None if t is None else [list(t[0]), list(t[1])] for c, t in fit.thirds.items()}}
    if ultimate is not None:
        items["interpolation_s_curve"] = bias.s_curve_item(ultimate)
    if vsg is not None:
        items["lowpass_vsg"] = bias.lowpass_vsg(vsg)
    if out_of_plane is not None:
        items["out_of_plane"], f = bias.out_of_plane(out_of_plane, dz_mm)
        details["out_of_plane"] = {"dz_mm": list(f.dz_mm), "dilation": [float(d) for d in f.dilation],
                                   "slope_per_mm": f.slope_per_mm, "se_slope_per_mm": f.se_slope_per_mm,
                                   "standoff_mm": f.standoff_mm}
    elif expected_dz_mm is not None:
        items["out_of_plane"] = bias.predicted_oop_bias(expected_dz_mm, standoff_mm, floor)
        details["out_of_plane"] = {"expected_dz_mm": float(expected_dz_mm), "standoff_mm": float(standoff_mm)}
    if rigid is not None:
        k1 = None if floor is None else floor.displacement_summary(1)
        items["lens_distortion"], f = bias.lens_distortion(rigid.runs, rigid.stage, floor_k1=k1)
        details["lens_distortion"] = {"residual_rms": f.residual_rms, "residual_max": f.residual_max,
                                      "ratio_to_floor": f.ratio_to_floor, "n_points": f.n_points,
                                      "per_run_rms": list(f.per_run_rms)}
    return items, details


def bias_check(*, static=None, times=None, ultimate=None, vsg=None, out_of_plane=None, dz_mm=None,
               expected_dz_mm=None, standoff_mm=None, rigid=None):
    """A records.BiasLedger: every item NOT_EVALUATED with its reason unless its input is given. static: the floor
    run's DisplacementResult; ultimate: a kdic-budget/1 document; vsg: a built VSGStudy (kdic.metrology.vsg_study);
    rigid: a metrology.bias.RigidInput."""
    from kdic.metrology import bias
    if expected_dz_mm is not None and standoff_mm is None:
        raise ValueError("--expected-dz needs --standoff (KR-085: the false strain depends on the stand-off)")
    return bias.ledger(**_items(static=static, times=times, ultimate=ultimate, vsg=vsg, out_of_plane=out_of_plane,
                                dz_mm=dz_mm, expected_dz_mm=expected_dz_mm, standoff_mm=standoff_mm, rigid=rigid)[0])


# ------------------------------------------------------------------ the command
def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help=HELP, description=HELP)
    p.add_argument("--static", metavar="FLOOR_RUN", help="the run folder of k-dic analyse on a static series")
    p.add_argument("--times", metavar="CSV", help="one time per floor frame (a header line is allowed)")
    p.add_argument("--out-of-plane", dest="out_of_plane", metavar="RUN", help="a run of out-of-plane images")
    p.add_argument("--dz", metavar="LIST", help="the applied dZ per frame of --out-of-plane, mm, comma separated")
    p.add_argument("--expected-dz", dest="expected_dz", type=float, metavar="MM", help="the expected dZ, mm")
    p.add_argument("--standoff", type=float, metavar="MM", help="the stand-off distance, mm")
    p.add_argument("--rigid", nargs="+", metavar="RUN", help="rigid-translation run folders (KR-203 (b))")
    p.add_argument("--stage", metavar="CSV", help="one stage offset x,y px per --rigid run")
    p.add_argument("--out", required=True, metavar="DIR", help="a new folder for bias.json")


def _numbers(path, columns: int):
    import numpy as np
    rows = [line.split(",") for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    try:
        float(rows[0][0])
    except (ValueError, IndexError):
        rows = rows[1:]                                       # a header line
    return np.array([[float(c) for c in r[:columns]] for r in rows]).reshape(len(rows), columns)


def _sha(path) -> str | None:
    return None if path is None else hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bias_folder(args) -> Path:
    """Read the inputs, build the ledger and write bias.json and manifest.json; raises Refused or ValueError."""
    from kdic.commands.calibrate import Refused, load_folder
    from kdic.metrology import bias, floors_io
    from kdic.release import release_identity
    nxt = "run k-dic bias again"
    if args.expected_dz is not None and args.standoff is None:
        raise Refused("KR-085's false strain needs the stand-off", "--expected-dz without --standoff",
                      "give --standoff MM with --expected-dz", nxt)
    if bool(args.rigid) != bool(args.stage):
        raise Refused("KR-203 (b) fits rigid translations to their stage offsets", "--rigid without --stage or "
                      "--stage without --rigid", "give --rigid RUN... together with --stage CSV", nxt)
    if bool(args.out_of_plane) != bool(args.dz):
        raise Refused("KR-203 (c) needs the applied dZ of every out-of-plane image", "--out-of-plane without --dz "
                      "or --dz without --out-of-plane", "give --out-of-plane RUN together with --dz LIST", nxt)
    static = None if args.static is None else load_folder(args.static, "floor")
    oop = None if args.out_of_plane is None else load_folder(args.out_of_plane)
    runs = [load_folder(r) for r in args.rigid or ()]
    target = Path(args.out)
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise Refused("output folder", f"{target} exists and is not empty", "name a new or empty folder with --out",
                      nxt)
    for folder in [args.static, args.out_of_plane, *(args.rigid or ())]:
        if folder is not None and (target.resolve() == Path(folder).resolve() or
                                   Path(folder).resolve() in target.resolve().parents):
            raise Refused("output folder", f"{target} lies inside the run folder {folder} (results are never "
                          "rewritten)", "write the bias folder outside the run folders", nxt)
    times = None if args.times is None else _numbers(args.times, 1)[:, 0]
    if times is not None and static is not None and times.size != static.n_frames:
        raise Refused("drift is fitted against one time per floor frame (KR-203 (a))", f"{times.size} times for "
                      f"{static.n_frames} floor frames", "give one time per floor frame in --times", nxt)
    dz = None if args.dz is None else [float(x) for x in args.dz.split(",")]
    rigid = None if not runs else bias.RigidInput(tuple(runs), _numbers(args.stage, 2))
    items, details = _items(static=static, times=times, out_of_plane=oop, dz_mm=dz, expected_dz_mm=args.expected_dz,
                            standoff_mm=args.standoff, rigid=rigid)
    ledger = bias.ledger(**items)
    doc = {"schema": "kdic-bias/1", "release": release_identity(),
           "inputs": {"static_floor_run": None if static is None else static.blocks["run"],
                      "static_floor_noise_source": None if static is None else static.blocks["noise_source"],
                      "times_csv_sha256": _sha(args.times), "out_of_plane_run": None if oop is None else
                      oop.blocks["run"], "dz_mm": dz, "expected_dz_mm": args.expected_dz, "standoff_mm": args.standoff,
                      "rigid_runs": [r.blocks["run"] for r in runs], "stage_csv_sha256": _sha(args.stage),
                      "vsg_study_sha256": None, "budget_sha256": None},
           "items": [{"name": i.name, "status": i.status, "value": i.value, "se": i.se, "dataset": i.dataset,
                      "reason": i.reason, "details": details.get(i.name, {})} for i in ledger.items],
           "caveat": ledger.caveat, "ledger_id": ledger.ledger_id}
    return floors_io.write_document(target, "bias", doc).parent


def run(args) -> int:
    from kdic.commands.calibrate import Refused
    try:
        out = bias_folder(args)
    except Refused as exc:
        print(f"k-dic bias: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"k-dic bias: failed: {exc}", file=sys.stderr)
        return EXIT_FAILED
    print(f"k-dic bias: wrote {out}")
    return 0
