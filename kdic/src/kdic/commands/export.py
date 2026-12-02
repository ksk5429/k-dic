"""`kdic.export_result`, `kdic.load_result` and `k-dic export`: a run's result as CSV, NPZ or HDF5 (plan S7; KR-110;
spec 002 FR-024), and as the DIC Challenge files (plan S7b track W; KR-061).

Provenance: written by the S7 interface builder (step I0) and the S7 track C builder from plans/S7_LAB_TRACKS.md
section 1 (specification level); no third-party code. The functions live in `kdic.io.export`; this module registers
them and the CLI command (ARCH 3 registry). A signature change is the lead's, announced by notes file.

`k-dic export RUN` reads the run's canonical record, result_refresults2.npz, after checking that the folder is
complete and that the file still has the sha256 its manifest lists, and writes it in the asked format with
`kdic.io.export.write_arrays`: the same bytes (NPZ, CSV) or the same arrays (HDF5) as `kdic.export_result` of the
run's result with the run's image paths.

`--format challenge2 | challenge1` (plan S7b track W, W-g; lead rulings 53 1.9 (h), 58 1.21 (c)) write the record
through `kdic.io.challenge`'s writers: `--frame N` is an image number 1..F, refused outside it in the writers' words
(default: the last frame that is not the floor frame); `--static A B` is the run's static pair, and the frame whose
image has B's sha256 is the floor frame. Without it, challenge2 of a run with more than one frame is refused with the
fix "run with --static" (lead ruling 118 (b), KR-061 (a): the noise column would hold no value); a one-frame run has
no frame to pair, so its noise-floor column is NaN, "no floor frame" (D-103). `--quantity v | dv_dy` (challenge2) and
`--grid` (challenge1) are required there and refused elsewhere. The header's settings_id and result_digest are the
run's own (its record and its provenance.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kdic.io.export import FORMATS, export_result, load_result, write_arrays  # noqa: F401  (registered through API)
from kdic.io.runstore import MANIFEST, run_error, sha256_file
from kdic.io.schema import load_npz

COMMAND = "export"
API = ("export_result", "load_result")
HELP = ("write a run's result as CSV, NPZ (kdic-refresults/2), HDF5, MAT (v5 \"mat\", v7.3 \"mat73\") or a DIC "
        "Challenge file (\"challenge2\" line cut, \"challenge1\" 5 px grid)")
EXIT_FAILED = 1
CHALLENGE = ("challenge2", "challenge1")
_ONLY = {"frame": CHALLENGE, "static": CHALLENGE, "quantity": ("challenge2",), "grid": ("challenge1",)}


def add_parser(sub) -> None:
    from kdic.io.challenge import DICC1_GRIDS, QUANTITIES  # noqa: PLC0415
    p = sub.add_parser(COMMAND, help=HELP, description=HELP)
    p.add_argument("run", metavar="RUN", help="a complete run folder of `k-dic analyse`")
    p.add_argument("--format", required=True, choices=(*FORMATS, *CHALLENGE), help="file format")
    p.add_argument("--out", required=True, metavar="FILE", help="a new file (never rewritten)")
    hide = argparse.SUPPRESS                   # absent unless given: a CSV, NPZ, HDF5 or MAT call parses as before
    p.add_argument("--frame", type=int, default=hide, metavar="N",
                   help="challenge: the image number 1..F (default: the last frame that is not the floor frame)")
    p.add_argument("--static", nargs=2, default=hide, metavar=("A", "B"),
                   help="challenge: the run's static pair; the frame of image B is the noise-floor frame")
    p.add_argument("--quantity", choices=tuple(QUANTITIES), default=hide, help="challenge2: v (px) or dv_dy ([-])")
    p.add_argument("--grid", choices=tuple(DICC1_GRIDS), default=hide, metavar="GRID",
                   help="challenge1: the 5 px output grid; a wrong value is refused and the refusal lists the valid "
                        "names")


def _listed(run: Path, name: str) -> Path:
    listed = json.loads((run / MANIFEST).read_text(encoding="utf-8"))["files"].get(name)
    if listed is None or listed != sha256_file(run / name):
        raise ValueError(f"{run / name} does not match the sha256 its manifest lists; results are never rewritten")
    return run / name


def _record(run: Path) -> Path:
    from kdic.commands.analyse import RESULT_FILES, run_state  # noqa: PLC0415  (one command module per feature)
    state = run_state(run)
    if state != "complete":
        reason = run_error(run)                          # the run's own recorded reason (CRIT-3)
        why = f" (its analysis ended in an error: {reason})" if reason else ""
        raise ValueError(f"run folder {run} is {state}{why}; only a complete run folder (with {MANIFEST}) is exported")
    return _listed(run, RESULT_FILES["npz"])


def _result(run: Path, arrays):
    """The record as a DisplacementResult with the run's settings_id and result_digest (the writers' header)."""
    from kdic.result import DisplacementResult  # noqa: PLC0415
    meta = json.loads(str(arrays["meta_json"][()]))
    digest = json.loads(_listed(run, "provenance.json").read_text(encoding="utf-8"))["outputs"]["result_digest"]
    fp = {k: arrays[k] for k in ("sf_dudx", "sf_dudy", "sf_dvdx", "sf_dvdy") if k in arrays}
    blocks = {"settings": {"settings_id": meta["provenance"]["settings_id"]}, "result_digest": digest,
              "subset": meta["parameters"]["effective"]["subset"],
              "grid": {"shape": meta["inputs"]["staging"]["original_shape"]}}   # (h, w): challenge2's whole row
    return DisplacementResult(x=arrays["x"], y=arrays["y"], images=tuple(arrays["images"].tolist()),
                              image_sha256=tuple(arrays["image_sha256"].tolist()), frame_index=arrays["frame_index"],
                              pair_ref_index=arrays["pair_ref_index"], u=arrays["u"], v=arrays["v"],
                              zncc=arrays["zncc"], status=arrays["status"], iterations=arrays["iterations"],
                              blocks=blocks, **fp)


def _floor_frame(result, static) -> int | None:
    """The image number 1..F whose image has the sha256 of the static pair's second image B, or None."""
    if static is None:
        return None
    want = sha256_file(static[1])
    hits = [k + 1 for k, i in enumerate(result.frame_index) if result.image_sha256[int(i)] == want]
    if len(hits) != 1:
        what = "not an image" if not hits else "more than one image"
        raise ValueError(f"--static image {static[1]} is {what} of the run's frames 1..{result.n_frames}; fix: give "
                         "the run's own static pair (k-dic analyse --static A B)")
    return hits[0]


def _challenge(args, arrays) -> Path:
    from kdic.io import challenge as ch  # noqa: PLC0415
    fmt, given = args.format, vars(args)
    need = "quantity" if fmt == "challenge2" else "grid"
    if need not in given:
        raise ValueError(f"--format {fmt} needs --{need}")
    result = _result(Path(args.run), arrays)
    floor = _floor_frame(result, given.get("static"))
    if fmt == "challenge2" and floor is None and result.n_frames > 1:
        raise ValueError(f"challenge2: no floor pair: the run has {result.n_frames} frames, and without its static "
                         "pair the noise-floor column would hold no value; fix: run with --static A B (the run's "
                         "static pair; the frame of image B is the noise-floor frame) so the noise columns exist")
    frame = given.get("frame")
    if frame is None:
        frames = [k for k in range(1, result.n_frames + 1) if k != floor]
        if not frames:
            raise ValueError(f"{fmt}: the run's only frame is the floor frame; fix: give --frame N")
        frame = frames[-1]
    if fmt == "challenge1":
        return ch.write_challenge1(args.out, result, grid=ch.DICC1_GRIDS[args.grid], frame=frame)
    return ch.write_challenge2(args.out, result, frame=frame, columns={"quantity": args.quantity, "floor_frame": floor},
                               header={"Subset": result.blocks["subset"]["size"]})


def run(args) -> int:
    """`k-dic export`: 0 when the file is written (equal to `kdic.export_result` of the run's result, or to the
    Challenge writer's file of the run's record), 1 on bad input."""
    try:
        wrong = [f"--{k}" for k, fmts in _ONLY.items() if k in vars(args) and args.format not in fmts]
        if wrong:
            raise ValueError(f"{', '.join(wrong)}: not an option of --format {args.format}")
        arrays = load_npz(_record(Path(args.run)))
        path = _challenge(args, arrays) if args.format in CHALLENGE else write_arrays(arrays, args.out, args.format)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"k-dic export: {exc}", file=sys.stderr)
        return EXIT_FAILED
    print(f"k-dic export: wrote {path}")
    return 0
