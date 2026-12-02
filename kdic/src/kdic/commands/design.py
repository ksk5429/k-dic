"""`k-dic design --pixels W,H --pitch-um P --focal-mm F (--fov-mm W | --sod-mm D) --f-number N [--dz-mm Z]
[--speed-mm-s V] [--freq-hz F] [--subset S] [--floor-target T]`: the measurement design calculator (KR-205,
KR-085; plan S9 part D). It needs no image and no correlation.

Options beyond the plan's line, each an input or comparison KR-205 or KR-085 names (KR:884, :1752, :1756):
`--rotation-deg` (the expected out-of-plane rotation, warned on), `--expected-qoi` (the user's expected strain,
compared with the false strain), `--feature-mm` (the planned pattern feature size, for the "features below 3 px"
warning) and `--blur-px` (one blur threshold in place of GPG Tip 2.10's three); `--json` prints the
`kdic-design/1` document. Exit codes as `k-dic report`'s: 0 done, 3 refused (an input outside its domain).

Provenance: written from KDIC_REQUIREMENTS.md KR-205 and KR-085 and plans/S8_S9_TRACKS.md section 1 (the command
line); the I0 stub's names are kept. `false_strain` is design.out_of_plane's (one owner, KR-085). No third-party code.
"""
from __future__ import annotations

import json
import sys

from kdic.design.calculator import Design, calculate
from kdic.design.out_of_plane import false_strain

COMMAND = "design"
API = ("measurement_design", "false_strain")
HELP = "measurement design: scale, field of view, depth of field and out-of-plane false strain (KR-205, KR-085)"
EXIT_REFUSED = 3

__all__ = ["COMMAND", "API", "HELP", "add_parser", "run", "measurement_design", "false_strain"]


def measurement_design(**inputs) -> Design:
    """A Design from the camera, lens and test inputs of `k-dic design` (keywords of design.calculator.calculate)."""
    return calculate(**inputs)


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help=HELP, description=(
        "Measurement design before a test (KR-205; GPG2 Appendix B, Examples 2.1 and 2.3, Tips 2.10 and 2.35): "
        "FOV or SOD, image scale, depth of field, pattern feature size, the out-of-plane false strain, the "
        "maximum exposure and the image acquisition rate. Lengths in mm, strains in microstrain."))
    p.add_argument("--pixels", required=True, metavar="W,H", help="detector pixel count, width and height")
    p.add_argument("--pitch-um", required=True, type=float, metavar="P", help="pixel pitch in um")
    p.add_argument("--focal-mm", required=True, type=float, metavar="F", help="lens focal length in mm")
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--fov-mm", type=float, metavar="W", help="field-of-view width in mm (gives the SOD, Eqn. B.2)")
    where.add_argument("--sod-mm", type=float, metavar="D", help="stand-off distance in mm (gives the FOV, Eqn. B.1)")
    p.add_argument("--f-number", required=True, type=float, metavar="N", help="aperture f-number (DOF, Eqn. B.3)")
    p.add_argument("--dz-mm", type=float, metavar="Z",
                   help="expected out-of-plane translation in mm, positive away from the camera (KR-085)")
    p.add_argument("--rotation-deg", type=float, metavar="R", help="expected out-of-plane rotation in degrees")
    p.add_argument("--speed-mm-s", type=float, metavar="V", help="test-piece speed in mm/s (exposure, rate)")
    p.add_argument("--freq-hz", type=float, metavar="F", help="oscillation frequency in Hz (acquisition rate)")
    p.add_argument("--subset", type=int, metavar="S", help="subset size in px (half-subset inter-frame motion)")
    p.add_argument("--floor-target", type=float, metavar="T", help="strain noise-floor target in microstrain")
    p.add_argument("--expected-qoi", type=float, metavar="Q", help="expected strain QOI in microstrain")
    p.add_argument("--feature-mm", type=float, metavar="L", help="planned pattern feature size in mm")
    p.add_argument("--blur-px", type=float, metavar="B",
                   help="one motion-blur threshold in px (default: GPG Tip 2.10's 0.01, 0.1 and 0.3 px)")
    p.add_argument("--json", action="store_true", help="print the kdic-design/1 document")


def _pixels(text: str) -> tuple[int, int]:
    parts = text.split(",")
    if len(parts) != 2 or not all(s.strip().isdigit() for s in parts):
        raise ValueError(f"--pixels must be W,H (two whole numbers), got {text!r}")
    return int(parts[0]), int(parts[1])


def run(args) -> int:
    try:
        design = measurement_design(
            pixels=_pixels(args.pixels), pitch_um=args.pitch_um, focal_mm=args.focal_mm, f_number=args.f_number,
            fov_mm=args.fov_mm, sod_mm=args.sod_mm, dz_mm=args.dz_mm, rotation_deg=args.rotation_deg,
            speed_mm_s=args.speed_mm_s, freq_hz=args.freq_hz, subset=args.subset, floor_target=args.floor_target,
            expected_qoi=args.expected_qoi, feature_mm=args.feature_mm, blur_px=args.blur_px)
    except ValueError as exc:
        print(f"k-dic design: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(design.to_dict(), indent=2, sort_keys=True) if args.json else design.text())
    return 0
