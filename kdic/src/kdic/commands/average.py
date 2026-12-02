"""`k-dic average IMAGES... --n N --out FILE`: the averaged reference of a static series as a float64 TIFF with its
record (KR-052; PLAN:571; plan S7b section 1), and the public `average_reference` and `hold_average` (KR-052 (a),
(b)).

Provenance: written by the S7b track R2 builder from plans/S7B_TRACKS.md section 1 ("Public API added") and the
Track R2 brief (R2-11) (specification level); no third-party code. The computation is `kdic.image.average` and
`kdic.core.hold`; this module is the command and the API declaration (`commands.discover`, ARCH 3).
"""
from __future__ import annotations

import sys
from pathlib import Path

from kdic.core.hold import hold_average
from kdic.image.average import RECORD_SCHEMA, average_reference
from kdic.release import LABEL

COMMAND = "average"
API = ("average_reference", "hold_average")
HELP = "average N static images into a float64 reference image with its record (KR-052)"
EXIT_FAILED = 1

__all__ = ["average_reference", "hold_average"]


def write_average(images, n: int, out, *, full_scale=None) -> tuple[Path, Path]:
    """Write the average of the first `n` of `images` to `out` (a new float64 TIFF) and its record
    (kdic-reference-average/1) to `out` with the suffix .json; returns the two paths. Refuses an existing file."""
    import json  # noqa: PLC0415

    from kdic.release import release_identity  # noqa: PLC0415
    avg = average_reference(images, n, full_scale=full_scale)
    tif, rec = Path(out), Path(out).with_suffix(".json")
    for p in (tif, rec):
        if p.exists():
            raise FileExistsError(f"{p} exists; k-dic average never overwrites a file; fix: give a new --out")
    tif.parent.mkdir(parents=True, exist_ok=True)
    with open(tif, "xb") as fh:
        fh.write(avg.encoded())
    with open(rec, "x", encoding="utf-8", newline="\n") as fh:
        json.dump(avg.record(release_identity()), fh, ensure_ascii=False, indent=1, sort_keys=True)
    return tif, rec


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help=HELP, description=HELP)
    p.add_argument("images", nargs="+", help="the static images, in order; the first N are averaged")
    p.add_argument("--n", type=int, required=True, metavar="N", help="the number of images to average (N >= 1)")
    p.add_argument("--out", required=True, metavar="FILE", help="the new float64 TIFF (its record: FILE.json)")
    p.add_argument("--full-scale", type=float, metavar="GL", help="grey-level full scale of float images")


def run(args) -> int:
    """`k-dic average`: 0 when both files are written, 1 on bad input (message on stderr)."""
    try:
        tif, rec = write_average(args.images, args.n, args.out, full_scale=args.full_scale)
    except (OSError, ValueError, TypeError) as exc:
        print(f"k-dic average: {exc}", file=sys.stderr)
        return EXIT_FAILED
    import json  # noqa: PLC0415
    doc = json.loads(rec.read_text(encoding="utf-8"))
    print(f"{LABEL}\naveraged reference {tif} ({doc['n']} images; record {rec.name}, {RECORD_SCHEMA})")
    print(doc["noise_note"])
    return 0
