"""``kdic-acquire exposure-check``: the glare and exposure check (X2-GLARE, D-167f) on a captured image or on a
short test series, before the specimen is loaded. It reads files only: no device is opened and nothing is written.

``path`` is one camera file (an a7 II ARW, or the simulated camera's TIFF), a record folder (its camera/img_*
files) or any folder of such files. ``--roi x,y,width,height`` is the specimen's region in analysis pixels; a
record whose plan names an ``exposure_region`` is judged on that one when no ``--roi`` is given.

Exit codes: 0 the images were checked (whatever their status: the check never blocks); 1 refused (a bad ``--roi``);
2 no image was found or none could be read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import exposure
from .cli_out import _print
from .refusal import refuse

SUFFIXES = (".arw", ".tif", ".tiff")
ROI_FIX = "Give the region as four whole numbers, for example --roi 1479,901,90,628 (x, y, width, height)."


def parse_roi(text: str | None) -> tuple[int, int, int, int] | None:
    if text is None:
        return None
    try:
        x, y, w, h = (int(part) for part in text.split(","))
    except ValueError:
        raise refuse("R-FORM", f"--roi {text!r} is not x,y,width,height in whole analysis pixels",
                     fix=ROI_FIX) from None
    if x < 0 or y < 0 or w < 1 or h < 1:
        raise refuse("R-FORM", f"--roi {text!r} needs x and y from 0 and a width and height from 1", fix=ROI_FIX)
    return x, y, w, h


def images(path: Path) -> list[Path]:
    """The camera files to check: the file itself, or a folder's (a record's camera/) img_* files, in name order;
    every camera file of the folder when none is named img_*."""
    if path.is_file():
        return [path]
    folder = path / "camera" if (path / "camera").is_dir() else path
    if not folder.is_dir():
        return []
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)
    return [p for p in files if p.name.startswith("img_")] or files


def plan_region(path: Path) -> tuple[int, int, int, int] | None:
    """The exposure_region of a record's plan.json, or None (no record, no plan, no region)."""
    try:
        region = json.loads((path / "plan.json").read_text(encoding="utf-8")).get("exposure_region")
        return None if region is None else tuple(int(v) for v in region)
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _pc(share: float) -> str:
    return f"{100 * share:.1f} %"


def detail_lines(report: dict) -> list[str]:
    """The numbers under an image's sentence: the judged area first, then the frame when a region was judged."""
    out = []
    for label in ("region", "frame"):
        s = report.get(label)
        if s is None:
            continue
        colours = ", ".join(f"{name} {_pc(v)}" for name, v in s["colours"].items())
        channels = ", ".join(f"{name} {_pc(c['near_white'])}" for name, c in s["channels"].items())
        c, g = s["clusters"], s["gradient"]
        light = ("not measured" if g["p95_over_p5"] is None
                 else f"p95/p5 {g['p95_over_p5']:.1f}, falling {g['direction']}")
        out.append(f"    {label} (x {s['x']}, y {s['y']}, {s['width']} x {s['height']}): at or near white {colours} "
                   f"({channels}); whole cells {_pc(s['all'])}; clipped clusters {c['n']}, of {c['patch_min_cells']} "
                   f"px or more {c['n_patches']}, largest {c['largest_cells']} px ({c['kind']}); light {light}; dark "
                   f"share {_pc(s['dark_share'])}")
    if "region_note" in report:
        out.append(f"    note: {report['region_note']}")
    return out


def cmd_exposure_check(a: argparse.Namespace) -> int:
    path = Path(a.path)
    region = parse_roi(a.roi)
    if region is None and path.is_dir():
        region = plan_region(path)
    files = images(path)
    if not files:
        _print(f"{path}: no camera file found (an ARW or TIFF file, or a folder or record holding them)")
        return 2
    rows = [(p.name, exposure.check_file(p, region)) for p in files]
    series = exposure.summary(rows)
    if a.json:
        _print(json.dumps({"path": str(path), "region": region, "images": [dict(r, file=n) for n, r in rows],
                           "series": series}, indent=2))
    else:
        for name, report in rows:
            _print(f"{name}: {report['status']}: {report['advice']}")
            for line in detail_lines(report):
                _print(line)
        if len(rows) > 1:
            counts = ", ".join(f"{n} {k}" for k, n in series["counts"].items() if n)
            _print(f"series of {series['n_images']} images: {series['status']} ({counts}); worst "
                   f"{series['worst_image']}: {series['advice']}")
    return 2 if series["status"] == exposure.NOT_CHECKED else 0
