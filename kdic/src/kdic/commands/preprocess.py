"""`k-dic preprocess CONFIG IMAGE ...`: check a preprocessing file against images, print what it does, write the
record on request, or export the grey images for lens calibration (spec 003 FR-026, FR-036; contract §8, §8.1).

Provenance: written by lane PREP builder A from spec 003 and its contract (specification level); no third-party
code. Exit codes as `k-dic report`: 0 done, 1 failed (a missing file, an unreadable image), 3 refused (each
refusal sentence on stderr). Without `--export-grey` no image file is written; `--record` writes a new file only,
never into an input image's folder or a sealed record (FR-030), and refuses before anything is written.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

from kdic.image.grey_export import export_grey, place_refusals
from kdic.image.preprocess import (
    PreprocessConfig, PreprocessRefused, load_preprocess_config, preprocess_record, preprocess_series,
    preprocess_settings, saturation_masks,
)
from kdic.io.arw_tags import ArwRefusedError
from kdic.io.heldout import HeldOutImageError, HeldOutListError
from kdic.io.images import MixedBitDepthError, UnsupportedImageError, read_series
from kdic.report.preprocess_section import preprocessing_section
from kdic.settings import AnalysisSettings

COMMAND = "preprocess"
API = ("PreprocessConfig", "load_preprocess_config", "preprocess_series", "preprocess_record", "preprocess_settings",
       "PreprocessRefused", "saturation_masks", "export_grey")
HELP = "check a preprocessing file (TOML or JSON) against images, print the operations, write the record"
EXIT_FAILED, EXIT_REFUSED = 1, 3
_ = (PreprocessConfig, preprocess_settings, saturation_masks)       # public through API


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help=HELP)
    p.add_argument("config", help="a kdic-preprocess-config/1 file (.toml or .json)")
    p.add_argument("images", nargs="+", help="the images in run order (frame 0 is the reference)")
    p.add_argument("--record", metavar="PATH", help="write the record (kdic-preprocess/1) to a new file")
    p.add_argument("--allow-mixed-depth", action="store_true", help="confirm a mix of bit depths at reading")
    p.add_argument("--json", action="store_true", help="print the record as JSON instead of the report lines")
    p.add_argument("--export-grey", metavar="FOLDER",
                   help="write the reader's grey images of a7 II RAW files into a new folder (lens calibration)")


def _export(series, config, folder) -> int:
    prov = export_grey(series, config, folder)
    print(f"k-dic preprocess: grey export ({prov['method']}: {prov['rule']}; grid {prov['grid']}, cell centre "
          f"{prov['centre']}; full frame {prov['full_frame_shape'][0]} x {prov['full_frame_shape'][1]}) in {folder}")
    for f in prov["frames"]:
        print(f"  {f['file']}: from {f['name']} (sha256 {f['input_sha256']}); {f['saturated_pixels']} saturated")
    return 0


def _record_refusals(path, series) -> list[str]:
    """Why the record cannot go to `path`: an existing file, an image folder or a sealed record (FR-030)."""
    bad = [f"{path} exists; a record is never overwritten"] if Path(path).exists() else []
    return bad + [f"{cause}; fix: {fix}" for cause, fix in place_refusals(series, Path(path).parent, f"record {path}")]


def _prepare(args, config, series) -> int:
    refusals = _record_refusals(args.record, series) if args.record else []
    for text in refusals:
        print(f"k-dic preprocess: refused: {text}", file=sys.stderr)
    if refusals:
        return EXIT_REFUSED
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                  # every warning is in the record and printed below
        out = preprocess_series(series, config)
    record = preprocess_record(config, out)
    if args.record:
        with open(args.record, "x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(record, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    if args.json:
        print(json.dumps(record, ensure_ascii=False, indent=1, sort_keys=True))
    else:
        settings = AnalysisSettings(image_filtering=out.image_filtering)
        print(f"k-dic preprocess: {Path(args.config).name} on {len(series.images)} images")
        print(preprocessing_section(settings, record))
        if args.record:
            print(f"Record written: {args.record}")
    return 0


def run(args) -> int:
    try:
        config = load_preprocess_config(args.config)
        series = read_series(args.images, allow_mixed_depth=args.allow_mixed_depth)
        if args.export_grey:
            return _export(series, config, args.export_grey)
        return _prepare(args, config, series)
    except PreprocessRefused as exc:
        for line in str(exc).splitlines():
            print(line, file=sys.stderr)
        return EXIT_REFUSED
    except (MixedBitDepthError, HeldOutImageError, ArwRefusedError) as exc:
        print(f"k-dic preprocess: refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except (FileNotFoundError, UnsupportedImageError, OSError, ValueError, HeldOutListError) as exc:
        print(f"k-dic preprocess: {exc}", file=sys.stderr)
        return EXIT_FAILED
