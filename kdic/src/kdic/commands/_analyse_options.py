"""The `k-dic analyse` options of plan S7b and the one parser of an analyse option list (plan S7b section 2, I0 item
4; S10R R-02; STAGE_B_SEAMS J4, P7, P9).

Provenance: written by the S7b I0 agent from plans/S7B_TRACKS.md sections 1-2 and plans/STAGE_B_SEAMS.md J2, J4 and
P9 (specification level); no third-party code. A leading underscore, so `commands.discover()` skips it. Written
complete at I0; after I0 the integrator's, and other lanes' option lines follow rule 8's table (PREP's C5
`--preprocess`; X0's one line for the compat options of `commands/_compat_options.py`, track X).

Options, each mapped to its settings field; a value the settings refuse is refused in the settings' own words:
- `--reference` takes partitioned and leapfrog besides single and incremental (`REFERENCES`, on `commands.analyse`'s
  own line), with `--every N` (periodic update), `--auto` (automatic update with `AutoUpdate()`'s defaults) and
  `--leap F` (leapfrog step), and `--average-n N` (an averaged reference, KR-052): GPG row A3. This build runs all of
  them (S7b-2, track R2: `core.reference_schedule.refusal` returns None for every `Reference`); the predictor stream
  refuses the averaged one (P14, `metrology.advisor_stream`).
- `--interpolant-degree D`: `Interpolant(degree=D)` (row A4; the settings refuse 7 and 9).
- `--seed X,Y`, repeatable: `Seeding(positions=...)` in the order given (KR-042 (a), (d)).
- `--strain-method WG|CD|PLS1|PLS3|FE_triangle`, `--strain-window N`, `--strain-measure M`: row A9 as
  `QOIProcessing(quantities="both", ...)`, PLS1 and PLS3 being `StrainMethod("PLS", order=1 | 3)` (STAGE_B_SEAMS J4);
  there is no `--gradient-covariance` option.
- `--residual-field`: the run folder gets residual_field.npz (KR-217's per-pixel image; `FrameContext`).
- `--seed-records`: every `--seed` position is tried after the frame's seed is chosen and documented in the result
  file's meta.seeding (`FrameContext.seed_records`; opt-in by lead ruling 155 (d)(1)); without it the run does one
  seed search and writes no seeding record. The result is bit-equal with and without it.
- `--scale FILE` (TRAIN8 RQ6; D-166c, D-166d; `commands/_scale_options.py`): the image scale of a kdic-scale/1 file
  written by `k-dic scale`, with its source text; not part of the settings_id.
There is no `--job-key`: lead ruling 27 (a) seeds K-DIC's own routines from K-DIC's own key of inputs and settings,
never from the harness's job key (plans/logs/S7B.md, for the lead).
"""
from __future__ import annotations

import argparse
import dataclasses
import re
import warnings
from typing import TYPE_CHECKING, Sequence

from kdic.commands import _compat_options, _scale_options
from kdic.core.frame_context import FrameContext
from kdic.settings import AutoUpdate, GPGRuleWarning, Interpolant, QOIProcessing, Reference, StrainMethod

if TYPE_CHECKING:
    import numpy as np

    from kdic.settings import AnalysisSettings

REFERENCES = ("single", "incremental", "partitioned", "leapfrog")
STRAIN_METHODS = {"WG": ("WG", None), "CD": ("CD", None), "PLS1": ("PLS", 1), "PLS3": ("PLS", 3),
                  "FE_triangle": ("FE_triangle", None)}
_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
_XY = re.compile(rf"\s*({_NUMBER})\s*,\s*({_NUMBER})\s*")
_IMAGE, _OUT = "settings-from-argv.tif", "settings-from-argv"        # placeholders of settings_from_argv


def add(parser: argparse.ArgumentParser) -> None:
    """Add S7b's options to the `k-dic analyse` parser (whose `--reference` line takes `REFERENCES`)."""
    p = parser
    p.add_argument("--every", type=int, metavar="N", help="partitioned reference: update every N frames (KR-050)")
    p.add_argument("--auto", action="store_true", help="partitioned reference: automatic update (KR-050)")
    p.add_argument("--leap", type=int, metavar="F", help="leapfrog reference: step F frames (KR-050)")
    p.add_argument("--average-n", type=int, default=Reference().average_n, metavar="N",
                   help="average the first N static images into the reference (KR-052)")
    p.add_argument("--interpolant-degree", type=int, default=Interpolant().degree, metavar="D",
                   help="B-spline degree of the interpolant, 3 or 5 (GPG row A4)")
    p.add_argument("--seed", action="append", metavar="X,Y", help="a seed position in px, repeatable (KR-042)")
    p.add_argument("--strain-method", choices=tuple(STRAIN_METHODS), help="strain method (GPG row A9, App. C)")
    p.add_argument("--strain-window", type=int, metavar="N", help="strain window in data points (GPG row A9c)")
    p.add_argument("--strain-measure", metavar="M", help="strain measure (GPG row A9b): small, green_lagrange, "
                   "almansi, hencky or gradient")
    p.add_argument("--residual-field", action="store_true",
                   help="write residual_field.npz, the normalised residual per pixel (KR-217)")
    p.add_argument("--seed-records", action="store_true",
                   help="try every --seed position after the frame's seed is chosen and write one document per "
                        "position and frame into the result file's meta.seeding (kdic-seeding/1); the result does "
                        "not move, the run takes longer (lead ruling 155 (d)(1))")
    p.add_argument("--preprocess", metavar="CONFIG", help="a kdic-preprocess-config/1 file (.toml or .json) naming "
                   "a crop only; positions stay in full-frame pixels (PREP C5; lead ruling 153 (d)(2))")
    _compat_options.add(p)                    # --compat, --compat-switch (track X, plan S7b X0)
    _scale_options.add(p)                     # --scale FILE (TRAIN8 RQ6; D-166c, D-166d)


def _seeds(given) -> tuple[tuple[float, float], ...]:
    out = []
    for text in given or ():
        m = _XY.fullmatch(text)
        if m is None:
            raise ValueError(f"seeding (KR-042): the seed position {text!r} is not two numbers X,Y in px; fix: give "
                             "--seed X,Y, for example --seed 120,80, once per seed")
        out.append((float(m.group(1)), float(m.group(2))))
    return tuple(out)


def _qoi(args, current: QOIProcessing) -> QOIProcessing:
    if args.strain_method is None:
        if args.strain_window is not None or args.strain_measure is not None:
            raise ValueError("strain (GPG row A9): --strain-window and --strain-measure need --strain-method; fix: "
                             "add --strain-method WG|CD|PLS1|PLS3|FE_triangle, or leave the strain options out")
        return current
    kind, order = STRAIN_METHODS[args.strain_method]
    return QOIProcessing(quantities="both", strain_method=StrainMethod(kind, order), measure=args.strain_measure,
                         window_points=args.strain_window)


def settings_from(args, settings: AnalysisSettings) -> AnalysisSettings:
    """`settings` with the fields of S7b's options (rows A3, A4, A9 and the seeding row). Raises ValueError (or the
    settings' own TypeError) for a value the settings refuse. The rule-of-thumb warnings were given when `settings`
    was made; S7b's options change no field they read, so they are not given twice."""
    reference = Reference(args.reference, every=args.every, auto=AutoUpdate() if args.auto else None,
                          step=args.leap, average_n=args.average_n)
    interpolant = dataclasses.replace(settings.interpolant, degree=args.interpolant_degree)
    seeding = dataclasses.replace(settings.seeding, positions=_seeds(args.seed))
    qoi = _qoi(args, settings.qoi)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)
        return _scale_options.settings_from(args, _compat_options.settings_from(args, dataclasses.replace(  # X0, RQ6
            settings, reference=reference, interpolant=interpolant, seeding=seeding, qoi=qoi)))


def context_from(args, settings: AnalysisSettings) -> FrameContext:
    """The run's `FrameContext` from the options (`--residual-field`, `--seed-records`)."""
    del settings                          # S7b-2's averaged reference and schedule come from the settings (track R2)
    return FrameContext(residual_field=bool(args.residual_field), seed_records=bool(args.seed_records))


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):        # an option list is refused with a ValueError, never by exiting
        raise ValueError(f"analyse options: {message}; fix: give the setting options as `k-dic analyse` takes them")


def settings_from_argv(argv: Sequence[str]) -> tuple[AnalysisSettings, np.ndarray | None]:
    """(settings, ROI mask image or None) from an analyse option list without images and `--out`, exactly as
    `k-dic analyse` builds them: the same parser (`analyse.add_parser`) and the same mapping (`analyse._cli_settings`,
    then `settings_from`), so the settings_id equals that of the run's settings.json for the same options (a
    `--roi-mask` PNG is read and hashed into the ROI as there). For S8's predictor stream (STAGE_B_SEAMS P7, P9)."""
    from kdic.commands import analyse  # noqa: PLC0415  (analyse imports this module)
    argv = [str(a) for a in argv]
    if any(a == "--out" or a.startswith("--out=") for a in argv):
        raise ValueError("analyse options: an option list holds the setting options only; fix: leave --out out")
    if any(a == "--preprocess" or a.startswith("--preprocess=") for a in argv):   # it needs the images (153 (d)(2))
        raise ValueError("analyse options: --preprocess prepares the images, which an option list does not name; "
                         "fix: leave --preprocess out")
    top = _Parser(prog="k-dic")
    analyse.add_parser(top.add_subparsers(dest="command", parser_class=_Parser))
    args = top.parse_args([analyse.COMMAND, _IMAGE, "--out", _OUT, *argv])
    if args.images != [_IMAGE]:
        raise ValueError(f"analyse options: an option list names no image, got {args.images[1:]}; fix: pass the "
                         "setting options only")
    settings, mask = analyse._cli_settings(args)
    return settings_from(args, settings), mask
