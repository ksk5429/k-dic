"""`k-dic analyse --scale FILE`: the run's image scale from a kdic-scale/1 file of `k-dic scale` (RQ6 (d); D-166c,
D-166d; KR-103).

Provenance: written by the TRAIN8 RQ6 builder from D-166c and D-166d, in the form of track X's
`commands/_compat_options.py` (one `add` line and one `settings_from` line in `commands/_analyse_options.py`); no
third-party code. A leading underscore, so `commands.discover()` skips it.

The scale is not part of the settings_id (settings.py `_NOT_IN_ID`): it changes no displacement, only the units
results are stated in. With it the run's settings, provenance.json, result file and report carry px/mm, its
uncertainty, its source and the source text (`Scale.note`), and every export and figure states displacement in mm.
"""
from __future__ import annotations

import argparse
import dataclasses


def add(parser: argparse.ArgumentParser) -> None:
    """Add `--scale FILE` to the `k-dic analyse` parser."""
    parser.add_argument("--scale", metavar="FILE", help="the image scale: a kdic-scale/1 file written by k-dic scale "
                        "(results are then stated in mm, px beside)")


def settings_from(args, settings):
    """`settings` with the scale of `--scale FILE`; unchanged without the option. ValueError names the option."""
    path = getattr(args, "scale", None)
    if path is None:
        return settings
    from kdic.post.scale_width import load_scale  # noqa: PLC0415
    try:
        return dataclasses.replace(settings, scale=load_scale(path))
    except ValueError as exc:
        raise ValueError(f"--scale {path}: {exc}; fix: give a file written by k-dic scale") from exc
