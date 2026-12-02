"""The `k-dic analyse` options of the robust profile (TRAIN8 unit RQ8 (d); D-166, D-167).

Provenance: written by the RQ8 builder from the unit's brief of 11 Nov 2026 and `commands/_analyse_options.py`'s
form; no third-party code. A leading underscore, so `commands.discover()` skips it.

- `--robust` and `--profile strict|robust` name the run's profile (`kdic.robust.profile`); with neither the profile
  is the user default, `robust.profile.USER_DEFAULT_PROFILE` (robust; D-167a, unit T8-DEFAULT): the parsed value
  stays None and `k-dic analyse` asks `robust.profile.for_user`. `--profile strict` is the strict profile of before,
  which the known-answer verification names.
- `--keep subset,step,reference`: the settings the robust profile's preflight must not change. It changes only a
  setting that is at its default, so a value typed at its default (`--subset 31`) needs `--keep subset` to stay; a
  kept setting gets the origin "user" in the settings' provenance_of_choice (outside the settings_id).
- The robust fields (TRAIN8 integration, unit RQ-MERGE2; D-166: "give results (displacement fields or strain
  fields) even if raw data are bad or imperfect"): a robust run's doubtful points enter no strict strain window, so
  `k-dic strain` alone would leave its strain field thin or empty. `fields_lines` therefore writes unit RQ6's robust
  fields of the finished run folder beside it (`<RUN>-fields`, exactly `k-dic fields RUN` with its defaults:
  displacement in mm when the run has a scale, strain on incomplete windows with its flags and stated sigma). The
  run folder is complete before and is not touched; a refusal or failure there never fails the analysis: it is one
  line that names the command to run. A strict run writes no such folder.
"""
from __future__ import annotations

import argparse
import dataclasses
import warnings
from typing import TYPE_CHECKING

from kdic.robust.profile import PROFILES, ROBUST, SCHEMA, STRICT

if TYPE_CHECKING:
    from kdic.settings import AnalysisSettings

KEEP = {"subset": "subset", "step": "points", "reference": "reference"}     # the option's word -> the settings field
_SUMMARY = f"robust profile ({SCHEMA}): "


def add(parser: argparse.ArgumentParser) -> None:
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--robust", dest="profile", action="store_const", const=ROBUST,
                       help="the robust profile: measure the images, choose the subset, step and reference you did "
                            "not set, retry weak frames on a fallback ladder, keep doubtful points with a mark, and "
                            "end every frame with a field or a plain sentence (D-166, D-167)")
    which.add_argument("--profile", choices=PROFILES, help="the run's profile by name (--robust is --profile robust); "
                       "without it the robust profile, the default; --profile strict: the strict profile of before, "
                       "which the known-answer verification names")
    parser.add_argument("--keep", metavar="subset,step,reference",
                        help="settings the robust profile must not change (comma list); it changes only a setting "
                             "at its default, so a value typed at its default needs this to stay")


def settings_from(args, settings: AnalysisSettings) -> AnalysisSettings:
    """`settings` with the origin "user" for every setting `--keep` names. Raises ValueError for an unknown name."""
    if args.keep is None:
        return settings
    names = [t.strip() for t in args.keep.split(",") if t.strip()]
    bad = [n for n in names if n not in KEEP]
    if bad or not names:
        raise ValueError(f"--keep: {bad or args.keep!r} is not a setting the robust profile chooses; fix: give a comma "
                         f"list of {', '.join(KEEP)}")
    origins = {**dict(settings.provenance_of_choice), **{KEEP[n]: "user" for n in names}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dataclasses.replace(settings, provenance_of_choice=tuple(origins.items()))


def report(result, settings: AnalysisSettings | None = None) -> list[str]:
    """The lines `k-dic analyse` prints for the run's profile: a robust run's profile, what the robust profile filled
    (`filled_lines`), the preflight's advice and the summary; a strict run's profile alone (every run prints its
    profile, unit T8-DEFAULT; D-167a)."""
    record = result.blocks.get("robust")
    if record is None:
        return [f"profile {STRICT}"]
    from kdic.robust import summary  # noqa: PLC0415  (only a robust run imports it)
    return [f"profile {record['profile']}", *filled_lines(result, settings)] + summary.printed(record)


def filled_lines(result, settings: AnalysisSettings | None = None) -> list[str]:
    """"settings: ..." for each sentence of the robust record's "filled" (what the run's fill set, unit T8-ENTRY);
    a record without it (made before T8-ENTRY): `settings_lines(settings)`; a strict result: []."""
    record = result.blocks.get("robust")
    if record is None:
        return []
    if "filled" not in record:
        return settings_lines(settings)
    return [f"settings: {line}" for line in record["filled"]]


def settings_lines(settings: AnalysisSettings | None) -> list[str]:
    """"settings: ..." for each engine option the robust profile filled in `settings` (`robust.profile.fill`;
    MERGE3R's W5); [] without settings."""
    from kdic.robust.profile import fill  # noqa: PLC0415
    return [] if settings is None else [f"settings: {line}" for line in fill(settings)[1]]


def _gap_lines(strain: dict) -> list[str]:
    """The fields' lines about frames on a wider window or without strain (`post.strain_gaps`, FIX-STRAIN2)."""
    from kdic.post.strain_gaps import lines  # noqa: PLC0415
    return lines(strain)


def fields_lines(result) -> list[str]:
    """Write the robust fields of a robust run's folder beside it and return the lines `k-dic analyse` prints for
    them (module docstring); [] for a strict run or a result without a run folder."""
    run = result.blocks.get("run_folder")
    if result.blocks.get("robust") is None or run is None:
        return []
    from kdic.commands import fields  # noqa: PLC0415  (only a robust run imports it)
    args = argparse.Namespace(out=None, window=fields.DEFAULT_WINDOW, min_points=None, measure=None,
                              no_outliers=False, fill=False, scale=None, maps=None, format=",".join(fields.FORMATS))
    try:
        out, doc = fields.fields_folder(run, args)
    except Exception as exc:  # noqa: BLE001  (the run is complete: nothing after it may fail the analysis)
        why = (str(exc).splitlines() or [""])[0] or type(exc).__name__
        return [f"fields: the robust fields were not written ({why}); to make them, run: k-dic fields {run}"]
    strain = doc["strain"]
    return [f"fields: displacement in {doc['displacement']['statement']}",
            "fields: strain " + (strain["label"] if strain["state"] == "computed"
                                 else f"not computed: {strain['reason']}"),
            *(f"fields: {line}" for line in _gap_lines(strain)),
            f"fields: wrote {out} (every doubtful, outlying or incomplete value carries its flag)"]


def printer(profile: str | None):
    """The `progress` callable of `k-dic analyse`: under the robust profile it prints each photo's progress line
    (`kdic.robust.progress`, unit FIX-STATIC, ruling 240 D4) as the run goes and ignores every other event; None
    under the strict profile, whose run is then called exactly as before."""
    from kdic.robust import profile as robust_profile  # noqa: PLC0415
    if not robust_profile.is_robust(profile):
        return None
    from kdic.robust.progress import PhotoProgress  # noqa: PLC0415

    def show(event) -> None:
        if isinstance(event, PhotoProgress):
            print(f"progress: {event.line}", flush=True)
    return show


def is_summary(warning: str) -> bool:
    """True for a run warning that is a line of the robust summary (`report` prints those)."""
    return warning.startswith(_SUMMARY)
