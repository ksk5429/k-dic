# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The noise floor of a run with static images, recorded beside the run (RQ7a item 2; FR-023, D-64c, D-166).

The run measures the floor of the static images with exactly its own settings (`kdic.noise_floor`). That floor used
to live in the session only, so the engine's report, asked for without it, said "noise floor: not measured (no static
images)" of a run that had ten. Now the floor is saved as the engine's own floor folder (`kdic.save_floor`,
kdic-noise-floor/1: floor.json, then manifest.json) at `<run>-noise-floor` beside the run folder, where `k-dic run
--static` puts it and `k-dic report <run> --floor` reads it; a run folder itself is never written into after its
manifest. The report is then asked for with that folder, and the project's journal names it.

When the floor step or its save fails, the run still gives its fields; `note` then says in words that the report
does not hold the floor, so that its "no static images" line is never read as true.
"""
from __future__ import annotations

from pathlib import Path

SUFFIX = "-noise-floor"
FALSE_LINE = "noise floor: not measured (no static images)"


def folder_for(run_dir) -> Path:
    """`<run>-noise-floor`, beside the run folder (kdic.commands.run's convention)."""
    run_dir = Path(run_dir)
    return run_dir.parent / f"{run_dir.name}{SUFFIX}"


def measured(floor) -> bool:
    return floor is not None and getattr(floor, "status", None) == "measured" \
        and getattr(floor, "report", None) is not None


def _statics(outcome) -> tuple:
    return tuple(getattr(getattr(outcome, "spec", None), "static_images", None) or ())


def _why(notes, step: str) -> str:
    return next((n[len(step) + 2:] for n in notes or () if n.startswith(f"{step}: ")), "")


def note(outcome) -> str | None:
    """None when the run's report holds its floor, or when no static image was given; else why it does not."""
    n = len(_statics(outcome))
    if n == 0 or getattr(outcome, "state", None) != "complete" or getattr(outcome, "floor_dir", None) is not None:
        return None
    given = f"{n} static image{' was' if n == 1 else 's were'} given to this run"
    floor = outcome.floor
    if floor is None:
        why = _why(outcome.notes, "noise_floor")
        cause = f"{given}, but the noise-floor step failed" + (f": {why}" if why else "")
    elif getattr(floor, "status", None) != "measured":
        cause = f"{given}, and the noise-floor step gave \"noise floor: {floor.status}\""
    else:
        why = _why(outcome.notes, "floor_record")
        cause = (f"The noise floor was measured from {n} static images but could not be saved beside the run"
                 + (f": {why}" if why else ""))
    return (f"{cause}. The report does not hold the noise floor: where it says \"{FALSE_LINE}\", read \"not in this "
            "report\". The displacement and strain fields of the run are not affected.")


def journal(outcome) -> dict | None:
    """The content of the project's `noise_floor` journal line of a run with static images; None without any."""
    statics = _statics(outcome)
    if not statics or getattr(outcome, "run_dir", None) is None:
        return None
    floor, folder = outcome.floor, getattr(outcome, "floor_dir", None)
    return {"n_static": len(statics), "static_images": [str(p) for p in statics],
            "status": "failed" if floor is None else str(floor.status),
            "folder": None if folder is None else str(folder)}
