# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Run folders that project.json does not list, listed as the project opens (lead ruling 133 (a)(2)).

A run whose last step ends more than 2 s after Close is on disk, but the closed window writes nothing more (lead ruling
117 (a)), so project.json does not list it: a false record of the project (87 (c)). Each open of a project (Open
project..., or images whose project is found) lists, on the engine worker, every run folder under `runs\\`
(`NNN_<stamp>`) that project.json does not list: the journal line `runs_recovered` first, then project.json's list of
runs and its section `recovered_runs`, each entry with the state the folder's own record states (`kdic.run_state`:
complete, cancelled or incomplete; one that cannot be read is never complete) and the label "recovered at open". A
line or a save refused leaves project.json as it was; the next open lists the folders again.

Lead ruling 135 (a)(1)-(2): manifest.json is read as JSON here, on the worker; one cut short, empty or not valid JSON
lists the folder incomplete, with the reason (kdic.run_state, which tests only that the file exists, is not changed). A
folder with error.json and no manifest is listed with the state its error.json states, "error". A save refused after
the journal line writes a second line, `runs_recovered_refused`, as Project.open_input's `open_refused` does.
"""
from __future__ import annotations

import contextlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from kdic_gui.screens.analyse.backend import EngineUnavailable
from kdic_gui.screens.analyse.model.refusals import os_error

LABEL = "recovered at open"
SECTION = "recovered_runs"
_RUN = re.compile(r"^\d{3}_")
MANIFEST, ERROR = "manifest.json", "error.json"     # the run store's names (kdic.api_run, kdic.io.runstore)


@dataclass(frozen=True)
class Recovered:
    entries: tuple = ()             # {"run", "state", "label"} (and "reason") of each run folder listed at this open
    error: OSError | None = None    # the line or the save refused: nothing listed


def _json(path: Path):
    """The file read as JSON, or why it cannot be (cut short, empty, not valid JSON, or not read)."""
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, ValueError) as exc:
        return None, f"{path.name} cannot be read as JSON (cut short, empty or damaged): {exc}"


def _state(engine, folder: Path) -> dict:
    """{"state"} as the folder's own record states it, plus "reason" when the state is not the engine's alone: a
    manifest.json (complete, by kdic.run_state) that cannot be read as JSON is incomplete; with no manifest, an
    error.json states its own state, "error" (lead ruling 135 (a)(1))."""
    try:
        state = engine.run_state(folder)
    except (EngineUnavailable, OSError) as exc:
        return {"state": "incomplete", "reason": f"its state could not be read: {exc}"}
    if state == "complete":
        _doc, why = _json(folder / MANIFEST)
        return {"state": "incomplete", "reason": why} if why else {"state": state}
    if not (folder / ERROR).is_file():
        return {"state": state}
    doc, why = _json(folder / ERROR)
    if why:
        return {"state": "incomplete", "reason": why}
    if not isinstance(doc, dict) or doc.get("state") != "error":
        return {"state": "incomplete", "reason": f"{ERROR} states no error state"}
    return {"state": "error", "reason": f"{ERROR}: {doc.get('reason', 'no reason stated')}"}


def _names(runs) -> set:
    return {Path(str(r)).name for r in runs}


def unlisted(project) -> list[Path]:
    """The run folders under the project's runs folder that its project.json does not list, in name order."""
    try:
        found = sorted(p for p in (project.root / "runs").iterdir() if _RUN.match(p.name) and p.is_dir())
    except OSError:                 # no runs folder, or it cannot be listed: nothing to list
        return []
    listed = _names(project.doc["runs"])
    return [p for p in found if p.name not in listed]


def recover_runs(project, engine) -> Recovered:
    """List the folders `unlisted` finds, with their own state and the label; on the engine worker."""
    entries = tuple({"run": str(p.relative_to(project.root)), **_state(engine, p), "label": LABEL}
                    for p in unlisted(project))
    if not entries:
        return Recovered()

    def changes(doc: dict) -> dict:
        new = [e for e in entries if Path(e["run"]).name not in _names(doc["runs"])]
        before = doc.get(SECTION) if isinstance(doc.get(SECTION), list) else []
        return {"runs": [*doc["runs"], *(e["run"] for e in new)], SECTION: [*before, *new]}

    try:
        project.log("runs_recovered", runs=list(entries))
    except OSError as exc:
        return Recovered(entries, exc)
    try:
        project.save(changes=changes)
    except OSError as exc:
        with contextlib.suppress(OSError):  # the refusal shown names `exc`; this line only completes the journal
            project.log("runs_recovered_refused", runs=[e["run"] for e in entries],
                        reason=f"project.json could not be written: {exc}")
        return Recovered(entries, exc)
    return Recovered(entries)


def words(name: str, recovered: Recovered | None) -> str:
    """What step 1 says of the listing ("" when the open found no such folder)."""
    if recovered is None or not recovered.entries:
        return ""
    n = len(recovered.entries)
    runs = ", ".join(f"{Path(e['run']).name} ({e['state']}{': ' + e['reason'] if 'reason' in e else ''})"
                     for e in recovered.entries)
    head = f"Project {name}: {n} run folder{'s' if n > 1 else ''} under runs that project.json did not list"
    if recovered.error is None:
        return (f"{head} {'are' if n > 1 else 'is'} listed now, each with the state its own record states and the "
                f"label \"{LABEL}\": {runs}.")
    return (f"{head}: {runs}. They could not be listed now ({os_error(recovered.error)}); the next open of the "
            "project lists them.")
