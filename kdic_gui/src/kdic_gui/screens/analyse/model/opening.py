# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""What an open does with the disk, all on the engine worker (lead ruling 100 (a)(1); SC-010): the window's thread only
shows the result.

- `read_and_place`: the images of a folder or a record are read and hashed, their project kept, found or made, their
  input written into it (its journal line, then project.json), and the last folder kept; the paths the window's thread
  then compares are resolved here (`persist.forms`).
- `open_project`: Open project...'s project read, its open_project line written and the last folder kept, and whether
  its last input is still there.
- Each project opened (Open project..., or the project found for the images) lists the run folders its project.json
  does not list (`recovered.recover_runs`, lead ruling 133 (a)(2)).
- `write_opened`: the lines and the save of what an open restored or replaced, made on the window's thread.

A refusal or an OSError is raised as it was on the window's thread, so the open is refused in the same words.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from kdic_gui.screens.analyse.model import e5, glare, persist
from kdic_gui.screens.analyse.model.recovered import Recovered, recover_runs
from kdic_gui.screens.analyse.model import refusals as R
from kdic_gui.screens.analyse.model.project import Project, ProjectRefused


@dataclass(frozen=True)
class Placed:
    """Images read and their input written: the series, its project and how it was chosen."""
    series: object
    project: Project
    how: str                # "resume" (the session's project), "found" (named after the input) or "new"
    passed: tuple           # projects passed over: they hold other images under the same folder name
    forms: dict             # path -> resolved form, for the comparisons on the window's thread
    recovered: Recovered | None = None      # the found project's run folders listed at this open


@dataclass(frozen=True)
class ProjectOpened:
    project: Project
    last: dict | None       # project.json's last input (None: it names no images yet)
    there: bool             # the last input's path exists
    recovered: Recovered | None = None      # its run folders listed at this open


def find_project(projects_root: Path, for_input, *, demonstration: bool, created_by: dict) -> tuple:
    """The project of this input in a new session: the one named after it that has used this input (or names no
    images yet); one holding other images under that name is passed over for <name>-2, -3, ... (made if new).
    (project, "found" or "new", the projects passed over)."""
    name, passed = Path(for_input).name, []
    for n in itertools.count(1):
        root = Path(projects_root) / e5.project_name(name if n == 1 else f"{name}-{n}", demonstration)
        if not (root / "project.json").is_file():
            made = Project.create(root, kind=e5.project_kind(demonstration), created_by=created_by)
            return made, "new", tuple(passed)
        project = Project.open(root)
        if not project.doc.get("inputs") or persist.records_path(project.doc, for_input):
            return project, "found", tuple(passed)
        passed.append(project)


def read_and_place(read: Callable, read_kwargs: dict, *, path, kind: str, current: Project | None,
                   demonstration: bool, projects_root: Path, created_by: dict, remember: Callable | None,
                   known: tuple = (), engine=None) -> Placed:
    """`read(**read_kwargs)` (a folder's or a record's images), then the project: the session's (`current`) when it is
    of the kind wanted, else `find_project`'s; the input's journal line and project.json (`Project.open_input`); then
    `remember(path)`. `known`: the paths of the values set in the session, resolved with the project's. A project found
    lists its run folders not in project.json (`engine` reads their state)."""
    series = read(**read_kwargs)
    series.near_white = glare.counts(series.info)       # bright pixels per image, counted here on the worker
    sha = {f.name: f.sha256 for f in series.frames}
    if current is not None and current.kind == e5.project_kind(demonstration):
        project, how, passed = current, "resume", ()
    else:
        project, how, passed = find_project(projects_root, path, demonstration=demonstration, created_by=created_by)
    recovered = recover_runs(project, engine) if how == "found" and engine is not None else None
    if kind == "record":
        project.open_input(path, "record", sha, state=series.record.state, labels=series.record.labels,
                           journal={"state": series.record.state})
    else:
        project.open_input(path, "folder", sha, journal={"mixed_depth_confirmed": series.mixed_depth_confirmed})
    if remember is not None:
        remember(path)
    saved = [s["path"] for s in persist.stamps_of(project.doc).values() if isinstance(s, dict)
             and isinstance(s.get("path"), str)]
    return Placed(series, project, how, passed, persist.forms(dict.fromkeys([str(path), *known, *saved])), recovered)


def open_project(root, *, remember: Callable | None, engine=None) -> ProjectOpened:
    """Open project...: the project at `root`, refused in words (no project.json; unreadable, damaged or newer; the
    training project; its journal line not written); then `remember(root)` and its run folders not in project.json
    listed (`engine` reads their state)."""
    root = Path(root)
    if not (root / "project.json").is_file():
        raise ProjectRefused(R.own("a K-DIC project is a folder that holds project.json", f"{root} holds no "
                                   "project.json.", "Choose the project's .kdicproj folder.",
                                   "Press Open project again.", root.name))
    project = Project.open(root)
    if project.kind == "training":
        raise ProjectRefused(R.own("the training project opens from its own tab", f"{root.name} is the training "
                                   "project.", "Use the Training project tab.", "Press Open training project.",
                                   root.name))
    try:                                        # its line first: a held journal changes nothing (N13)
        project.log("open_project", path=str(root))
    except OSError as exc:
        raise ProjectRefused(R.not_written(exc, "a project opens only once its journal line is written "
                                           "(journal.jsonl)", "Press Open project... again", root.name)) from None
    if remember is not None:
        remember(root)
    recovered = recover_runs(project, engine) if engine is not None else None
    inputs = project.doc.get("inputs") or []
    last = inputs[-1] if inputs else None
    return ProjectOpened(project, last, last is not None and Path(last["path"]).exists(), recovered)


def write_opened(project: Project, restored: dict | None, previous: dict | None, sections: dict | None) -> tuple:
    """An open's writes: the restore's journal line, the line of the sections replaced (their values before), then
    project.json's sections. It stops at the first OSError: ("line" or "save", the OSError), or (None, None)."""
    try:
        if restored is not None:
            project.log("restore", **restored)
        if previous is not None:
            project.log("sections_replaced", previous=previous, reason="not saved with the images now open")
    except OSError as exc:
        return "line", exc
    if sections is not None:
        try:
            project.set_sections(sections)
        except OSError as exc:
            return "save", exc
    return None, None
