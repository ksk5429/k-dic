# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The member's project folder `<name>.kdicproj\\`: project.json, journal.jsonl, runs\\ (data-model §1).

`project.json` is replaced atomically, and the project's document changes only once the file holds it. A project
saved by a newer build is refused rather than misread, naming both versions; one that cannot be read or whose kind,
inputs or runs are damaged is refused in words. The project may not
lie inside an image folder or a record, and no input may hold the project (FR-012): the app writes nothing into an
image folder or a sealed record.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from kdic_gui.screens.analyse.model.refusals import ShownRefusal, os_error, own

SCHEMA_VERSION = 1
KINDS = ("ordinary", "training", "e5_demonstration")
IMAGE_SUFFIXES = (".tif", ".tiff", ".png", ".bmp", ".arw", ".jpg", ".jpeg", ".dng")
_RUN = re.compile(r"^(\d{3})_")
_JOURNAL = threading.Lock()     # journal lines come from the GUI thread and from the worker's export and save (G06)
_SAVE = threading.Lock()        # project.json is saved from the GUI thread and from the worker's run record (r2)


class ProjectRefused(Exception):
    def __init__(self, refusal: ShownRefusal) -> None:
        super().__init__(refusal.text())
        self.refusal = refusal


def is_record(folder: Path) -> bool:
    return (folder / "manifest.json").is_file() and ((folder / "SHA256SUMS").is_file() or
                                                       (folder / "frames").is_dir())


def holds_images(folder: Path) -> bool:
    try:
        return any(p.suffix.lower() in IMAGE_SUFFIXES for p in folder.iterdir() if p.is_file())
    except OSError:
        return False


def _guard_location(root: Path) -> None:
    """No record at any level above the project; no images in the folder that holds it."""
    parents = root.resolve().parents
    for parent in parents:
        if is_record(parent):
            raise ProjectRefused(own("a project may not lie inside an acquisition record (FR-012)",
                                     f"{parent} is a record, and K-DIC writes nothing into a record.",
                                     "Choose a folder outside the record for the project.",
                                     "Create the project again.", str(parent)))
        if parent == parents[0] and holds_images(parent):
            raise ProjectRefused(own("a project may not lie inside an image folder (FR-012)",
                                     f"{parent} holds images, and K-DIC writes nothing into an image folder.",
                                     "Choose a folder without images for the project.",
                                     "Create the project again.", str(parent)))


def _damage(doc: dict) -> str | None:
    """What is damaged in the parts of project.json every step reads (its kind, inputs and runs), or None."""
    if doc.get("kind") not in KINDS:
        return f"names the kind {doc.get('kind')!r}, not one of {', '.join(KINDS)}"
    inputs = doc.get("inputs")
    if not isinstance(inputs, list) or not all(isinstance(i, dict) and isinstance(i.get("path"), str) for i in inputs):
        return "has a damaged list of inputs (each input is an object with its path)"
    if not isinstance(doc.get("runs"), list):
        return "has no list of runs"
    return None


def _damaged(root: Path, what: str) -> ProjectRefused:
    return ProjectRefused(own("project.json must be a readable K-DIC project", f"{root / 'project.json'} {what}.",
                              f"Restore project.json from a copy, or move the folder {root.name} away so that K-DIC "
                              "makes a new project for these images.", "Open the images or the project again.",
                              root.name))


def _key(root: Path) -> Path:
    """The root as the disk names it (resolved), or as absolute when it cannot be resolved."""
    try:
        return root.resolve()
    except (OSError, ValueError):
        return root.absolute()


class Project:
    def __init__(self, root: Path, doc: dict) -> None:
        self.root, self.doc = Path(root), doc
        # resolved once, as the project is opened: projects are told apart by it, so a run's press and end resolve no
        # path on the window's thread (SC-010; lead ruling 97 (d)(2))
        self.key = _key(self.root)

    # ---------------------------------------------------------------- create / open / save
    @classmethod
    def create(cls, root, *, kind: str, created_by: dict) -> Project:
        if kind not in KINDS:
            raise ValueError(f"project kind must be one of {KINDS}, got {kind!r}")
        root = Path(root)
        _guard_location(root)
        (root / "runs").mkdir(parents=True, exist_ok=True)
        doc = {"schema_version": SCHEMA_VERSION, "kind": kind, "created_by": dict(created_by),
               "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "inputs": [],
               "series": None, "roi": None, "scale": None, "settings": None, "statics": [], "runs": []}
        project = cls(root, doc)
        project.save()
        project.log("create", kind=kind)
        return project

    @classmethod
    def open(cls, root) -> Project:
        """The project at `root`; a project.json that cannot be read, or whose kind, inputs or runs are damaged, is
        refused in words and left as it is (review round 3 W4)."""
        root = Path(root)
        try:
            doc = json.loads((root / "project.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:            # unreadable, not UTF-8, not JSON
            raise _damaged(root, f"cannot be read ({os_error(exc)})") from None
        if not isinstance(doc, dict):
            raise _damaged(root, f"holds a JSON {type(doc).__name__}, not a project")
        found = doc.get("schema_version")
        if not isinstance(found, int) or found > SCHEMA_VERSION:
            raise ProjectRefused(own("a project saved by a newer build is refused rather than misread",
                                     f"{root.name} has project schema {found}; this build reads schema "
                                     f"{SCHEMA_VERSION} and older.",
                                     "Open it with the newer K-DIC build that saved it.",
                                     "Or make a new project here from the same images.", root.name))
        problem = _damage(doc)
        if problem:
            raise _damaged(root, problem)
        return cls(root, doc)

    def save(self, doc: dict | None = None, *, changes=None) -> None:
        """project.json replaced atomically by `doc` (the project's own by default), which becomes the project's
        document only once it is on disk: a write refused (a sync client or a scanner holding the file) leaves the
        document as project.json holds it and no tmp file, so no later save writes what was refused (review round
        4 W5). `changes` (a dict of keys, or a function of the document giving one) is merged into the document inside
        the lock, so that a save from the window's thread and one from the worker never write over each other's keys
        from the document before the other's write; each thread writes its own tmp file (lead ruling 111 (b))."""
        target = self.root / "project.json"
        tmp = target.with_name(f"project.json.{os.getpid()}.{threading.get_ident()}.tmp")
        with _SAVE:
            if changes is not None:
                doc = {**self.doc, **(changes(self.doc) if callable(changes) else changes)}
            doc = self.doc if doc is None else doc
            try:
                tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
                os.replace(tmp, target)
            except OSError:
                with contextlib.suppress(OSError):  # the write's own error is raised; a tmp file that stays is harmless
                    tmp.unlink(missing_ok=True)
                raise
            self.doc = doc

    # ---------------------------------------------------------------- content
    @property
    def kind(self) -> str:
        return self.doc["kind"]

    def set_section(self, name: str, value) -> None:
        self.set_sections({name: value})

    def set_sections(self, values: dict) -> None:
        """Several keys in one atomic save (a section with the images its value was set with, P7 W1b)."""
        self.save(changes=values)

    def _refuse_holding(self, path: Path) -> None:
        if self.root.resolve().is_relative_to(path.resolve()):
            raise ProjectRefused(own("no input may hold the project (FR-012)",
                                     f"the project {self.root.name} lies inside {path}.",
                                     "Move the project out of the image folder or record.",
                                     "Open the input again.", str(path)))

    def add_input(self, path, kind: str, sha256: dict, *, state: str | None = None, labels=()) -> None:
        path = Path(path)
        self._refuse_holding(path)
        entry = {"path": str(path), "kind": kind, "sha256": dict(sha256), "state": state, "labels": list(labels)}
        self.save(changes=lambda doc: {"inputs": [i for i in doc["inputs"] if i["path"] != str(path)] + [entry]})

    def open_input(self, path, kind: str, sha256: dict, *, journal: dict, state: str | None = None,
                   labels=()) -> None:
        """The member opens an input (`kind` folder or record): its journal line (`open_<kind>` with `journal`), then
        the input into project.json. The line comes first, so that project.json never names an input whose open was
        refused (review round 4 W5): a journal that cannot be written changes nothing; a project.json that cannot be
        replaced after the line is said by a second line, `open_refused`. The OSError is raised either way (when the
        second line cannot be written either, the journal keeps the first alone)."""
        self._refuse_holding(Path(path))
        self.log(f"open_{kind}", path=str(path), **journal)
        try:
            self.add_input(path, kind, sha256, state=state, labels=labels)
        except OSError as exc:
            with contextlib.suppress(OSError):  # the refusal shown names `exc`; this line only completes the journal
                self.log("open_refused", path=str(path), reason=f"project.json could not be written: {exc}")
            raise

    def log(self, action: str, **data) -> None:
        line = {"t": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "action": action, **data}
        with _JOURNAL, (self.root / "journal.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")

    def log_run_start(self, run: str, settings_id: str, reference: str) -> None:
        """The run_start line, written by the engine worker (SC-010; lead ruling 89 (f)); an OSError is the caller's."""
        self.log("run_start", run=run, settings_id=settings_id, reference=reference)

    def new_run_dir(self) -> Path:
        runs = self.root / "runs"
        numbers = [int(m.group(1)) for p in runs.iterdir() if (m := _RUN.match(p.name))] if runs.is_dir() else []
        stamp = time.strftime("%Y%m%d-%H%M%S")
        return runs / f"{max(numbers, default=0) + 1:03d}_{stamp}"

    def add_run(self, run_dir: Path) -> None:
        rel = str(Path(run_dir).relative_to(self.root))
        if rel not in self.doc["runs"]:
            self.save(changes=lambda doc: {"runs": doc["runs"] if rel in doc["runs"] else [*doc["runs"], rel]})

    def write_run_record(self, sections: dict | None, run: str | None, state: str, reason: str | None,
                         floor: dict | None = None) -> tuple:
        """A run's record, written on the engine worker at the run's end (SC-010; lead ruling 82 (d)): `sections`
        (project.json's list of runs with the values kept from refused saves, made on the GUI thread; None when the run
        made no folder) and the run_end line; for a run cancelled before its folder was named (`run` None), one
        run_cancelled line that names no folder (lead ruling 97 (d)(3)). Returns the OSError of each (None when
        written), so that the screen says in words what was not written; any other error is raised."""
        saved = logged = None
        if sections is not None:
            try:
                self.set_sections(sections)
            except OSError as exc:
                saved = exc
        try:
            if run is None:
                self.log("run_cancelled", state=state, reason=reason)
            else:
                if floor is not None:       # a run with static images: where its floor is (model.floor_record)
                    self.log("noise_floor", run=run, **floor)
                self.log("run_end", run=run, state=state, reason=reason)
        except OSError as exc:
            logged = exc
        return saved, logged

    def exports_dir(self) -> Path:
        out = self.root / "exports"
        out.mkdir(exist_ok=True)
        return out
