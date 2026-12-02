# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Keeping and reopening a project (LR1.0 P7; data-model §1; review rounds 1 W1 and 2 W1b).

The scale section is written when a scale is applied, the settings section at each change the member commits (a
form the engine refuses is not written) and the ROI as it is drawn, each with the images its value was set with:
the images open when the member set it; for a value restored, the images it was restored onto; for a value set while
no images were open (a scale typed first; after Open project... with its images gone), the next images opened.
A section comes back only onto those images (`persist.not_saved_with`), and what comes back makes the session the
project's (a section saved empty resets that value). What does not come back is said on step 1 with its reason; the
session's value stays and, once the input is added, is written as the section (the value replaced is kept in the
journal). A scale or ROI set with other images is not put onto the images opened: they start with none (lead ruling
85 (b), `leave_behind`). Settings carried in the session onto other images are marked "from the previous images" and
keep the images they were set with, so no later session puts them back onto the others; step 1 says both at once.
An edited settings section is refused by kdic's settings_id
check, said, and stays on disk untouched until the next change.

In a new session the project is found by the input's name; one that holds other images under that name is passed
over for `<name>-2`, `-3`, ... (made if new). "Open project..." starts clean (no images, no scale, no ROI, no static
images, the engine's settings), reopens the project's last input and restores what was saved with its images. Its
images gone: no images stay open, so Run refuses until images are opened. The project is found, made, opened and
written by the engine worker (`model.opening`; lead ruling 100 (a)(1)); the window's thread shows the result.

What was saved with the images comes back only once the input is in the project and its journal line written
(`input_added`; review round 3 W4). An open refused before that, or whose project cannot be written (an OSError) or
read (a damaged project.json), puts the session back as it was (`checkpoint`, `roll_back`): no other project's values
on the images open; project.json does not name the refused input (`Project.open_input`, review round 4 W5). A damaged
section, or a damaged record of the images a section was set with, is said and not
restored.

A value the member changes while project.json cannot be replaced (a sync client or a scanner holding it) is used in
the session and said not saved, above the steps; it goes with the next write that succeeds, which says so (review
round 5 W6). A restore of that project's folder leaves such a value in use and writes it (review round 6 W7). Such
values are kept for each project's root (`HeldValues`): one the session has replaced since (another project's) comes
back on that project's restore, and a run's start and the window's close try each project's save again from what was
kept for it (review round 7 W8, N26, N27).
"""
from __future__ import annotations

import contextlib
from pathlib import Path

from kdic_gui.screens.analyse.model import persist
from kdic_gui.screens.analyse.model.project import Project
from kdic_gui.screens.analyse.views.held_values import HeldValues, Prepared
from kdic_gui.screens.analyse.views.project_open import ProjectOpen
from kdic_gui.screens.analyse.views.project_restore import SectionRestore
from kdic_gui.screens.analyse.views.run_record import RunRecord


def _is(names) -> str:
    return "is" if persist.was(names) == "was" else "are"


class ProjectIO(SectionRestore, RunRecord, ProjectOpen):
    """The restore itself (`restore`) is SectionRestore's (project_restore.py); what an open does, ProjectOpen's
    (project_open.py)."""

    def __init__(self, screen) -> None:
        self.screen = screen
        self._pending: Project | None = None    # opened by Open project...: its sections wait for its own images
        self._replace: tuple[Project, tuple[str, ...]] | None = None    # not restored: written once the input is added
        self._set_with: dict = dict.fromkeys(persist.SECTIONS)   # the images each session value was set with
        self._statics_with: dict | None = None  # the images the static images were added with (ruling 88 (c))
        self._joined = False                    # other images opened into the session's project: said when added
        self._to_restore: Project | None = None  # what was saved with the images opening: back once they are added
        self._restoring = False                 # a restore draws the ROI: the member did not set it
        self._held = HeldValues()               # by root: the values a refused save left out (W6, W8, N26)
        self._runs: list[tuple] = []            # (project key, run folder): this session's runs not yet listed

    def _say(self, text: str) -> None:
        self.screen.series_view.project_text.setText(text)

    def _say_saved(self, text: str) -> None:
        """Above the steps, so that it is seen on the step where the value was changed (review round 5 W6)."""
        self.screen.save_text.setText(text)
        self.screen.save_text.setVisible(bool(text))

    # ---------------------------------------------------------------- writing
    def _images_open(self) -> dict | None:
        series = self.screen.session.series
        return None if series is None else persist.stamp(series.folder, {f.name: f.sha256 for f in series.frames})

    def _section(self, name: str, project: Project):
        s = self.screen.session
        if name == "runs":                  # the project's list and this session's runs not in it yet (N19)
            listed = list(project.doc["runs"])
            return listed + [rel for key, r in self._runs if key == project.key
                             and (rel := str(Path("runs") / r.name)) not in listed]
        if name == "scale":
            return persist.scale_section(s.scale)
        if name == "settings":
            return persist.settings_section(s.form)
        if name == "statics":
            return list(s.statics)
        return None if s.roi is None else s.roi.to_dict()

    def _unsaved_in(self, project: Project | None) -> tuple:
        """The sections not saved in this project's folder (by its root: an E5 round trip opens the project anew as
        another object; review round 6 W7)."""
        return self._held.names(project)

    def _save(self, project: Project, names) -> str:
        """The session's values for `names` as the project's sections, the scale, settings and ROI each with the
        images it was set with, together with the values kept for this root by a refused save (one save; review
        round 7 W8). An OSError keeps them all and is raised; a save that succeeds returns the words that those kept
        before are saved now ("" when there were none; review round 5 W6)."""
        prepared = self._prepare(project, names)
        try:
            project.set_sections(prepared.sections)
        except OSError:
            self._held.set(project, prepared.values, prepared.stamps)
            raise
        return self._settle(project, prepared)

    def _prepare(self, project: Project, names) -> Prepared:
        """What `_save` writes: the sections `names` with the values kept for this root (made on the GUI thread)."""
        held, held_stamps = self._held.entry(project)
        given = tuple(names)
        names = tuple(dict.fromkeys((*held, *given)))
        values = {n: held[n] if n in held and n not in given and n != "runs" else self._section(n, project)
                  for n in names}
        stamps = {n: held_stamps.get(n) if n in held and n not in given else self._set_with[n]
                  for n in names if n in persist.SECTIONS}
        sections = {**values, persist.STAMPS: {**persist.stamps_of(project.doc), **stamps}} if stamps else values
        return Prepared(names, values, stamps, sections, tuple(held))

    def _settle(self, project: Project, prepared: Prepared) -> str:
        """project.json holds `prepared`: nothing kept for this root; the words that what was kept is saved now."""
        self._held.drop(project)
        if "runs" in prepared.names:
            self._runs = [(key, r) for key, r in self._runs if key != project.key]
        pending = prepared.pending
        return (f"Project {project.root.name}: the {persist.listed(pending)} not saved before {_is(pending)} saved "
                "now." if pending else "")

    def _attempt(self, project: Project, names) -> str:
        """`_save`; its OSError in words: what is not saved, why, and what saves it (review round 5 W6). Values kept
        for a project the session has left, and replaced since, are "set in it", and K-DIC's own retries save them
        (review round 7 N27)."""
        try:
            return self._save(project, names)
        except OSError as exc:
            return self._not_saved(project, exc)        # (run_record.py)

    def _own(self, project: Project) -> bool:
        own = self.screen.session.project
        return own is not None and own.key == project.key

    def _write(self, project: Project, names) -> None:
        """A value the member set, saved. A project.json that cannot be replaced is said above the steps; the value
        stays in use and goes with the next save that succeeds (review round 5 W6)."""
        text = self._attempt(project, names)
        if text:
            self._say_saved(text)

    def retry(self) -> tuple:
        """The save of each project's values not saved, tried again from what was kept for it (a run starts, the
        window closes; lead ruling 41 (c), review round 7 N27); the names still not saved in the session's project."""
        texts = [t for t in (self._attempt(p, ()) for p in self._held.projects()) if t]
        if texts:
            self._say_saved(" ".join(texts))
        return self._unsaved_in(self.screen.session.project)

    def unsaved_anywhere(self) -> bool:
        """Values not saved are kept for some project (closing asks while they are)."""
        return bool(self._held.projects())

    def add_run(self, project: Project, run_dir) -> None:
        """The run into project.json's list of runs. An OSError keeps it with the values not saved, so that the next
        save that succeeds lists it, and is raised (review round 5 N19)."""
        self._runs.append((project.key, Path(run_dir)))
        text = self._save(project, ("runs",))
        if text:
            self._say_saved(text)

    @contextlib.contextmanager
    def drawn(self):
        """A value K-DIC draws, not one the member sets: nothing is written (the training project's suggested ROI,
        which the engine worker has written with its images; lead ruling 111 (b))."""
        self._restoring = True
        try:
            yield
        finally:
            self._restoring = False

    def _member_set(self, name: str) -> Project | None:
        """The member set this value, with the images open now; the project to write it into (None for none)."""
        if self._restoring:
            return None
        self._set_with[name] = self._images_open()
        return self.screen.session.project

    def write_scale(self) -> None:
        project = self._member_set("scale")
        if project is not None:
            self._write(project, ("scale",))

    def write_roi(self) -> None:
        project = self._member_set("roi")
        if project is not None:
            self._write(project, ("roi",))

    def write_settings(self) -> None:
        project = self._member_set("settings")
        section = persist.settings_section(self.screen.session.form)
        if project is None or section is None:
            return
        saved_with = persist.stamps_of(project.doc).get("settings")
        if (section != project.doc.get("settings") or not persist.same_images(saved_with, self._set_with["settings"])
                or "settings" in self._unsaved_in(project)):
            self._write(project, ("settings",))

    def write_statics(self) -> None:
        """The static images the member marked (no images stamp: they are never put back, P7). They belong to the
        images open now, and never carry onto other images (lead ruling 88 (c), `leave_behind`)."""
        self._statics_with = self._images_open()
        if self.screen.session.project is not None:
            self._write(self.screen.session.project, ("statics",))

    # ---------------------------------------------------------------- a move to another project
    def _kept_elsewhere(self) -> str:
        """The values kept for projects other than the session's, said as theirs: the member's next change goes to
        the session's project, and K-DIC's own retries save them (review round 7 W8); "" when there are none."""
        return " ".join(f"Project {p.root.name}: the {persist.listed(n)} set in it {_is(n)} not saved in its "
                        "project.json yet; K-DIC tries again when a run starts and when the window closes."
                        for p in self._held.projects() if not self._own(p) for n in (self._held.names(p),))
