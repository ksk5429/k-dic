# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The parts of `ProjectIO` an open uses (LR1.0 P7), moved out of project_io.py by the 400-line limit (lead ruling 41
(d)). Lead ruling 100 (a)(1): the project is made or opened, and every line and save of an open written, by the engine
worker (`model.opening`); these methods only take its result into the session and show it, and make on the window's
thread what the worker then writes (`input_added` -> `OpenWrites` -> `input_written`), as a run's end does (SC-010).

Open project... (`open_path`) reads the project on the worker; `project_read` then starts clean and reopens its last
input, read by the worker too. While those images load, step 1 says they are being opened; "could not be opened" is
what the open's checkpoint holds, so that only an open that ends without its images says it (lead ruling 100 (a)(3)).
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

from PySide6.QtWidgets import QFileDialog

from kdic_gui.screens.analyse.model import e5, persist, recovered
from kdic_gui.screens.analyse.model.opening import Placed, ProjectOpened
from kdic_gui.screens.analyse.model.project import Project
from kdic_gui.screens.analyse.model.scale import ScaleInput
from kdic_gui.screens.analyse.views import last_folder
from kdic_gui.screens.analyse.views.held_values import Prepared


class OpenWrites(NamedTuple):
    """What an open's end writes on the worker (`model.opening.write_opened`), made on the window's thread."""
    project: Project
    restored: dict | None       # the restore's journal line
    previous: dict | None       # the sections replaced, as they were (their journal line)
    prepared: Prepared | None   # the save: the sections with the values kept for this root (W8)


class ProjectOpen:
    """Mixed into `ProjectIO`, whose state and `_say`, `_say_saved`, `_section`, `_prepare`, `_settle`, `_held`,
    `_kept_elsewhere`, `_restore_if_saved_with`, `leave_behind` and `_say_carried` it uses."""

    # ---------------------------------------------------------------- the end of a folder's or a record's open
    def known_paths(self) -> tuple:
        """At the press: the paths of the images each session value was set with, and of the values kept for each
        project, which the open's end compares with the images opened (resolved by the worker)."""
        stamps = [*self._set_with.values(), self._statics_with,
                  *(s for p in self._held.projects() for s in self._held.entry(p)[1].values())]
        return tuple(dict.fromkeys(s["path"] for s in stamps if isinstance(s, dict) and isinstance(s.get("path"), str)))

    def placed(self, placed: Placed) -> None:
        """The worker's project for the images read, into the session: the session's own (`resume`), one found for
        them (what was saved with them comes back once the input is added) or one made for them (said new)."""
        project = placed.project
        if placed.how == "resume":
            self.resume(project)
            return
        self._take(project)
        self.say_recovered(project, placed.recovered)
        if placed.how == "found":
            self._to_restore = project
            return
        self._replace = (project, persist.SECTIONS)
        self._say(f"Project {project.root.name}: new." + "".join(
            f" {p.root.name} holds other images under the same folder name ({p.doc['inputs'][-1]['path']}), so it "
            "was not used." for p in placed.passed))

    def resume(self, project: Project) -> None:
        """Images opened into the session's project: after Open project..., what was saved with them comes back once
        the input is added; otherwise the session's values stay (said once the input is added)."""
        if self._pending is project:
            self._to_restore = project
        else:
            self._joined = True

    def input_added(self, path, sha256: dict) -> OpenWrites | None:
        """The input is in the project and its journal line written (by the worker): the images open, what was saved
        with them comes back (the project found for them, or opened by Open project...); a value set with no images
        yet is set with these; of the values set with other images, the scale and ROI are left behind and the settings
        said to be carried over (lead ruling 85 (b)). The session is complete here;
        what is to be written (the restore's line; the sections not restored, from the session, with the values they
        replace in the journal) is returned for the worker, None when nothing is (review round 3 W4)."""
        s, added = self.screen.session, persist.stamp(path, sha256)
        project, self._to_restore = self._to_restore, None
        restored = None
        if project is not None and project is s.project:
            self._pending = None
            restored = self._restore_if_saved_with(project, path, sha256)
        carried = [n for n in persist.SECTIONS
                   if self._set_with[n] is not None and not persist.same_images(self._set_with[n], added)]
        if self._statics_with is not None and not persist.same_images(self._statics_with, added):
            carried.append("statics")           # no static images of another set-up (lead ruling 88 (c))
        said = self.leave_behind(carried)       # no scale or ROI of other images (lead ruling 85 (b))
        self._set_with = {n: added if w is None else w for n, w in self._set_with.items()}
        self._statics_with = added if self._statics_with is None else self._statics_with
        names: tuple = ()
        if s.project is not None and self._replace is not None and self._replace[0] is s.project:
            names, self._replace = self._replace[1], None
        self._say_carried(s.project, path, said)
        if s.project is None:
            return None
        kept = self._held.entry(s.project)
        previous = {n: s.project.doc.get(n) for n in names}
        save = bool(names) or (restored is not None and bool(kept[0]))     # the open's save takes the kept too (W8)
        prepared = self._prepare(s.project, names) if save else None
        if names:       # unsaved until written: a journal line not written leaves them to the next save (N22)
            self._held.set(s.project, {**kept[0], **{n: self._section(n, s.project) for n in names}},
                           {**kept[1], **{n: self._set_with[n] for n in names if n in persist.SECTIONS}})
        if not any(v is not None for v in previous.values()):
            previous = None
        if restored is None and previous is None and prepared is None:
            return None
        return OpenWrites(s.project, restored, previous, prepared)

    def input_written(self, writes: OpenWrites, what: str | None, exc: BaseException | None) -> None:
        """The worker's writes of `writes`: a save that succeeded settles what was kept (said when it was kept
        before); a save refused keeps its values for the next save that succeeds (W6); a line not written keeps
        the sections not restored (N22). The caller says an error in words."""
        if exc is None:
            if writes.prepared is not None:
                text = self._settle(writes.project, writes.prepared)
                if text:
                    self._say_saved(text)
        elif what == "save" and writes.prepared is not None:
            self._held.set(writes.project, writes.prepared.values, writes.prepared.stamps)

    def _take(self, project: Project) -> None:
        self.screen.set_project(project)
        self._pending = self._replace = self._to_restore = None
        self._joined = False
        text = self._kept_elsewhere()
        if text:                                # a move to another project: no line kept that names it in use
            self._say_saved(text)

    def say_recovered(self, project: Project, listed) -> None:
        """Step 1 says which run folders the open listed (lead ruling 133 (a)(2)); nothing for another project."""
        text = recovered.words(project.root.name, listed)
        self.screen.series_view.recovered_text.setText(text)
        self.screen.series_view.recovered_text.setVisible(bool(text))

    def checkpoint(self) -> tuple:
        """The session's project and what opening images changes before their input is in the project."""
        return (self.screen.session.project, self._pending, self._replace, self._joined,
                self.screen.series_view.project_text.text(), self.screen.save_text.text())

    def roll_back(self, state: tuple) -> None:
        """An open refused or not written (review round 3 W4): the project, its line and what waited, as before."""
        project, self._pending, self._replace, self._joined, text, line = state
        self._to_restore = None
        if project is not self.screen.session.project:
            self.screen.set_project(project)
        self._say(text)
        self._say_saved(line)               # the line above the steps too, as before the open (review round 7 W8)

    # ---------------------------------------------------------------- Open project...
    def choose(self) -> None:
        path = QFileDialog.getExistingDirectory(self.screen, "Open a K-DIC project (its .kdicproj folder)",
                                                last_folder.last_folder())
        if path:
            self.open_path(Path(path))

    def open_path(self, root) -> bool:
        """Start opening the project folder `root`: False at once when an engine job goes, else True; the project is
        read, refused in words or opened by the worker, and `project_read` takes it (SeriesView.project_opened)."""
        sc, root = self.screen, Path(root)
        if sc.refuse_if_busy(sc.series_view.refusals, f"Opening the project {root.name}"):
            return False
        return sc.series_view.open_project_path(root)

    def project_read(self, opened: ProjectOpened) -> bool:
        """The worker has read the project and written its line: it becomes the session's, clean, and its last input
        is reopened by the worker."""
        sc, project = self.screen, opened.project
        sc.series_view.refusals.clear_refusals()
        sc.series_view.e5_box.setChecked(project.kind == e5.KIND)
        self._take(project)
        self.say_recovered(project, opened.recovered)
        self._start_clean()
        self._pending = project
        self._reopen_input(project, opened.last, opened.there)
        sc.show_step(sc.series_view)
        return True

    def _start_clean(self) -> None:
        """Nothing of the images or values open before stays under the project opened (nothing is written)."""
        sc = self.screen
        sc.set_series(None)
        sc.series_view.clear_table()
        sc.session.scale = ScaleInput()
        sc.settings_view.show_scale(sc.session.scale)
        sc.settings_view.statics.set_statics([], write=False)
        sc.roi_view.clear()
        sc.set_settings_base(None)
        self._set_with = dict.fromkeys(persist.SECTIONS)
        self._statics_with = None
        self._held.drop(sc.session.project)     # its values not saved are no longer in use (X16); others' stay
        self._say_saved(self._kept_elsewhere())

    def _reopen_input(self, project: Project, last: dict | None, there: bool) -> None:
        sv, name = self.screen.series_view, project.root.name
        if last is None:
            self._say(f"Project {name}: nothing restored: it names no images yet. Open its images here.")
            return
        path = Path(last["path"])
        if not there:
            self._say(f"Project {name}: nothing restored: its images at {path} are not there. No images are open: "
                      "open them here (Open image folder or Open record).")
            return
        # what the open's checkpoint holds: the words of an open that ends without its images (lead ruling 100 (a)(3))
        self._say(f"Project {name}: its images at {path} could not be opened (the reasons are below); nothing "
                  "restored.")
        # read by the engine worker (lead ruling 96 (c)); the last folder stays the project the member chose
        opener = sv.open_record_path if last.get("kind") == "record" else sv.open_folder_path
        if opener(path, remember=False):
            self._say(f"Project {name}: opening its images at {path}; what was saved with them comes back once they "
                      "are open.")
