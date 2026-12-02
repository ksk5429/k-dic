# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The parts of `ProjectIO` a run uses, moved out of project_io.py by the 400-line limit (lead ruling 41 (d)): a run's
entry in project.json's list of runs, in two halves for a run's end (SC-010; lead ruling 82 (d)), and the retry of
values kept from refused saves at the Run press, its writes made by the engine worker (SC-010; lead ruling 95 (d))."""
from __future__ import annotations

from pathlib import Path

from kdic_gui.screens.analyse.model import persist
from kdic_gui.screens.analyse.model import refusals as R
from kdic_gui.screens.analyse.model.project import Project
from kdic_gui.screens.analyse.views.held_values import Prepared
from kdic_gui.screens.analyse.worker import Job


def write_prepared(items: tuple) -> tuple:
    """On the engine worker: each (project, Prepared) of `items` written as its project's sections; the OSError of
    each write, or None when it is written. Any other error is raised (the caller keeps every value then)."""
    refused = []
    for project, prepared in items:
        try:
            project.set_sections(prepared.sections)
        except OSError as exc:
            refused.append(exc)
        else:
            refused.append(None)
    return tuple(refused)


class RunRecord:
    def begin_run(self, project: Project, run_dir) -> Prepared:
        """`add_run` in two halves, for a run's end (SC-010; lead ruling 82 (d)): the sections made here on the GUI
        thread, written by the engine worker (`prepared.sections`), then `end_run` with the write's OSError or None."""
        self._runs.append((project.key, Path(run_dir)))
        return self._prepare(project, ("runs",))

    def end_run(self, project: Project, prepared: Prepared, exc: BaseException | None) -> None:
        """A write that failed keeps the run with the values not saved (the next save that succeeds lists it)."""
        if exc is not None:
            self._held.set(project, prepared.values, prepared.stamps)
            return
        text = self._settle(project, prepared)
        if text:
            self._say_saved(text)

    def retry_job(self) -> Job | None:
        """`retry` for the Run press, its writes on the engine worker: each project's sections with the values kept
        for it, made here (no file is touched), written by the job (`write_prepared`); `retried` then settles what the
        job returns. None when no value is kept."""
        items = tuple((p, self._prepare(p, ())) for p in self._held.projects())
        return Job("retry", write_prepared, {"items": items}, "retry") if items else None

    def retried(self, items: tuple, refused: tuple | None) -> None:
        """What a retry job wrote: each project's values saved now, or kept with the words why (as `retry` says them);
        `refused` None (the job failed otherwise, or never ran) keeps every value as it was."""
        texts = []
        for (project, prepared), exc in zip(items, refused or ()):
            if exc is None:
                texts.append(self._settle(project, prepared))
            else:
                self._held.set(project, prepared.values, prepared.stamps)
                texts.append(self._not_saved(project, exc))
        if any(texts):
            self._say_saved(" ".join(t for t in texts if t))

    def unsaved(self) -> tuple:
        """The names not saved in the session's project (what a run's folder then records for it)."""
        return self._unsaved_in(self.screen.session.project)

    def _not_saved(self, project: Project, exc: OSError) -> str:
        """The words for the values kept for this project after the refused save `exc` (review rounds 5 W6, 7 N27)."""
        held = self._held.entry(project)[0]
        names, own = tuple(held), self._own(project)
        verb = "is" if persist.was(names) == "was" else "are"
        it = "it" if verb == "is" else "them"
        used = own or all(n == "runs" or held[n] == self._section(n, project) for n in names)
        then = (f"your next change then saves {it}" if own
                else "K-DIC tries again when a run starts and when the window closes")
        return (f"Project {project.root.name}: the {persist.listed(names)} {'in use' if used else 'set in it'} "
                f"{verb} not saved: K-DIC could not write to the project: {R.os_error(exc)}. A later "
                f"session would not get {it}. Close the program that holds the file (a sync client, a backup or "
                f"a virus scanner), or make the project folder writable; {then}.")
