# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The run lifecycle (plan "Design in one page" item 1; data-model §7; FR-019, FR-020, SC-007; lead ruling 60).

The points preview first, on the GUI thread: its refusal means nothing runs. Then one worker job per step: `folder`
names the run's folder (a listing of the project's runs, kept off the GUI thread: SC-010, lead ruling 95 (d)), then,
on the facade's run-folder API (ruling 60 (a)): `check` (`kdic.check_run` with the run's own folder and export: its seed
search reports progress and stops on Cancel, ruling 60 (c)), `analyse` (`kdic.run_analysis`, which writes
run_info.json), `strain` when a strain method is chosen, `noise_floor` when static images are marked, then
`floor_record` (`kdic.save_floor`: the measured floor as `<run>-noise-floor` beside the run folder, `model.floor_record`)
and `report_run` with that floor folder, so the report never says "no static images" of a run that had some.
A refusal of the check, or `RunRefused` from run_analysis, ends the run "refused" with the refusals in words; nothing
was written (ruling 60 (b)). A RunRefused that carries an `exit_code` is a run that started and gave no field (unit
T8-DEFAULT, W3): it ends as an error whose reason is the engine's `plain_sentence`, and its folder's state is read.
So does one from the check (an internal error of the check: exit code 5, nothing written; unit T9-CRASH, T8-RUNX2's
q3), and any failed job whose error carries a `plain_sentence` (an operating-system error) is said in those words.
The floor is measured at the settings the run used, its folder's settings.json (read on the worker,
`floor_at_run_settings`): a robust run solves with settings of its own choice, and the report's A10 row binds the
floor to them (lead ruling 247, item 6). Cancel stops the current job between engine blocks and no later step starts, even when
the step had already returned (review round 1, RW3): a run cancelled by the member reads "cancelled", never complete.
The state shown is `kdic.run_state(folder)` when the folder exists, plus the error reason the worker caught: a run
that failed or was cancelled never looks complete; one that ended before its folder existed says so and never asks
the engine about a folder that is not there. A later step that is not in this build yet is a note, not a failure.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, Signal

from kdic_gui.screens.analyse.backend import EngineUnavailable
from kdic_gui.screens.analyse.model import floor_record, frames
from kdic_gui.screens.analyse.model import refusals as R
from kdic_gui.screens.analyse.model.roi import preview
from kdic_gui.screens.analyse.worker import Job


@dataclass
class RunOutcome:
    run_dir: Path | None               # None only when the worker could not name it (nothing was written)
    state: str = "incomplete"          # complete | cancelled | incomplete | error
    result: object = None
    strain: object = None
    floor: object = None
    floor_dir: Path | None = None      # the floor's folder beside the run, once saved (model.floor_record)
    report: str | None = None
    reason: str | None = None
    notes: list[str] = field(default_factory=list)
    refusals: list = field(default_factory=list)      # ShownRefusal: why the run was refused before it started
    spec: object = None
    display: object = None             # what the results are drawn over (runspec.RunDisplay, review round 1 RB1)
    written: bool | None = False       # the run folder exists (read on the engine worker at the run's end); None
                                       # when that read failed: unknown, so the run is not listed (ruling 95 (d))
    scope_label: str | None = None     # the run's output label (kdic.scope_label), read on the engine worker at the
                                       # run's end for a folder it reads complete (unit SCOPE-WIN); None: not read
    scope_unread: str | None = None    # "scope_label: <reason>" when that call raised (None: read, or no such name)


def floor_at_run_settings(engine, noise_floor, *, run_dir, **kwargs):
    """On the engine worker: `noise_floor` (the engine's) at the settings of the run folder `run_dir`, its
    settings.json: the settings the run used, which a robust run chooses itself (module docstring)."""
    doc = json.loads((Path(run_dir) / "settings.json").read_text(encoding="utf-8"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # the run's own settings: warned when the run was set up
        settings = engine.AnalysisSettings.from_document(doc)
    return noise_floor(settings=settings, **kwargs)


def folder_state(engine, run_dir: Path, *, label: bool = True) -> tuple:
    """On the engine worker at a run's end: (the folder exists, the engine's state of it, a note or None, the run's
    output label or None, the reason it could not be read or None). The label (`kdic.scope_label`: about a second, it
    hashes the package; unit SCOPE-WIN) is read once, here, for a folder the engine reads complete, and only with
    `label`: never on the window's thread (`_end`'s fallback). A label that cannot be read never fails the run."""
    if not Path(run_dir).is_dir():
        return False, None, None
    try:
        state = engine.run_state(run_dir)
    except EngineUnavailable as exc:
        return True, "incomplete", str(exc)
    if state != "complete" or not label:
        return True, state, None
    try:
        return True, state, None, engine.get("scope_label")(run_dir), None
    except EngineUnavailable as exc:        # an engine without the name: the shell's label, as before
        return True, state, f"scope_label: {exc}", None, None
    except Exception as exc:  # noqa: BLE001 - the run stays complete; the reason is said (lead ruling, question 1)
        return True, state, f"scope_label: {exc}", None, f"scope_label: {exc}"


class RunPipeline(QObject):
    stage = Signal(str)
    progress = Signal(object)
    frame = Signal(object)             # a finished image's read-only report (kdic.frame_reports; model.frames)
    named = Signal(object)             # the run's folder (Path), once the worker has named it
    preparing = Signal()               # this run compiles the engine's kernels first (lead ruling 96 (c))
    finished = Signal(object)          # RunOutcome

    def __init__(self, engine, worker, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._engine, self._worker = engine, worker
        worker.set_cancelled_exceptions((engine.exception("Cancelled"),))
        worker.finished.connect(self._on_finished)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        worker.progress.connect(self._on_progress)
        self._handle = None
        self._outcome: RunOutcome | None = None
        self._steps: list = []
        self._cancel_requested = False
        self._ending: str | None = None
        self._first: Callable | None = None
        self.first_handle = None
        self._probe = None                 # the worker's job that asks whether this run compiles the engine first
        self.stage_name: str | None = None
        self.refusals: list[R.ShownRefusal] = []
        self.grid = None                   # the last check's points preview (where the run's points are)

    @property
    def running(self) -> bool:
        return self._outcome is not None

    # ---------------------------------------------------------------- check
    def check(self, spec, shape) -> list[R.ShownRefusal]:
        """The GUI thread's own check: the points preview (no image is read). The engine's check is a worker job."""
        p = self.grid = preview(self._engine, shape, spec.settings, getattr(spec, "roi_mask_array", None))
        return [p.refusal] if p.refusal is not None else []

    # ---------------------------------------------------------------- run
    def start(self, spec, *, shape, display=None, first: Callable | None = None,
              folder: Callable | None = None) -> bool:
        """False with `refusals` when the preview refuses; else True at once, and the outcome (complete, refused,
        cancelled, incomplete or error) comes with `finished`. `folder`, when given, names the run's folder on the
        engine worker (it lists the project's runs: no file-system work at the Run press, SC-010; lead ruling 95 (d)):
        the spec's `out` becomes what it returns, `named` says so, and then the check job and `first(spec)` (the run's
        start line, the caller's job: its handle is `first_handle`, its signals the caller's) are queued. The check
        goes first, so a slow journal write never delays the run's first engine call."""
        if self.running:
            raise RuntimeError("a run is already going; cancel it or wait for it to end")
        self.refusals = self.check(spec, shape)
        if self.refusals:
            return False
        out = None if spec.out is None else Path(spec.out)
        self._outcome = RunOutcome(out, spec=spec, display=display)
        self._steps, self._cancel_requested, self._first, self.first_handle = [], False, first, None
        if folder is None:
            self._begin()
        else:
            self.stage_name = "folder"
            self._handle = self._worker.submit(Job("folder", folder, {}, "folder"))
        return True

    def _named(self, run_dir) -> None:
        """The run's folder, named by the worker: then the run itself. Cancel before it came: the name is dropped, so
        nothing names a folder that is never made (lead ruling 97 (d)(3))."""
        out = self._outcome
        if self._cancel_requested:
            self._end_unwritten(out, None)
            return
        out.run_dir = Path(run_dir)
        out.spec = dataclasses.replace(out.spec, out=out.run_dir)
        self.named.emit(out.run_dir)
        try:
            self._begin()
        except RuntimeError as exc:         # the worker is shut down (the window closes): nothing more runs
            out.reason = str(exc)
            self._end_unwritten(out, None)

    def _begin(self) -> None:
        spec = self._outcome.spec
        try:
            call, unavailable = self._engine.get("check_run"), None
        except EngineUnavailable as exc:
            call, unavailable = None, exc
        if call is not None:
            probe = getattr(self._engine, "first_run_compiles", None)   # on the worker, just before the check
            self._probe = self._worker.submit(Job("probe", probe, {}, "probe")) if probe is not None else None
            self._submit("check", call, spec.check_kwargs())
            if self._outcome is None:       # the worker is shut down: the run has ended
                return
        self.first_handle = self._worker.submit(self._first(spec)) if self._first is not None else None
        if unavailable is not None:
            self._refused([R.unavailable(unavailable)])

    def _refused(self, refusals) -> None:
        unique = []
        for r in refusals:
            if r.text() not in {u.text() for u in unique}:
                unique.append(r)
        self.refusals = unique
        self._outcome.refusals = list(unique)
        self._steps = []
        self._end("refused")

    def cancel(self) -> None:
        if self._handle is not None and self._handle.job.kind == "state":
            return                          # every step has ended; the folder's state is being read, as the run left it
        if self._handle is not None and self._handle.job.kind == "folder":
            self._cancel_requested = True   # its name comes first (a listing that ends by itself); then nothing runs
            return
        if self._outcome is not None:
            self._cancel_requested = True
        self._steps = []
        if self._handle is not None:
            self._worker.cancel(self._handle)

    def _submit(self, name: str, call, kwargs: dict) -> None:
        """The run's next step on the worker. Once the worker is shut down (the window closed while the previous step
        ran; lead ruling 117 (a)), nothing more runs: the run ends in error and its folder's state is read."""
        self.stage_name = name
        self.stage.emit(name)
        try:
            self._handle = self._worker.submit(Job(name, call, kwargs, name))
        except RuntimeError as exc:
            self._outcome.reason, self._steps = f"{name} did not start: {exc}", []
            self._end("error")

    def _queue_after_analyse(self, result) -> None:
        e, spec = self._engine, self._outcome.spec
        qoi = spec.settings.qoi
        steps = []
        if qoi.has_strain:
            steps.append(("strain", "strain", {"result": result, "method": qoi.strain_method,
                                                "measure": qoi.measure, "window_points": qoi.window_points,
                                                "scale": spec.settings.scale}))
        if spec.static_images:
            mask = {} if spec.roi_mask_image is None else {"roi_mask_image": spec.roi_mask_image}
            steps.append(("noise_floor", "noise_floor", {"static_images": list(spec.static_images),
                                                          "run_dir": spec.out, **mask,
                                                          "execution": e.Execution(profile="reference")}))
        steps.append(("report", "report_run", {"run_dir": spec.out}))
        self._steps = steps

    def _next(self) -> None:
        if self._cancel_requested:
            self._end()
            return
        while self._steps:
            name, api, kwargs = self._steps.pop(0)
            try:
                call = self._engine.get(api)
            except EngineUnavailable as exc:
                self._outcome.notes.append(f"{name}: {exc}")
                continue
            if name == "noise_floor":                    # at the run's own settings (module docstring)
                call = functools.partial(floor_at_run_settings, self._engine, call)
            self._submit(name, call, kwargs)
            return
        self._end()

    def _end(self, state: str | None = None) -> None:
        """The run's end: the folder's state is read by the engine worker (SC-010: a stat on the GUI thread took 0.26 s
        under load; lead ruling 89 (f)), then `_ended`. A refused run made no folder and reads nothing."""
        out = self._outcome
        if state == "refused":
            self._end_unwritten(out, state)
            return
        self._ending = state
        try:
            self._handle = self._worker.submit(Job("state", folder_state, {"engine": self._engine,
                                                                           "run_dir": out.run_dir}, "state"))
        except RuntimeError:                # the worker is shut down (the window closes): read here, as before,
            self._ended(folder_state(self._engine, out.run_dir, label=False))   # with no label (SCOPE-WIN)
            return
        self.stage_name = "state"

    def _ended(self, read) -> None:
        state, out = self._ending, self._outcome
        written, engine_state, note, *rest = read           # three items, or five with the label (folder_state)
        out.written = written
        out.scope_label, out.scope_unread = (*rest, None, None)[:2]
        if written is False:                                 # ended before its folder: nothing written
            self._end_unwritten(out, state)
            return
        if note:
            out.notes.append(note)
        out.state = state if state == "error" else engine_state
        if state == "error" and engine_state == "complete":
            out.notes.append("the engine marked the folder complete although a step failed")
        if self._cancel_requested and out.state != "error":
            out.state, out.reason = "cancelled", out.reason or "cancelled by you"
            if engine_state == "complete":
                out.notes.append("cancelled after the engine had finished its current step: the later steps "
                                 "(strain, noise floor, report) did not run")
        self._finish(out)

    def _end_unwritten(self, out: RunOutcome, state: str | None) -> None:
        """Lead ruling 60 (b): no run folder, so no engine state to read; the outcome says why and nothing hangs."""
        if state == "refused":
            out.state = "refused"
        elif self._cancel_requested:
            out.state, out.reason = "cancelled", out.reason or "cancelled by you before the run folder was made"
        else:
            out.state = "error"
            out.reason = out.reason or "the run ended before its folder was made"
        if out.state != "refused":
            named = f" ({out.run_dir.name})" if out.run_dir is not None else ""
            out.notes.append(f"no run folder was made{named}: nothing was written")
        self._finish(out)

    def _finish(self, out: RunOutcome) -> None:
        self._cancel_requested = False
        self._outcome, self._handle, self.stage_name, self._ending = None, None, None, None
        self.finished.emit(out)

    # ---------------------------------------------------------------- worker signals
    def _mine(self, handle) -> bool:
        return self._outcome is not None and handle is self._handle

    def _on_progress(self, handle, p) -> None:
        if self._mine(handle):
            (self.frame if frames.is_report(p) else self.progress).emit(p)

    def _on_finished(self, handle, value) -> None:
        if self._probe is not None and handle is self._probe:
            self._probe = None
            if value is True and self._outcome is not None:
                self.preparing.emit()
            return
        if not self._mine(handle):
            return
        out, name = self._outcome, handle.job.kind
        if name == "folder":
            self._named(value)
            return
        if name == "state":
            self._ended(value)
            return
        if name == "check":
            if value:
                self._refused([R.from_engine(r) for r in value])
            elif self._cancel_requested:
                self._end()
            else:
                self._submit("analyse", frames.watched(self._engine), out.spec.run_kwargs(self._engine))
            return
        if name == "analyse":
            out.result = value
            if not self._cancel_requested:
                self._queue_after_analyse(value)
        elif name == "strain":
            out.strain = value
        elif name == "noise_floor":
            out.floor = value
            if floor_record.measured(value):            # saved beside the run before the report is asked for
                self._steps.insert(0, ("floor_record", "save_floor", {
                    "report": value.report, "folder": floor_record.folder_for(out.spec.out)}))
        elif name == "floor_record":
            out.floor_dir = floor_record.folder_for(out.spec.out)
            self._steps = [(n, api, {**kw, "floor": out.floor_dir} if n == "report" else kw)
                           for n, api, kw in self._steps]
        elif name == "report":
            out.report = value
        self._next()

    def _on_failed(self, handle, reason: str) -> None:
        if self._probe is not None and handle is self._probe:   # not known: nothing is said, the run goes on
            self._probe = None
            return
        if not self._mine(handle):
            return
        if handle.job.kind == "folder":                     # not named: no check, no folder, nothing written
            self._outcome.reason = f"the run's folder could not be named in the project's runs folder: {reason}"
            self._end_unwritten(self._outcome, None)
            return
        if handle.job.kind == "state":      # never complete when its folder could not be read; whether it exists is
            self._ended((None, "incomplete", f"the run folder's state could not be read: {reason}"))   # unknown
            return
        reason = getattr(handle.error, "plain_sentence", None) or reason   # the engine's own words (T9-CRASH)
        ended = getattr(handle.error, "exit_code", None) is not None and handle.job.kind in ("check", "analyse")
        if not ended and handle.job.kind in ("check", "analyse") and getattr(handle.error, "refusals", None):
            self._refused(R.from_exception(handle.error))        # RunRefused: before anything was written
            return
        if handle.job.kind in ("check", "analyse"):
            self._outcome.reason = reason
            self._steps = []
            self._end("error")
        else:
            self._outcome.notes.append(f"{handle.job.kind}: {reason}")
            self._next()

    def _on_cancelled(self, handle) -> None:
        if self._probe is not None and handle is self._probe:
            self._probe = None
        elif self._mine(handle) and handle.job.kind == "state":   # the worker shut down before it read the folder
            self._ended((None, "incomplete", "the run folder's state was not read: the engine worker stopped"))
        elif self._mine(handle) and handle.job.kind == "folder":    # the worker shut down before it named the folder
            self._outcome.reason = "the run's folder was not named: the engine worker stopped"
            self._end_unwritten(self._outcome, None)
        elif self._mine(handle):
            self._steps = []
            self._outcome.reason = "cancelled by you"
            self._end()
