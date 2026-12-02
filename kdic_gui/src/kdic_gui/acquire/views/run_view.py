# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 5, the run: Acquire checks the plan against the camera again and starts the run on the worker thread only
when every check passes (before the first image, spec 001 FR-013, FR-020); progress per image; a Stop that finishes
or discards the image in progress: after at least one complete programme step the record is sealed (a clean end),
within the first step it stays incomplete (the lead's ruling of 2026-10-25); the run's labels and, without a DAQ,
"traditional DIC: no DAQ time" (FR-027). At a load step the core asks the operator to set the load: the prompt is
shown with a Continue button (or Stop); the run's end names the planned steps not taken (contract §3a)."""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from kdic_gui.acquire.port import AcquireRefused
from kdic_gui.acquire.texts import refuse
from kdic_gui.acquire.views.common import RefusalBox, wrapped
from kdic_gui.acquire.worker import AcquireWorker


def not_taken_words(step: dict) -> str:
    """'hold 1 (cut short, 1 of 3 images saved)' or 'hold 2 (not started)', as `kdic-acquire run` prints them."""
    saved = (f", {step.get('n_images_saved', 0)} of {step.get('n_images_planned', '?')} images saved"
             if step.get("status") == "cut short" else "")
    return f"{step.get('label')} ({step.get('status', 'not taken')}{saved})"


def missed_words(missed) -> str:
    """The photos a camera drop-out missed, by frame and step (ACQ-GUI c; X5-DROP)."""
    named = ", ".join(f"frame {m.get('frame_index')} ({m.get('step')})" for m in missed)
    return (f"Photos missed in a camera drop-out (never taken late, never renumbered): {named}. Each is a row of "
            "frame_times.csv with its reason; README.md lists the drop-outs.")


def waits_for_camera(refusal) -> float:
    """The wait of a run whose check found the camera away (ACQ-GUI c), 0 when the run would not wait for it."""
    details = refusal.details or {}
    return float(details.get("wait_s") or 0) if details.get("camera_away") else 0.0


class RunView(QWidget):
    record_ready = Signal(object)  # the record's path

    def __init__(self, session, form_source: Callable, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("acquire_run")
        self.session, self.form_source = session, form_source
        self.worker = AcquireWorker(session.backend, self)
        self.worker.event.connect(self._event)
        self.worker.finished.connect(self._finished)
        self.worker.refused.connect(self._refused)
        self.worker.failed.connect(self._failed)
        layout = QVBoxLayout(self)
        self.banner = wrapped("", "run_banner")
        layout.addWidget(self.banner)
        row = QHBoxLayout()
        self.acquire_button = QPushButton("Acquire")
        self.acquire_button.setObjectName("acquire")
        self.acquire_button.clicked.connect(self.acquire)
        self.stop_button = QPushButton("Stop (sealed after a complete step, else incomplete)")
        self.stop_button.setObjectName("stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        self.continue_button = QPushButton("Continue (the load is set and held)")
        self.continue_button.setObjectName("operator_continue")
        self.continue_button.setEnabled(False)
        self.continue_button.clicked.connect(self.continue_step)
        row.addWidget(self.acquire_button)
        row.addWidget(self.continue_button)
        row.addWidget(self.stop_button)
        layout.addLayout(row)
        self.refusal_box = RefusalBox(self)
        layout.addWidget(self.refusal_box)
        self.state = wrapped("Not started.", "run_state")
        layout.addWidget(self.state)
        self.prompt = wrapped("", "operator_prompt")  # a load step's instruction while the run waits for it
        self.prompt.setStyleSheet("font-weight:bold;")
        layout.addWidget(self.prompt)
        self._prompt_label: str | None = None
        self.log = QPlainTextEdit()
        self.log.setObjectName("run_log")
        self.log.setReadOnly(True)
        layout.addWidget(self.log)
        self.refresh()

    def refresh(self) -> None:
        self.banner.setText(f"This run: {self.session.run_banner()}")

    def acquire(self) -> bool:
        """Check again, then start; False (with the refusal shown) when anything refuses before the first image."""
        self.refresh()
        if self.worker.busy:
            self.refusal_box.show_refusal(refuse("R-BUSY", "an acquisition is already running").refusal)
            return False
        said = "Acquiring..."
        try:
            self.session.check(self.form_source())
        except AcquireRefused as exc:
            wait = waits_for_camera(exc.refusal)  # the camera is away: the run waits for it at its open (ACQ-GUI c)
            if not wait:
                return self._refused_before(exc.refusal)
            said = (f"The camera does not answer ({exc.refusal.cause}): the run waits up to {wait:g} s for it at the "
                    "open, then checks the plan again before the first image; press Stop to end the wait.")
        try:
            plan = self.session.plan(self.form_source())
        except AcquireRefused as exc:
            return self._refused_before(exc.refusal)
        self.refresh()  # the clock tie as this check found it (audit GA-04)
        self.refusal_box.clear_refusal()
        self.session.log("acquire")
        self.log.clear()
        if not self.worker.start(plan, tuple(self.session.journal)):
            return False
        self.acquire_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.state.setText(said)
        return True

    def _refused_before(self, refusal) -> bool:
        self.refresh()
        self.refusal_box.show_refusal(refusal)
        self.state.setText("Refused before the first image: no image was taken.")
        return False

    def stop(self) -> None:
        self.session.log("stop")
        self._clear_prompt()
        self.worker.stop()
        self.state.setText("Stopping: the image in progress finishes or is discarded...")

    def continue_step(self) -> None:
        """The operator set the load named by the prompt: the run takes that step's images."""
        if self._prompt_label is None:
            return
        self.session.log("operator_continue", label=self._prompt_label)
        self._clear_prompt()
        answer = getattr(self.session.backend, "answer_operator", None)
        if answer is not None:
            answer(True)

    def _clear_prompt(self) -> None:
        self._prompt_label = None
        self.prompt.setText("")
        self.continue_button.setEnabled(False)

    def _event(self, event) -> None:
        if event.kind == "operator_prompt":
            self._prompt_label = event.data.get("label")
            self.prompt.setText(f"Waiting for the operator: {event.data.get('text')} Then press Continue (or Stop).")
            self.continue_button.setEnabled(True)
            self.log.appendPlainText(f"operator: {event.data.get('text')}")
        elif event.kind == "image":
            d = event.data
            saved = "safely saved" if d.get("saved", True) else "NOT saved"
            self.log.appendPlainText(f"image {d.get('frame')}: {d.get('file_name')} ({d.get('step')}; {saved})")
        else:
            self.log.appendPlainText(f"{event.kind}: {event.data}")

    def _idle(self) -> None:
        self._clear_prompt()
        self.acquire_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def _finished(self, result) -> None:
        self._idle()
        word = "SEALED" if result.state == "sealed" else "INCOMPLETE (never sealed)"
        reason = f": {result.reason}" if result.reason else ""
        lines = [f"Run ended {word}{reason}. {result.n_saved} images safely saved. Record: {result.path}"]
        not_taken = getattr(result, "steps_not_taken", ())
        if not_taken:  # contract kdic_acquire_api.md §3a: the steps not taken, never only the completed count
            lines.append("Planned steps not taken: " + ", ".join(not_taken_words(s) for s in not_taken) + ".")
        missed = getattr(result, "photos_missed", ())
        if missed:  # ACQ-GUI c: the photos a camera drop-out missed, named
            lines.append(missed_words(missed))
        note = getattr(result, "camera_note", None)
        if note:  # PriorityMode 0 not answered OK (audit GA-06)
            lines.append(note)
        self.state.setText("\n".join(lines))
        stop = getattr(result, "stop", None)
        if result.refusal is not None and result.refusal.rule_id != "R-STOP":
            self.refusal_box.show_refusal(result.refusal)
        elif stop is not None or result.refusal is not None:  # the operator's Stop: not a refusal (audit GA-15)
            self.refusal_box.show_stop(stop if stop is not None else result.refusal)
        self.record_ready.emit(result.path)

    def _refused(self, refusal) -> None:
        self._idle()
        if refusal.rule_id == "R-STOP":  # the operator's Stop during the run's own check (audit GA-13, GA-15)
            self.refusal_box.show_stop(refusal)
            self.state.setText("Stopped before the first image: no image was taken and no record was made.")
        else:
            self.refusal_box.show_refusal(refusal)
            self.state.setText("Refused by the acquisition core before the run could proceed.")

    def _failed(self, message: str) -> None:
        self._idle()
        self.refusal_box.show_message(f"The acquisition stopped with an error: {message}. Open the record view: a "
                                      f"record without its seal is incomplete.")
        self.state.setText("Stopped with an error.")

    def shutdown(self, timeout_s: float = 2.0) -> bool:
        return self.worker.shutdown(timeout_s)
