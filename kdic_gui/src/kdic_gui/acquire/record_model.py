# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The record view's model (spec 001 FR-029 to FR-032, Story 2 scenarios 3 and 4): a sealed record with its folder,
file count and "checksums OK"; an incomplete record, never shown as complete, with each image received, safely saved
or lost, and its recovery checksum list written over the files present when the view opens it; a damaged record
naming its files; and the hand-off "Analyse this record" (contract gui_shell_and_worker.md §2). Qt-free."""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from kdic_gui.acquire.port import ImageNote, LiveFrame, RecordStatus, Recovery
from kdic_gui.acquire.liveview import refuse_as_input
from kdic_gui.acquire.texts import IMAGE_WORDS, NO_ANALYSIS, refuse


@dataclass(frozen=True)
class ImageRow:
    file_name: str
    received: str  # yes | no
    saved: str  # yes | no
    status: str  # saved | lost | rejected | changed
    reason: str | None
    notes: tuple[str, ...] = ()  # the image note's own labels, e.g. the power-gate statement (lead ruling 87 (c))

    @property
    def words(self) -> str:
        return IMAGE_WORDS[self.status]


@dataclass(frozen=True)
class RecordSummary:
    status: RecordStatus
    headline: str
    images: tuple[ImageRow, ...]
    recovery: Recovery | None

    @property
    def labels(self) -> tuple[str, ...]:
        return self.status.labels

    @property
    def path(self) -> Path:
        return self.status.path

    def detail_lines(self) -> list[str]:
        s = self.status
        lines = [f"Labels: {', '.join(s.labels) or '(none)'}", f"Data origin: {s.data_origin or 'not stated'}",
                 f"Made by: {s.build_label or 'not stated'}"]
        if s.daq_link:
            lines.append(f"DAQ: {s.daq_link}")
        if s.sums_sha256:
            lines.append(f"Checksum list (SHA256SUMS) fingerprint: {s.sums_sha256}")
        lines += [f"Problem: {p}" for p in s.problems]
        return lines

    def recovery_lines(self) -> list[str]:
        if self.recovery is None:
            return []
        r = self.recovery
        if not r.written and not r.files:   # nothing written and no list there: never said present (audit GACQ-5)
            return [f"No recovery checksum list: {r.note}."]
        head = ("Recovery checksum list written now" if r.written else "Recovery checksum list (already present)")
        return [f"{head}: {len(r.files)} files present. {r.note}. It is never a seal: the record stays incomplete."] + \
            [f"{sha}  {name}" for name, sha in r.files]


def image_row(note: ImageNote, record_labels: tuple[str, ...] = ()) -> ImageRow:
    """The image's row; its note's labels kept, those the record itself carries said once in the details (GR2-3)."""
    if not note.durable or note.sha256_now is None:
        status = "lost"
    elif note.sha256_recorded is not None and note.sha256_now != note.sha256_recorded:
        status = "changed"
    elif not note.measurement:
        status = "rejected"
    else:
        status = "saved"
    return ImageRow(note.file_name, "yes" if note.received else "no",
                    "yes" if status in ("saved", "rejected", "changed") else "no", status, note.reason,
                    tuple(label for label in note.labels if label not in record_labels))


def _headline(s: RecordStatus) -> str:
    if s.state == "sealed":
        return f"Record sealed: {s.path}  |  {s.n_files} files  |  checksums OK"
    if s.state == "incomplete":
        return f"INCOMPLETE record (never sealed; it never counts as complete): {s.path}"
    if s.state == "damaged":
        return f"DAMAGED record: {s.path}. " + "; ".join(s.problems)
    return f"Not a record: {s.path}. " + "; ".join(s.problems)


def summarise(backend, path: Path) -> RecordSummary:
    """Read a record through the core; an incomplete record gets its recovery checksum list first (FR-029)."""
    status = backend.record_status(Path(path))
    recovery = None
    if status.state == "incomplete":
        recovery = backend.recover(status.path)
        status = backend.record_status(status.path)
    images = () if status.state == "not_a_record" else tuple(image_row(n, status.labels)
                                                             for n in backend.image_notes(status.path))
    return RecordSummary(status, _headline(status), images, recovery)


def handoff_request() -> Callable[[Path], bool] | None:
    """`kdic_gui.handoff.request_analysis` once lane GUI's hand-off module exists (looked up at call time)."""
    try:
        module = importlib.import_module("kdic_gui.handoff")
    except ImportError:
        return None
    return getattr(module, "request_analysis", None)


def analyse_this_record(summary, request: Callable[[Path], bool] | None) -> str:
    """Send a sealed record to the Analyse tab; the words to show. Preview frames and unsealed records are refused."""
    if isinstance(summary, LiveFrame):
        refuse_as_input(summary, "analysis")
    if summary.status.state != "sealed":
        raise refuse("R-HANDOFF", f"the record is {summary.status.state}, not sealed: {summary.path}")
    if request is None or not request(summary.path):
        return NO_ANALYSIS
    return f"Sent to the Analyse tab: {summary.path}"
