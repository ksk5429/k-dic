# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The Acquire screens' port: what the screens ask of the acquisition core, as plain data (Qt-free, engine-free).

Contract draft by lane GUI builder A (2026-10-25) for the names the Acquire screens need beyond
`contracts/kdic_acquire_api.md` (which lists only `verify_record` and `image_notes`). Every type mirrors a public shape of
`kdic_acquire` (refusal, devices, plan, gate, run, record, verify), so the adapter on it, `kdic_gui.acquire_core`
(spec 002 T018, lane GUI-ACQ), only converts. Tests run the screens on the fake in
`kdic_gui/tests/fakes/acquire_backend.py`; a build without kdic_acquire gets `UnavailableBackend`
(kdic_gui.acquire.backend).

Plans are passed as the dict of `kdic_acquire.plan.RunPlan.to_dict()`: mode, purpose, camera, programme
{kind, steps[{label, n_images, interval_s, settle}]}, camera_settings, daq, daq_plan, checklist_confirmed, overrides,
operator {role, initials}, build_label, release_label.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

KINDS = ("camera", "daq")
STATUSES = ("SUPPORTED", "UNSUPPORTED", "UNVERIFIED", "SIMULATED")
RECORD_STATES = ("sealed", "incomplete", "damaged", "not_a_record")


@dataclass(frozen=True)
class Refusal:
    """A blocked action in words: the rule, the cause, the fix and the next step (spec 001 FR-022, spec 002 FR-018)."""

    rule_id: str
    rule: str
    cause: str
    fix: str
    next_step: str
    details: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("rule_id", "rule", "cause", "fix", "next_step"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"a refusal needs its {name} in words")

    def text(self) -> str:
        return (f"Refused by rule {self.rule_id} ({self.rule}).\nCause: {self.cause}\nFix: {self.fix}\n"
                f"Next step: {self.next_step}")


class AcquireRefused(Exception):
    """Raised by the port when an action is refused; carries the refusal shown to the user."""

    def __init__(self, refusal: Refusal) -> None:
        super().__init__(refusal.text())
        self.refusal = refusal


@dataclass(frozen=True)
class Capability:
    """One ability of a device; only SUPPORTED needs evidence, a raw_data record or a test id (spec 001 FR-008)."""

    name: str
    status: str
    evidence: str | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"capability status must be one of {STATUSES}, got {self.status!r}")
        if self.status == "SUPPORTED" and not self.evidence:
            raise ValueError(f"capability {self.name!r} is SUPPORTED without evidence")


@dataclass(frozen=True)
class Availability:
    """What the PC has for a backend, found without operating a device (spec 001 FR-003)."""

    state: str  # ready | driver_missing | package_missing | no_device | not_in_build | error
    message: str
    fix: str | None = None
    link: str | None = None


@dataclass(frozen=True)
class DeviceOption:
    backend_id: str
    kind: str
    model: str
    label: str
    simulated: bool
    availability: Availability
    capabilities: tuple[Capability, ...] = ()


@dataclass(frozen=True)
class NotInBuild:
    kind: str
    model: str
    reason: str


@dataclass(frozen=True)
class ChecklistItem:
    """A body setting the cable cannot read: the operator ticks it; the first image proves it (FR-014)."""

    item_id: str
    text: str
    menu_path: str


@dataclass(frozen=True)
class GateRow:
    """One row of the settings check: plan against the camera's read-back (FR-013)."""

    setting: str
    plan: Any
    camera: Any
    source: str | None
    status: str  # ok | mismatch | not_readable | not_planned
    rule_id: str


@dataclass(frozen=True)
class Cost:
    n_images: int
    duration_s: float
    duration_label: str  # "planning value" until measured on this set-up (FR-019)
    operator_waits: int
    disk_bytes: int
    power: dict


@dataclass(frozen=True)
class CheckReport:
    root: Path
    data_origin: str  # simulated | physical
    rows: tuple[GateRow, ...]
    cost: Cost
    warnings: tuple[str, ...] = ()
    overridable: tuple[str, ...] = ()  # failed block checks that may be overridden (P10 only, FR-021)
    tie: tuple[bool, str] | None = None  # the DAQ-clock tie's outputs: (provided, why), None without a DAQ (D-77b)
    camera_note: str | None = None  # the camera's line when it was not given back its buttons (PriorityMode 0)


@dataclass(frozen=True)
class LiveFrame:
    """A live-view (HDMI) frame: for aiming and focus only, labelled PREVIEW, never a measurement image (FR-012)."""

    pixels: Any
    t_host_ns: int
    label: str = "PREVIEW"
    source: str = "HDMI"


@dataclass(frozen=True)
class ProbeResult:
    """One probe image: not part of the series (FR-016); its per-file check (FR-015). `preview`: the image as an
    8-bit grey array (height, width) at full size for the Live view, display only (None: not drawn); `kept`: the image
    goes into the next run's record (D-44a; audit GA-09)."""

    file_name: str
    passed: bool
    rule_id: str | None
    cause: str | None
    details: dict = field(default_factory=dict)
    camera_note: str | None = None  # as CheckReport.camera_note
    preview: Any = None
    kept: bool = False


@dataclass(frozen=True)
class RunEvent:
    kind: str  # checked | record | image | step | operator_prompt | refusal | stopped | ended | warning
    t_host_ns: int
    data: dict


@dataclass(frozen=True)
class RunResult:
    """How a run ended (contract kdic_acquire_api.md §3a): the operator's Stop in four texts (R-STOP) or None, the
    steps completed, and the planned steps not taken ("cut short" or "not started"), never only a count (RG2-5)."""

    state: str  # sealed | incomplete
    path: Path
    n_saved: int
    reason: str | None = None
    refusal: Refusal | None = None
    stop: Refusal | None = None
    steps_completed: tuple[dict, ...] = ()  # {step_index, label, n_images}
    steps_not_taken: tuple[dict, ...] = ()  # {step_index, label, n_images_planned, n_images_saved, status}
    camera_note: str | None = None  # as CheckReport.camera_note
    photos_missed: tuple[dict, ...] = ()  # ACQ-GUI c: {frame_index, step, reason} of photos missed in a drop-out


@dataclass(frozen=True)
class ImageNote:
    """Per-image note of a record (contract kdic_acquire_api.md §3, STUB `image_notes`)."""

    file_name: str
    sha256_recorded: str | None
    sha256_now: str | None
    received: bool
    durable: bool
    measurement: bool
    labels: tuple[str, ...] = ()
    reason: str | None = None


@dataclass(frozen=True)
class RecordStatus:
    """A record as `verify_record` reports it (contract §1), with the manifest fields the record view shows (§2)."""

    path: Path
    state: str
    problems: tuple[str, ...]
    n_files: int
    labels: tuple[str, ...] = ()
    build_label: str | None = None
    data_origin: str | None = None
    daq_link: str | None = None
    sums_sha256: str | None = None  # the checksum list's own sha256 (FR-029)

    def __post_init__(self) -> None:
        if self.state not in RECORD_STATES:
            raise ValueError(f"record state must be one of {RECORD_STATES}, got {self.state!r}")


@dataclass(frozen=True)
class Recovery:
    """The recovery checksum list of an interrupted record: over the files present, never a seal (FR-029, FR-030)."""

    path: Path
    written: bool  # False when the record already had its list
    files: tuple[tuple[str, str], ...]  # (name, sha256)
    note: str


@dataclass(frozen=True)
class CopyResult:
    source: Path
    target: Path
    n_files: int
    checksums_ok: bool
    problems: tuple[str, ...] = ()


@runtime_checkable
class AcquireBackend(Protocol):
    """What the Acquire screens call. `run` blocks and is called on the screen's worker thread only."""

    name: str
    dev_only: bool

    def devices(self) -> tuple[tuple[DeviceOption, ...], tuple[NotInBuild, ...]]: ...
    def identify(self, backend_id: str) -> dict[str, str]: ...
    def checklist(self, camera_id: str) -> tuple[ChecklistItem, ...]: ...
    def check(self, plan: dict) -> CheckReport: ...
    def live_frame(self, camera_id: str) -> LiveFrame | None: ...
    def probe(self, plan: dict) -> ProbeResult: ...
    def run(self, plan: dict, on_event: Callable[[RunEvent], None], stop: threading.Event,
            actions: tuple[dict, ...] = ()) -> RunResult: ...  # actions: the user's log (FR-023), into the record
    def answer_operator(self, go: bool = True) -> None: ...  # the answer to an operator_prompt event (thread-safe)
    def records_root(self, mode: str) -> Path: ...  # where the core writes a mode's records (spec 001 FR-033)
    # This PC's lab records folder (D-105b), by the core's `root show` / `root set` code: the lines shown and whether a
    # lab-hardware record may be written there now; the set (refused in words, nothing written); and whether this
    # install has the `kdic-acquire` console command (a frozen bundle has not; its texts then name the window's route)
    def lab_root_lines(self) -> tuple[tuple[str, ...], bool]: ...
    def set_lab_root(self, folder: Path) -> tuple[str, ...]: ...
    def root_console(self) -> bool: ...
    def record_status(self, path: Path) -> RecordStatus: ...
    def image_notes(self, path: Path) -> tuple[ImageNote, ...]: ...
    def recover(self, path: Path) -> Recovery: ...
    def copy_record(self, path: Path, target_root: Path) -> CopyResult: ...
