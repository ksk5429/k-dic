"""Device classes, capability records and the backend protocols (DEVICES_v1 draft, CONTRACTS_V2 section 7.1).

Every capability starts UNVERIFIED and becomes SUPPORTED only with evidence: a raw_data folder with SHA256SUMS or a
test id (FR-008, V4). A backend never fakes a result: an unsupported call raises a refusal.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

KINDS = ("camera", "daq", "motion")


class Status(str, enum.Enum):
    SUPPORTED = "SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    UNVERIFIED = "UNVERIFIED"
    SIMULATED = "SIMULATED"


@dataclass(frozen=True)
class Capability:
    """One ability in 60's ``Capability(name, status, evidence, permission_level, units)`` form."""

    name: str
    status: Status
    evidence: str | None = None
    permission_level: int = 0
    units: str | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        if self.status is Status.SUPPORTED and not self.evidence:
            raise ValueError(f"capability {self.name!r} is SUPPORTED without evidence (a raw_data record or test id)")

    def to_dict(self) -> dict:
        return {"name": self.name, "status": self.status.value, "evidence": self.evidence,
                "permission_level": self.permission_level, "units": self.units, "note": self.note}


@dataclass(frozen=True)
class Availability:
    """What the PC has for a backend, found from files and the driver only; never by operating a device (FR-003)."""

    state: str  # ready | driver_missing | package_missing | no_device | not_in_build | error
    message: str
    fix: str | None = None
    link: str | None = None

    def to_dict(self) -> dict:
        return {"state": self.state, "message": self.message, "fix": self.fix, "link": self.link}


@dataclass(frozen=True)
class DeviceIdentity:
    kind: str
    backend_id: str
    model: str
    serial: str
    firmware: str = "not available"
    driver: str = "not available"
    driver_version: str = "not available"
    simulated: bool = False
    extra: dict = field(default_factory=dict)
    token: str = ""  # short device name for the record folder (D-44b), e.g. "a7ii", "usb6212"

    @property
    def data_origin(self) -> str:
        return "simulated" if self.simulated else "physical"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "backend_id": self.backend_id, "model": self.model, "serial": self.serial,
                "firmware": self.firmware, "driver": self.driver, "driver_version": self.driver_version,
                "simulated": self.simulated, "data_origin": self.data_origin, "extra": dict(self.extra),
                "token": self.token}


@dataclass(frozen=True)
class BackendInfo:
    """What an entry point of group ``kdic_acquire.backends`` returns."""

    backend_id: str
    kind: str
    model: str
    label: str
    simulated: bool
    probe: Callable[[], Availability]
    open: Callable[..., Any]
    discover: Callable[[], list[dict]] | None = None
    version: str = "0"
    identify: Callable[..., Any] | None = None  # a read-only open for the device test (FR-009); None: ``open``

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"backend kind must be one of {KINDS}, got {self.kind!r}")


@dataclass(frozen=True)
class NotInBuild:
    kind: str
    model: str
    reason: str

    @property
    def availability(self) -> Availability:
        return Availability("not_in_build", f"{self.model}: not in this build ({self.reason})")


@dataclass(frozen=True)
class Reading:
    """A setting read back from the camera, with its source (FRAME_SIDECAR value object)."""

    value: Any
    source: str
    tag: str | None = None
    lo: int | None = None
    hi: int | None = None

    def to_dict(self) -> dict:
        d = {"value": self.value, "source": self.source, "tag": self.tag}
        if self.lo is not None:
            d.update(lo=self.lo, hi=self.hi)
        return d


@dataclass(frozen=True)
class ChecklistItem:
    """A body setting the cable cannot read: the operator ticks it, the first image proves it (FR-014)."""

    item_id: str
    text: str
    menu_path: str

    def to_dict(self) -> dict:
        return {"item_id": self.item_id, "text": self.text, "menu_path": self.menu_path}


@dataclass(frozen=True)
class FileCheck:
    """The per-file check of one image (FR-015)."""

    passed: bool
    rule_id: str | None
    cause: str | None
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"passed": self.passed, "rule_id": self.rule_id, "cause": self.cause, "details": dict(self.details)}


@dataclass(frozen=True)
class Capture:
    """One image as received from the camera: its bytes and what the backend observed."""

    data: bytes
    camera_file_name: str
    extension: str
    media_type: str
    width_px: int
    height_px: int
    timing: tuple = ()  # TimingEntry dicts the backend measured inside the call (release, ready, transfer)
    camera_counter: Any = "not available"
    meta: dict = field(default_factory=dict)


class DeviceLost(Exception):
    """The device stopped answering (cable pulled, reset, removed). The run stops and is marked incomplete."""


@dataclass(frozen=True)
class LiveFrame:
    """A live-view frame for aiming and focus: labelled PREVIEW and never written as a measurement image (FR-012)."""

    pixels: Any
    t_host_ns: int
    label: str = "PREVIEW"


@dataclass(frozen=True)
class AiBlock:
    """AI samples read from the DAQ: ``codes`` has shape (n_samples, n_channels), in scan order."""

    first_index: int
    codes: Any


@runtime_checkable
class Camera(Protocol):
    identity: DeviceIdentity

    def capabilities(self) -> tuple[Capability, ...]: ...
    def checklist(self) -> tuple[ChecklistItem, ...]: ...
    def release_permitted(self) -> tuple[bool, str]: ...  # may this build release on this body (asked at check)
    def read_settings(self) -> dict[str, Reading]: ...
    def capture(self, frame_index: int) -> Capture: ...  # a Refusal from capture means: no release was made
    def check_file(self, data: bytes) -> FileCheck: ...
    def cycle_s(self) -> tuple[float, str]: ...
    def bytes_per_image(self) -> int: ...
    def close(self) -> None: ...


@runtime_checkable
class Daq(Protocol):
    identity: DeviceIdentity

    def capabilities(self) -> tuple[Capability, ...]: ...
    def configure(self, plan: Any) -> dict: ...
    def start(self) -> None: ...
    def read(self) -> AiBlock | None: ...
    def outputs_permitted(self) -> tuple[bool, str]: ...
    def write_tie(self, level: bool) -> None: ...
    def stop(self) -> dict: ...
    def close(self) -> None: ...
