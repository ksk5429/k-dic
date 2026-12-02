"""The run plan: mode, devices, planned camera settings, the DAQ plan with the reserved tie line and channel,
the programme (static series, load steps or a timed series) and the cost shown before start (FR-005, FR-011, FR-018,
FR-019).
A plan may instead give its DAQ a ``sensor_log`` (sensors.py): the named, wired sensors and their scan rate.
"""
from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field
from typing import Any

from . import timedplan
from .refusal import refuse
from .releasetexts import default_build_label, default_release_label
from .sensors import LABEL as SENSOR_LOG_LABEL, SensorLog

# DEFAULT_BUILD_LABEL and RELEASE_LABEL, a plan's labels when it states none, are kdic.release's (lead ruling 78 (c)):
# module attributes read when first used (__getattr__ below), never retyped here.
NO_DAQ_LABEL = "traditional DIC: no DAQ time"
MODES = ("training", "lab")
PROGRAMMES = ("static_series", "load_steps", timedplan.KIND)
OPERATOR = "operator"


@dataclass(frozen=True)
class CameraSettings:
    """Planned body settings of one block (D-46a). ``None`` leaves a setting open: recorded, not checked. The last
    three (exposure mode, white balance, exposure compensation, D-70a) are optional: read back only when planned."""

    quality: str | None = "RAW"
    raw_type: str | None = "uncompressed"
    drive: str | None = "single"
    aspect: str | None = "3:2"
    focus_mode: str | None = "MF"
    shutter_s: float | None = None
    f_number: float | None = None
    iso: int | None = None
    program: str | None = None
    white_balance: str | None = None
    exposure_comp: float | None = None

    def planned(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)
                if f.name not in OPTIONAL_SETTINGS or getattr(self, f.name) is not None}


OPTIONAL_SETTINGS = ("program", "white_balance", "exposure_comp")
# The settings a plan may ask K-DIC to write over USB (author D-70a, spec 001 FR-013a), as the camera offers them.
WRITABLE_SETTINGS = ("program", "shutter_s", "f_number", "iso", "white_balance", "drive", "focus_mode", "quality",
                     "raw_type", "exposure_comp")


@dataclass(frozen=True)
class DaqChannel:
    physical: str
    name: str
    range_v: float = 10.0


@dataclass(frozen=True)
class DaqPlan:
    """One AI task at one rate per run (55's R1), differential inputs (R2), the tie channel first in the scan."""

    rate_hz: float = 10_000.0
    channels: tuple[DaqChannel, ...] = ()
    tie_ai_channel: str = "ai7"
    tie_do_line: str = "port1/line0"
    marker_interval_s: float = 1.0
    marker_jitter_s: float = 0.2
    marker_pulse_s: float = 0.02
    marker_seed: int = 0

    def all_ai_channels(self) -> tuple[str, ...]:
        return (self.tie_ai_channel,) + tuple(c.physical for c in self.channels)

    def validate(self, max_diff_inputs: int = 8, max_aggregate_hz: float = 400_000.0) -> None:
        names = [c.physical for c in self.channels]
        if self.tie_ai_channel in names:
            raise refuse("R-TIE", f"sensor channel {self.tie_ai_channel} is the reserved clock-tie channel")
        if len(set(names)) != len(names):
            raise refuse("R-TIE", f"an AI channel is used twice: {', '.join(names)}",
                         fix="Use each AI channel once in the DAQ plan.",
                         next_step="Edit the DAQ channels so that each channel is named once, then check again.")
        n = len(self.all_ai_channels())
        if n > max_diff_inputs:
            raise refuse("R-RATE", f"the plan uses {n} AI channels (tie channel included); the device has "
                                   f"{max_diff_inputs} differential inputs")
        if self.rate_hz <= 0:
            raise refuse("R-RATE", f"the AI rate must be positive, got {self.rate_hz} S/s")
        total = self.rate_hz * n
        if total > max_aggregate_hz:
            raise refuse("R-RATE", f"{n} channels at {self.rate_hz:g} S/s need {total / 1000:g} kS/s; the device "
                                   f"allows {max_aggregate_hz / 1000:g} kS/s in total")
        if not 0 < self.marker_pulse_s < self.marker_interval_s - self.marker_jitter_s:
            raise refuse("R-TIE", "the marker pulse must be shorter than the shortest gap between markers",
                         fix="Make marker_pulse_s shorter than marker_interval_s minus marker_jitter_s (the default "
                             "0.02 s pulse fits the default 1 s interval with 0.2 s jitter).",
                         next_step="Edit the marker settings of the DAQ plan, then check again.")


@dataclass(frozen=True)
class Step:
    """One hold: ``n_images`` images ``interval_s`` apart, after ``settle`` (seconds, or the operator's go). A timed
    step (X4-CONT) states ``every_s`` instead: the operator's go is the start mark and photo k is due k x every_s
    after it; ``duration_s`` is the length the step was planned for, when the plan gave one (``timedplan``)."""

    label: str
    n_images: int
    interval_s: float = 0.0
    settle: float | str = 0.0
    every_s: float | None = None
    duration_s: float | None = None

    def __post_init__(self) -> None:
        if self.n_images < 1:
            raise ValueError(f"step {self.label!r} needs at least one image")
        if isinstance(self.settle, str) and self.settle != OPERATOR:
            raise ValueError(f"settle is seconds or {OPERATOR!r}, got {self.settle!r}")
        problem = timedplan.step_problem(self.n_images, self.interval_s, self.settle, self.every_s, self.duration_s)
        if problem:
            raise ValueError(f"step {self.label!r}: {problem}")


@dataclass(frozen=True)
class Programme:
    kind: str
    steps: tuple[Step, ...]

    def __post_init__(self) -> None:
        if self.kind not in PROGRAMMES:
            raise ValueError(f"programme must be one of {PROGRAMMES}, got {self.kind!r}")
        if not self.steps:
            raise ValueError("a programme needs at least one step")
        problem = timedplan.programme_problem(self.kind, [s.every_s is not None for s in self.steps])
        if problem:
            raise ValueError(problem)

    @classmethod
    def static_series(cls, n_reference: int, holds: tuple[int, ...], interval_s: float = 0.0,
                      settle_s: float = 0.0) -> "Programme":
        steps = (Step("reference", n_reference, interval_s, 0.0),) + tuple(
            Step(f"hold {i + 1}", n, interval_s, float(settle_s)) for i, n in enumerate(holds))
        return cls("static_series", steps)

    @classmethod
    def load_steps(cls, n_reference: int, steps: tuple[str, ...], n_images: int, interval_s: float = 0.0,
                   settle: float | str = OPERATOR) -> "Programme":
        body = tuple(Step(label, n_images, interval_s, settle) for label in steps)
        return cls("load_steps", (Step("reference", n_reference, interval_s, 0.0),) + body)

    @classmethod
    def timed(cls, n_reference: int, every_s: float, *, n_images: int | None = None, duration_s: float | None = None,
              label: str = timedplan.TIMED_LABEL, reference_interval_s: float = 1.0) -> "Programme":
        """X4-CONT: ``n_reference`` photos at rest, the operator's Enter as the start mark, then one photo every
        ``every_s`` seconds counted from the mark: ``n_images`` of them, or those within ``duration_s``."""
        if (n_images is None) == (duration_s is None):
            raise ValueError("a timed programme takes n_images or duration_s, one of the two")
        length = {"n_images": n_images} if duration_s is None else {"duration_s": duration_s}
        pull = Step(**timedplan.fill({"label": label, "settle": OPERATOR, "every_s": every_s, **length}))
        return cls(timedplan.KIND, (Step(timedplan.REFERENCE_LABEL, n_reference, reference_interval_s, 0.0), pull))

    @property
    def n_images(self) -> int:
        return sum(s.n_images for s in self.steps)


def _refuse_approvals(d: dict) -> None:
    """An approval to drive outputs on real hardware is never a plan field or option (review R1, B2)."""
    places = {"plan": d, "daq_plan": d.get("daq_plan") or {}, "camera_options": d.get("camera_options") or {},
              "daq_options": d.get("daq_options") or {}}
    log = d.get("sensor_log")
    if isinstance(log, dict):  # the sensor log and each of its sensors
        places["sensor_log"] = log
        places.update({f"sensor_log.sensors[{i}]": s for i, s in enumerate(log.get("sensors") or ())
                       if isinstance(s, dict)})
    found = [f"{where}.{k}" for where, block in places.items() for k in block if "approv" in str(k).lower()]
    if found:
        raise refuse("R-OUTPUT", f"the plan carries {', '.join(found)}; an approval to drive outputs on real "
                                 "hardware is never part of a run plan")


def _slug(text: str) -> str:
    return re.sub(r"-{2,}", "-", re.sub(r"[^a-z0-9]+", "-", text.lower())).strip("-")


def session_problem(token: Any) -> str | None:
    """Why ``token`` cannot be a session token, or None. The token names the record folder (D-44b), so it is letters,
    digits and '-' only: never a path part, a drive or a '_' (the name's separator) (lead ruling 43, AS-01)."""
    if isinstance(token, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", token):
        return None
    return (f"the session {token!r} names the record folder, so it is letters, digits and '-' only (for example "
            "s53); a path part, a drive or a '_' would move or misname the record")


def _region(value: Any) -> tuple[int, int, int, int]:
    """exposure_region as four whole numbers x, y, width, height (x, y from 0; width and height from 1)."""
    v = tuple(value) if isinstance(value, (list, tuple)) else ()
    if len(v) != 4 or any(isinstance(n, bool) or not isinstance(n, int) for n in v) or min(v[:2]) < 0 or min(v[2:]) < 1:
        raise ValueError(f"exposure_region is [x, y, width, height] in whole analysis pixels (x and y from 0, width "
                         f"and height from 1), got {value!r}")
    return v


@dataclass(frozen=True)
class RunPlan:
    mode: str
    purpose: str
    camera: str
    programme: Programme
    camera_settings: CameraSettings = field(default_factory=CameraSettings)
    daq: str | None = None
    daq_plan: DaqPlan | None = None
    camera_options: dict = field(default_factory=dict)
    daq_options: dict = field(default_factory=dict)
    checklist_confirmed: tuple[str, ...] = ()
    overrides: tuple[str, ...] = ()
    camera_writes: tuple[str, ...] = ()  # settings K-DIC writes before the gate reads them back (D-70a, FR-013a)
    operator: dict | None = None  # role and optional initials (spec Q2 still open; option A assumed)
    session_token: str = "kdic"
    records_root: str | None = None
    build_label: str = field(default_factory=default_build_label)
    release_label: str = field(default_factory=default_release_label)
    block_id: str = "block01"
    view_id: str = "view1"
    # X2-GLARE: the specimen's region for the exposure check of each image, [x, y, width, height] in analysis pixels
    # (the Analyse tab's region of interest); None: the whole frame is judged. Left out of plan.json when not set.
    exposure_region: tuple[int, int, int, int] | None = None
    # X4-CONT: the speed set on the testing machine in mm/min, as the operator states it (K-DIC neither reads nor
    # drives the machine); for a timed programme only. Left out of plan.json when not stated.
    machine_speed_mm_per_min: float | None = None
    # X5-DROP: how long a run waits for a camera that dropped out (USB lost: power save, battery, cable) before it
    # ends, in seconds; 0: do not wait. Left out of plan.json when not set: the run then waits 120 s (``dropout``).
    camera_reconnect_wait_s: float | None = None
    sensor_log: SensorLog | None = None  # the DAQ logs the named sensors beside the photos; then no daq_plan

    def __post_init__(self) -> None:
        if self.exposure_region is not None:
            object.__setattr__(self, "exposure_region", _region(self.exposure_region))
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if timedplan.speed_problem(self.machine_speed_mm_per_min, self.programme.kind):
            raise ValueError(timedplan.speed_problem(self.machine_speed_mm_per_min, self.programme.kind))
        wait = self.camera_reconnect_wait_s
        if wait is not None and (isinstance(wait, bool) or not isinstance(wait, (int, float)) or not 0 <= wait <= 3600):
            raise ValueError("camera_reconnect_wait_s is how long a run waits for a camera that dropped out, in "
                             f"seconds: a number from 0 (do not wait) to 3600; got {wait!r}")
        if not _slug(self.purpose):
            raise ValueError("the purpose needs letters or digits (it names the record folder)")
        if session_problem(self.session_token):
            raise ValueError(session_problem(self.session_token))
        if self.daq is None and self.daq_plan is not None:
            raise ValueError("a DAQ plan was given without a DAQ backend")
        if self.sensor_log is not None:  # the DAQ logs the named sensors instead of the clock-tie stream
            if self.daq is None:
                raise ValueError("a sensor log was given without a DAQ backend")
            if self.daq_plan is not None:
                raise ValueError("a plan uses its DAQ either for the clock-tie stream (daq_plan) or for the sensor "
                                 "log (sensor_log), not for both")
        elif self.daq is not None and self.daq_plan is None:
            object.__setattr__(self, "daq_plan", DaqPlan())
        if self.operator is not None and set(self.operator) - {"role", "initials"}:
            raise ValueError("the operator entry holds a role and optional initials only (no names)")
        self._check_writes()

    def _check_writes(self) -> None:
        """D-70a: only the listed settings, each once and each with its planned value."""
        writes = tuple(self.camera_writes)
        other = [n for n in writes if n not in WRITABLE_SETTINGS]
        if other:
            raise ValueError(f"camera_writes lists {', '.join(map(str, other))}; K-DIC writes only "
                             f"{', '.join(WRITABLE_SETTINGS)} (D-70a)")
        if len(set(writes)) != len(writes):
            raise ValueError(f"camera_writes names a setting twice: {', '.join(writes)}")
        open_ = [n for n in writes if getattr(self.camera_settings, n) is None]
        if open_:
            raise ValueError(f"camera_writes names {', '.join(open_)} without a planned value in camera_settings")

    @property
    def purpose_slug(self) -> str:
        return _slug(self.purpose)

    @property
    def daq_label(self) -> str:
        if self.sensor_log is not None:
            return f"DAQ {self.daq}: {SENSOR_LOG_LABEL}"
        return NO_DAQ_LABEL if self.daq is None else f"DAQ {self.daq}: DAQ-clock tie recorded"

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        steps = d["programme"]["steps"]  # a plan without these reads and writes as before X2, X4 and X5
        for block, key in [(d, "exposure_region"), (d, "machine_speed_mm_per_min"), (d, "camera_reconnect_wait_s"),
                           *((s, k) for s in steps for k in ("every_s", "duration_s"))]:
            if block[key] is None:
                del block[key]
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "RunPlan":
        d = dict(d)
        d.pop(timedplan.SPEED_HINT_KEY, None)  # the printed template's hint next to the speed (ACQ-FIX2 2)
        _refuse_approvals(d)
        d["programme"] = Programme(d["programme"]["kind"],
                                   tuple(Step(**timedplan.fill(s)) for s in d["programme"]["steps"]))
        d["camera_settings"] = CameraSettings(**d.get("camera_settings", {}))
        if d.get("daq_plan") is not None:
            dp = dict(d["daq_plan"])
            dp["channels"] = tuple(DaqChannel(**c) for c in dp.get("channels", ()))
            d["daq_plan"] = DaqPlan(**dp)
        if d.get("sensor_log") is not None:
            d["sensor_log"] = SensorLog.from_dict(d["sensor_log"])
        for key in ("checklist_confirmed", "overrides", "camera_writes"):
            d[key] = tuple(d.get(key, ()))
        return cls(**d)

    @classmethod
    def from_json(cls, text: str) -> "RunPlan":
        return cls.from_dict(json.loads(text))


@dataclass(frozen=True)
class Cost:
    n_images: int
    duration_s: float
    duration_label: str
    operator_waits: int
    disk_bytes: int
    power: dict

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def estimate_cost(plan: RunPlan, *, cycle_s: float, cycle_basis: str, bytes_per_image: int, daq_channels: int,
                  daq_rate_hz: float, power: dict) -> Cost:
    """The run's cost before start: images, duration (with its basis), operator waits, disk, power (FR-019)."""
    steps = plan.programme.steps
    # a timed step (X4-CONT): its last photo starts (n - 1) intervals after the mark and takes one cycle
    duration = sum((s.n_images - 1) * s.every_s + cycle_s if s.every_s else
                   s.n_images * cycle_s + (s.n_images - 1) * s.interval_s for s in steps)
    duration += sum(s.settle for s in steps if not isinstance(s.settle, str))
    waits = sum(1 for s in steps if s.settle == OPERATOR)
    daq_bytes = int(duration * daq_rate_hz * daq_channels * 2) if daq_channels else 0
    return Cost(plan.programme.n_images, float(duration), cycle_basis, waits,
                plan.programme.n_images * int(bytes_per_image) + daq_bytes, dict(power))


def __getattr__(name: str):
    if name == "DEFAULT_BUILD_LABEL":
        return default_build_label()
    if name == "RELEASE_LABEL":
        return default_release_label()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
