"""The run lifecycle: plan -> check (settings gate, roots, disk, camera battery, devices) -> acquire -> seal.

Every check that can stop a run runs before the first image (FR-020); the settings are read back and compared
before every image (FR-013); a run is sealed only after a clean end: the programme finished, or the operator's Stop
after at least one full step (every image of the step saved; the reference step counts), sealed with the end reason
"stopped by the operator" and the planned steps not taken (D-68a). A Stop before the first full step and any forced
end (a refusal mid-run, a device lost, Ctrl+C) leave an incomplete record that never looks complete (FR-030). Events
go to ``on_event`` from the acquiring thread (and the DAQ timer threads in real time); a GUI marshals them to its
own thread.
"""
from __future__ import annotations

import datetime as dt
import threading
from pathlib import Path
from typing import Any, Callable

from . import clock as ck
from . import dropout, gate, host, recordtexts as texts, registry, timed
from .daqsession import DaqSession
from .devices import DeviceLost
from .devopen import open_devices  # noqa: F401  (run.open_devices: the CLI and the window open the devices here)
from .imaging import take_image
from .journal import Journal
from .plan import OPERATOR, RunPlan, estimate_cost
from .record import RecordWriter, csv_line, folder_name
from .refusal import CAMERA_OUTPUT_FIX, Refusal, refuse
from .roots import RootPolicy
from .runend import RunEnd, RunResult
from .runtypes import CheckReport, RunEvent  # noqa: F401  (run.CheckReport, run.RunEvent: found here as before)
from .sensorsession import SensorSession, check_sensors
from .settingswrite import SettingsWrites

FRAME_COLUMNS = ["frame_index", "file_name", "camera_file_name", "step_index", "step_label", "image_in_hold",
                 "host_clock", "readback_host_lo_ns", "readback_host_hi_ns", "capture_host_lo_ns",
                 "capture_host_hi_ns", "written_host_hi_ns", "durable_host_hi_ns", "marker_seq_before", "daq_time",
                 "daq_time_reason"]
STOPPED = "stopped by the operator"  # the end reason of a sealed stopped record (spec 001 FR-020, SC-005; D-68a)


class _Stopped(Exception):
    """The operator's Stop: ``request_stop`` (the GUI's Stop button) or "stop" answered at an operator prompt."""


class Acquisition(SettingsWrites, RunEnd):
    def __init__(self, plan: RunPlan, camera: Any, daq: Any = None, *, clock: ck.HostClock | None = None,
                 on_event: Callable[[RunEvent], None] | None = None, operator: Callable[[dict], bool] | None = None,
                 root_policy: RootPolicy | None = None, disk_free: Callable[[Path], int] | None = None,
                 power: Callable[[], dict] | None = None, now_local: Callable[[], dt.datetime] | None = None,
                 stage: Callable[[int, Any], dict | None] | None = None) -> None:
        if (plan.daq is None) != (daq is None):
            raise ValueError("the plan's DAQ choice and the DAQ device passed in disagree")
        self.plan, self.camera, self.daq = plan, camera, daq
        self._stage = stage  # sets up each step before its settle (a display showing the step's target, D-69b)
        self.clock = clock or ck.HostClock()
        self._on_event, self.operator = on_event, operator
        self.policy = root_policy or RootPolicy.default()
        self._disk_free, self._power = disk_free or host.disk_free, power or host.power_state
        self._now_local = now_local or dt.datetime.now
        self.state = "planned"
        self.report: CheckReport | None = None
        self.journal = Journal(self.clock)
        self.journal.add("plan", plan=plan.to_dict())
        self._n_checks, self._writes = 0, []  # every settings write of this run, by check (FR-013a)
        self._stop = threading.Event()
        self._stop_reason = "stopped by the operator"
        self.timed = timed.TimedSeries(plan)  # X4-CONT: the timed step's start mark and pace (inert without one)
        self.dropouts = dropout.Dropouts(plan)  # X5-DROP: the camera's power line; a camera lost mid-series

    # ---- public --------------------------------------------------------------------------------------------
    def emit(self, kind: str, **data: Any) -> None:
        if self._on_event is None:
            return
        try:
            self._on_event(RunEvent(kind, self.clock.now_ns(), data))
        except Exception as exc:  # a GUI callback never stops a run
            self.journal.add("event_callback_error", error=f"{type(exc).__name__}: {exc}")

    def log_action(self, kind: str, **data: Any) -> None:
        """Record a user action from the GUI (FR-023)."""
        self.journal.add(kind, **data)

    def request_stop(self, reason: str = "stopped by the operator") -> None:
        """Thread-safe: the operator's Stop. The image in progress finishes; after at least one full step of the plan
        the record is then sealed as "stopped by the operator", before it the record is incomplete (FR-020, D-68a)."""
        self._stop_reason = reason
        self.journal.add("stop_requested", reason=reason)
        self._stop.set()

    def check(self) -> CheckReport:
        if self.state not in ("planned", "checked"):
            raise refuse("R-STATE", f"this run is already {self.state}")
        self.journal.add("check")
        self._n_checks += 1
        try:
            self.report = self._refusing(self._check)
        except Refusal:
            raise
        except BaseException as exc:  # any other failure too, such as a device lost at a write's read-back (r2, W2)
            self.state, self.report = "planned", None
            self.journal.add("check_failed", error=f"{type(exc).__name__}: {exc}")
            raise
        self.state = "checked"
        self.emit("checked", **self.report.to_dict())
        return self.report

    def run(self) -> RunResult:
        if self.state not in ("planned", "checked"):
            raise refuse("R-STATE", f"this run is already {self.state}; start a new run for new images")
        if self.state == "planned":
            self.check()
        else:  # W-C2: a records folder removed since the check is refused like a check, never made again by the writer
            self._refusing(self.policy.resolve, self.plan.mode, self.plan.records_root, self.report.data_origin)
        self.state = "acquiring"
        return self._acquire()

    def _refusing(self, fn: Callable[..., Any], *args: Any) -> Any:
        """``fn(*args)``; a refusal leaves the run unchecked: run() checks again rather than use an earlier check."""
        try:
            return fn(*args)
        except Refusal as r:
            self.state, self.report = "planned", None
            self.journal.add("refused", **r.to_dict())
            self.emit("refusal", **r.to_dict())
            raise

    def close(self) -> None:
        for dev in (self.camera, self.daq):
            if dev is not None:
                dev.close()

    # ---- check ---------------------------------------------------------------------------------------------
    def _origin(self) -> str:
        sims = {self.camera.identity.simulated} | ({self.daq.identity.simulated} if self.daq else set())
        if len(sims) > 1:
            raise refuse("R-TRAIN", "simulated and real devices are mixed in one run")
        return "simulated" if sims.pop() else "physical"

    def _check(self) -> CheckReport:
        plan = self.plan
        gate.refuse_overrides(plan.overrides)
        origin = self._origin()
        if getattr(self.clock, "simulated", False) and origin == "physical":
            raise refuse("R-TRAIN", "a simulated (virtual) clock was given with real devices; a physical record takes "
                                    "its host times from QPC only (FR-025, FR-026)")
        released, why = self.camera.release_permitted()
        if not released:  # CW3 (FR-020): a camera that may not release is refused before any record exists
            raise refuse("R-OUTPUT", f"{self.camera.identity.model}: {why}", fix=CAMERA_OUTPUT_FIX)
        root = self.policy.resolve(plan.mode, plan.records_root, origin)
        if any(s.settle == OPERATOR for s in plan.programme.steps) and self.operator is None:
            raise ValueError("this programme waits for the operator; pass an operator callback")
        daq_rb, outputs, sensors = None, None, None  # AS-05: the checks without a settings write come first
        if plan.sensor_log is not None:  # inputs only: no tie stream is configured and no output is asked for
            sensors = check_sensors(self.daq, plan.sensor_log, self.clock)
        elif self.daq is not None:
            plan.daq_plan.validate()
            daq_rb = self.daq.configure(plan.daq_plan)
            outputs = self.daq.outputs_permitted()
        cycle, basis = self.camera.cycle_s()
        slow = self.timed.check_interval(*timed.interval_floor(self.camera, plan), self.camera.identity.model)  # R-CAP
        cost = estimate_cost(plan, cycle_s=cycle, cycle_basis=basis, bytes_per_image=self.camera.bytes_per_image(),
                             daq_channels=len(daq_rb["scan_order"]) if daq_rb else 0,
                             daq_rate_hz=daq_rb["rate_hz"] if daq_rb else 0.0, power=self._power())
        need, free = int(cost.disk_bytes * 1.1) + 50_000_000, self._disk_free(root)
        if free < need:
            raise refuse("R-DISK", f"the plan needs about {need / 1e6:.0f} MB and {root} has {free / 1e6:.0f} MB free")
        power = self.dropouts.preflight(self, cost)  # R-POWER before any record (ruling 115 (b)(1)); the power line
        written = self._write_settings()
        with self._naming_writes():  # the gate's read-back comes after the writes (AS-05, G5)
            rows = gate.compare(plan.camera_settings, self.camera.read_settings())
            verdict = gate.require(rows, self.camera.checklist(), confirmed=plan.checklist_confirmed)
        warnings = list(sensors["warnings"]) if sensors else []  # a channel at the rail or out of its range
        warnings += list(slow) + list(self.timed.speed_warnings()) + power
        if cost.power.get("ac_line") == "offline":
            warnings.append(f"the PC runs on battery ({cost.power.get('battery_pct')} %); use mains for long runs")
        if outputs is not None and not outputs[0]:
            warnings.append(f"clock tie not provided: {outputs[1]}")
        return CheckReport(root, origin, verdict, cost, daq_rb, outputs, tuple(warnings), written, sensors)

    # ---- acquire -------------------------------------------------------------------------------------------
    def _labels(self) -> list[str]:
        labels = [self.plan.release_label, texts.EXPLORATORY]
        if self.report.data_origin == "simulated":
            labels.append("simulated")
        if self.plan.daq is None:
            labels.append(texts.NO_DAQ_LABEL)
        elif self.plan.sensor_log is not None:
            labels.append(texts.SENSOR_LOG_LABEL)
        return labels

    def _acquire(self) -> RunResult:
        rep, plan, cam = self.report, self.plan, self.camera
        self._steps_done: list[int] = []  # steps with every image saved (FR-020's "full step")
        self._steps_started: set[int] = set()
        when = self._when = self._now_local()
        token = "-".join(d.identity.token or d.identity.backend_id for d in (cam, self.daq) if d is not None)
        name = folder_name(when, devices=token, purpose=plan.purpose_slug, session=plan.session_token)
        # W-C2 class: a lab root removed after the last resolve is refused by the writer (never made again), as a check
        self.w = self._refusing(lambda: RecordWriter(rep.root, name, clock=self.clock, create_root=plan.mode != "lab"))
        self.run_id = self.w.path.name
        self.images: list[dict] = []
        self.session: DaqSession | None = None
        self.emit("record_created", path=str(self.w.path))
        clean, reason, refusal, stop = True, None, None, None
        try:
            self._start_files(when)
            self._programme()
        except Refusal as r:
            clean, reason, refusal = False, f"{r.rule_id}: {r.cause}", r.to_dict()
        except _Stopped as s:
            clean, reason, stop = self._operator_stop(str(s))
            refusal = None if clean else stop
        except (DeviceLost, ck.BracketedError) as exc:
            cause = exc.__cause__ if isinstance(exc, ck.BracketedError) and exc.__cause__ else exc
            if not isinstance(cause, Exception):  # AS-14 (N8): Ctrl+C inside a device call is an interrupt
                self._end(False, f"interrupted: {type(cause).__name__}", None)
                raise cause from None  # the interrupt itself (its cause would point back to it)
            clean, reason = False, f"device stopped answering: {cause}"
        except Exception as exc:
            clean, reason = False, f"error: {type(exc).__name__}: {exc}"
        except BaseException as exc:  # interrupted (Ctrl+C): mark incomplete, then let it propagate
            self._end(False, f"interrupted: {type(exc).__name__}", None)
            raise
        if refusal is not None:
            self.journal.add("refused", **refusal)
            self.emit("refusal", **refusal)
        return self._end(clean, reason, refusal, stop)

    def _operator_stop(self, said: str) -> tuple[bool, str, dict]:
        """D-68a (FR-020): the operator's Stop after at least one full step is a clean end, sealed as "stopped by the
        operator"; before the first full step the record stays incomplete. Returns (clean, end reason, R-STOP)."""
        n_done, n_planned = len(self._steps_done), len(self.plan.programme.steps)
        if n_done:
            return True, STOPPED, refuse("R-STOP", f"{said}, after {n_done} of {n_planned} planned steps were "
                                                   "completed").to_dict()
        detail = "" if said == STOPPED else f" ({said})"
        return False, f"{STOPPED} before the first full step{detail}", refuse(
            "R-STOP", f"{said}, before the first full step of the plan was completed").to_dict()

    def _start_files(self, when: dt.datetime) -> None:
        plan, w = self.plan, self.w
        self.host_clock = ck.host_clock_record(self.clock, role="acquisition")
        plan_sha = w.write_text("plan.json", plan.to_json() + "\n")
        dev = texts.devices_doc(self.camera, self.daq, registry.not_in_build())
        self.devices = dev
        dev_sha = w.write_json("devices.json", dev)
        tie, log = None, plan.sensor_log
        if self.daq is not None and log is None:
            tie = {"do_line": plan.daq_plan.tie_do_line, "ai_channel": plan.daq_plan.tie_ai_channel,
                   "status": "active" if self.report.tie_outputs[0] else "not provided",
                   "reason": self.report.tie_outputs[1]}
        master = texts.daq_clock_id(self.daq.identity) if tie is not None else ck.CLOCK_HOST
        w.write_json("manifest.json", self.dropouts.manifest(texts.manifest(
            run_id=self.run_id, plan=plan, data_origin=self.report.data_origin, host_clock=self.host_clock,
            master_clock_id=master, devices_sha256=dev_sha, plan_sha256=plan_sha, gate=self.report.gate.to_dict(),
            cost=self.report.cost.to_dict(), labels=self._labels(), tie=tie, sensor_log=log is not None,
            created={"local": when.isoformat(timespec="seconds"), "host_utc_ns": self.clock.utc_ns(),
                     "host_mono_ns": self.clock.now_ns()},  # W-G2: a lab record names its folder and that folder's source
            records_root=self.policy.root_note(self.report.root, given=plan.records_root is not None)
            if plan.mode == "lab" else None), self.camera))
        self.journal.attach(w.open_stream("journal.jsonl"))
        self.frames = w.open_stream("frame_times.csv")
        self.frames.write(csv_line(FRAME_COLUMNS + self.timed.columns() + self.dropouts.columns(self.camera)))
        self.journal.add("start", record=self.run_id)
        if log is not None:  # the sensor log stands where the clock-tie session stands; it makes no tie
            self.session = SensorSession(self.daq, log, self.report.sensors, w, self.clock, run_id=self.run_id,
                                         data_origin=self.report.data_origin, emit=self.emit)
        elif self.daq is not None:
            self.session = DaqSession(self.daq, plan.daq_plan, self.report.daq_readback, w, self.clock,
                                      run_id=self.run_id, data_origin=self.report.data_origin,
                                      outputs=self.report.tie_outputs, emit=self.emit)
        if self.session is not None:
            self.session.start()
        self.emit("acquiring", record=self.run_id)

    def _alive(self) -> None:
        if self._stop.is_set():
            raise _Stopped(self._stop_reason)
        self._daq_alive()

    def _daq_alive(self) -> None:
        if self.session is not None and self.session.error is not None:
            raise DeviceLost(f"DAQ: {self.session.error}")

    def _settle(self, index: int, step: Any) -> None:
        if step.settle == OPERATOR:
            prompt = {"step_index": index, "label": step.label, "text": self.timed.prompt(index, step)
                      or f"Set the load to '{step.label}' and hold it; then continue."}
            self.journal.add("operator_prompt", **prompt)
            self.emit("operator_prompt", **prompt)
            go = self.operator(prompt)
            if self._stop.is_set():
                raise _Stopped(self._stop_reason)
            if not go:
                raise _Stopped(f"stopped by the operator at step '{step.label}'")
            self.timed.operator_continue(self, index)  # the journal entry; a timed step's start mark (X4-CONT)
        elif step.settle and self.clock.wait(self._stop, float(step.settle)):
            raise _Stopped(self._stop_reason)

    def _programme(self) -> None:
        frame = 0
        for index, step in enumerate(self.plan.programme.steps):
            self._alive()
            staged = self._stage_step(index, step)
            self._settle(index, step)
            for dev in (self.camera, self.daq):
                if dev is not None and hasattr(dev, "on_step"):
                    dev.on_step(index, step.label)
            self._steps_started.add(index)
            self.journal.add("step_started", step_index=index, label=step.label)
            self.emit("step_started", step_index=index, label=step.label, n_images=step.n_images)
            for j in range(step.n_images):
                self._alive()
                if self.timed.paced(index, step, j):  # the step's gap, or a timed photo's planned time (X4-CONT)
                    if self.timed.wait(self, index, step, j):
                        raise _Stopped(self._stop_reason)
                    self._alive()  # a DAQ lost during the wait stops the run before the next image (G2-r3)
                self.dropouts.take(take_image, self, frame, {"step_index": index, "step_label": step.label,
                                   "image_in_hold": j, **({"stage": staged} if self._stage is not None else {})})
                frame += 1
            self._steps_done.append(index)  # every image of this step is saved, or missed in a camera drop-out
            self.journal.add("step_completed", step_index=index, label=step.label)
            self.emit("step_completed", step_index=index, label=step.label,
                      n_images=step.n_images - self.dropouts.missed_in(self.images, index))

    def _stage_step(self, index: int, step: Any) -> dict:
        """The run's stage, before the step's settle (so the settle runs after it, and a Stop pressed in it is seen
        there, D-68a). What it returns goes with every image of the step: sidecar ``programme.stage`` and run_end
        ``images[].stage``. A refusal it raises ends the run like any refusal (incomplete, four texts)."""
        if self._stage is None:
            return {}
        staged = dict(self._stage(index, step) or {})
        self.journal.add("step_staged", step_index=index, label=step.label, stage=staged)
        self.emit("step_staged", step_index=index, label=step.label, stage=staged)
        return staged
