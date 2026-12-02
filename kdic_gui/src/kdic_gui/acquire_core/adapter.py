# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The Acquire screens' port on kdic_acquire (spec 002 T018; D-78 P2): `KdicAcquireBackend`.

Every call goes through kdic_acquire's public modules: the registry (its entry-point plug-ins: the shipped simulated
speckle camera and simulated DAQ for Training, the a7 II and the NI USB-6212 for Lab hardware), the run plan, one
`run.Acquisition` per check or run (check, run, events, request_stop; RunResult with stop and steps, §3a),
`verify.verify_record`, `record.recover_record` and `record.copy_record`, the records-root policy with its `root show`
and `root set` code (`cli_root.show_lines`, `cli_root.root_set`: the same code as the console command's, so the
window's Lab records folder line and its Set lab records folder button show and refuse as `kdic-acquire root` does)
and the author's approvals table. The rules stay the core's (the mode and its roots, the settings gate, the Stop of D-68a); the adapter
converts, and adds only what `kdic-acquire` itself does around a run:
- a real camera without the author's go-ahead in `kdic_acquire.approvals` is refused (R-OUTPUT) before it is opened,
  as `kdic-acquire run` does (opening the a7 II for a run writes its PriorityMode);
- a real device is never opened to list it (FR-003), and live view comes from the simulated camera only;
- a probe image is kept and goes into the next run's record with its camera, through that record's own writer
  (probe/, never a measurement image; D-44a, audit GA-09; `acquire_core.probes`);
- the screen's Stop (a threading.Event) reaches `Acquisition.request_stop`, and the operator's answer at a load step
  (`answer_operator`, from the GUI thread) reaches the run's operator callback.
Qt-free. `run` blocks and is called on the screen's worker thread only."""
from __future__ import annotations

import dataclasses
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

from kdic_acquire import approvals, cli_root, devopen, exposure, registry, rootroute, run, verify
from kdic_acquire.clock import HostClock
from kdic_acquire.devices import DeviceLost
from kdic_acquire.plan import RunPlan
from kdic_acquire.refusal import CAMERA_OUTPUT_FIX
from kdic_acquire.refusal import Refusal as CoreRefusal
from kdic_acquire.refusal import refuse as core_refuse
from kdic_acquire.roots import RootPolicy
from kdic_acquire.run import Acquisition

from kdic_gui.acquire import port
from kdic_gui.acquire.texts import refuse
from kdic_gui.acquire_core import convert, dropouts, preview, records
from kdic_gui.acquire_core.endings import camera_note, closed_after, lost_fix, notes, with_cause
from kdic_gui.acquire_core.probes import ProbeStore

POLL_S = 0.05  # how often a run's helpers look at the screen's Stop
SERIAL_ON_SCREEN = "hidden on screen (kept in the record)"  # as `kdic-acquire check` without --show-serial
STOP_AT_CHECK_FIX = "Nothing to fix: no image was taken and no record was made."
STOP_AT_CHECK_NEXT = "Press Acquire to start the run again."


class _Control:
    """One run's bridge from the GUI thread: the screen's Stop and the operator's answers (thread-safe)."""

    def __init__(self, stop: threading.Event) -> None:
        self.stop, self.acq = stop, None
        self._answer, self._done, self._go = threading.Event(), threading.Event(), True
        self._lock, self._stopped = threading.Lock(), False
        self._watcher = threading.Thread(target=self._watch, name="kdic_gui_acquire_stop", daemon=True)

    def start(self, acq: Acquisition) -> None:
        self.acq = acq
        self._watcher.start()

    def _stop_once(self) -> None:
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
        self.acq.request_stop()

    def _watch(self) -> None:
        while not self._done.is_set():
            if self.stop.wait(POLL_S):
                self._stop_once()
                return

    def prompt_shown(self) -> None:
        """Called on the run's thread as the operator prompt goes out, before the run asks for the answer."""
        self._answer.clear()

    def answer(self, go: bool) -> None:
        self._go = bool(go)
        self._answer.set()

    def ask(self, _prompt: dict) -> bool:
        """The run's operator callback: waits for the operator's answer, or for the screen's Stop."""
        while not self._answer.wait(POLL_S):
            if self.stop.is_set():
                self._stop_once()
                return False
        return self._go

    def close(self) -> None:
        self._done.set()
        if self._watcher.is_alive():
            self._watcher.join(1.0)


class KdicAcquireBackend:
    """The port (`kdic_gui.acquire.port.AcquireBackend`) on kdic_acquire's public API."""

    name = "K-DIC acquisition core (kdic_acquire)"
    dev_only = False
    core_missing = False

    def __init__(self, *, root_policy: RootPolicy | None = None, clock: Callable[[], HostClock] = HostClock) -> None:
        self.policy = root_policy or RootPolicy.default()
        self._clock = clock
        self._checklists: dict[str, tuple[port.ChecklistItem, ...]] = {}
        self._cards: dict[str, tuple[port.Capability, ...]] = {}  # real devices' cards, read by identify
        self._probes = ProbeStore()  # per camera, the probe images its next run's record keeps (GA-09)
        self._control: _Control | None = None

    # ---- errors and devices ------------------------------------------------------------------------------------
    @contextmanager
    def _errors(self, what: str, os_rule: str = "R-DEVICE", infos: tuple = ()) -> Iterator[None]:
        """kdic_acquire's refusals with their four texts; a device that stopped answering (R-DEVICE, with the camera's
        own fix when it is the camera of `infos`) or a file error (`os_rule`: R-DEVICE around a device, R-ROOT around
        the record folder) in words."""
        try:
            yield
        except CoreRefusal as r:
            raise with_cause(convert.refused(r), notes(r)) from None
        except DeviceLost as exc:
            raise port.AcquireRefused(convert.refusal_parts("R-DEVICE", f"{what}: {exc}{notes(exc)}",
                                                            lost_fix(exc, infos), None)) from None
        except OSError as exc:
            raise port.AcquireRefused(convert.refusal_parts(os_rule, f"{what}: {exc}{notes(exc)}", None,
                                                            None)) from None

    def _info(self, backend_id: str | None) -> Any:
        try:
            return registry.get(backend_id)
        except KeyError:
            raise refuse("R-DEVICE", f"the acquisition core has no device plug-in '{backend_id}'",
                         fix="Choose a device that the Devices step lists.") from None

    @staticmethod
    def _availability(info: Any) -> port.Availability:
        try:
            return convert.availability(info.probe())  # from files and driver lists only (FR-003)
        except Exception as exc:  # noqa: BLE001 - a failing plug-in probe is shown in words, never fatal to the list
            return port.Availability("error", f"{info.model}: its availability could not be read "
                                              f"({type(exc).__name__}: {exc})")

    def _ready(self, info: Any) -> None:
        a = self._availability(info)
        if a.state == "driver_missing":
            fix = " ".join(x for x in (a.fix, a.link and f"Get it at: {a.link}") if x) or None
            raise refuse("R-DRIVER", a.message, fix=fix, link=a.link)
        if a.state != "ready":
            raise refuse("R-DEVICE", a.message, fix=a.fix)

    @contextmanager
    def _opened(self, info: Any, *, identify: bool = False, options: dict | None = None) -> Iterator[Any]:
        """A device opened for one call and closed after it; `identify` opens it read-only (FR-009)."""
        opener = (info.identify or info.open) if identify else info.open
        with self._errors(info.model, infos=(info,)):
            dev = opener(self._clock(), **dict(options or {}))
        with closed_after(dev.close, dev), self._errors(info.model, infos=(info,)):
            yield dev

    def _capabilities(self, info: Any) -> tuple[port.Capability, ...]:
        """A simulated device's card (opening a simulated device touches no hardware); a real one shows its card
        after Test each device, which opens it read-only."""
        try:
            with self._opened(info, identify=True) as dev:
                return tuple(convert.capability(c) for c in dev.capabilities())
        except port.AcquireRefused:
            return ()

    def devices(self) -> tuple[tuple[port.DeviceOption, ...], tuple[port.NotInBuild, ...]]:
        """The devices, never opening a real one (FR-003): a real device's card is the one Test each device read
        (`identify`), empty until then (audit GA-08)."""
        options = tuple(
            port.DeviceOption(info.backend_id, info.kind, info.model, info.label, info.simulated,
                              self._availability(info), self._capabilities(info) if info.simulated
                              else self._cards.get(info.backend_id, ()))
            for info in registry.discover() if info.kind in port.KINDS)
        nib = [port.NotInBuild(n.kind, n.model, n.reason) for n in registry.not_in_build()]
        nib += [port.NotInBuild("plug-in", p.split(" ", 1)[0], f"plug-in not loaded: {p}")
                for p in registry.discovery_problems()]
        return options, tuple(nib)

    def identify(self, backend_id: str) -> dict[str, str]:
        info = self._info(backend_id)
        self._ready(info)
        with self._opened(info, identify=True) as dev:
            ident, caps = dev.identity, dev.capabilities()
        self._cards[backend_id] = tuple(convert.capability(c) for c in caps)  # the device's card from now on
        return {"model": ident.model, "serial": SERIAL_ON_SCREEN, "firmware": ident.firmware,
                "driver": ident.driver, "driver version": ident.driver_version, "data origin": ident.data_origin,
                "capabilities": "; ".join(f"{c.name} {getattr(c.status, 'value', c.status)}" for c in caps)}

    def checklist(self, camera_id: str) -> tuple[port.ChecklistItem, ...]:
        if camera_id not in self._checklists:
            with self._opened(self._info(camera_id), identify=True) as cam:
                items = tuple(port.ChecklistItem(c.item_id, c.text, c.menu_path) for c in cam.checklist())
            self._checklists[camera_id] = items
        return self._checklists[camera_id]

    def live_frame(self, camera_id: str) -> port.LiveFrame | None:
        info = self._info(camera_id)
        if info.simulated:
            with self._opened(info) as cam:
                frame = cam.live_frame() if hasattr(cam, "live_frame") else None
            if frame is not None:
                return port.LiveFrame(frame.pixels, frame.t_host_ns, frame.label, "simulated camera")
        raise convert.refused(core_refuse("R-CAP", f"{info.model}: live view is not in this build for this camera "
                                                   "(HDMI capture comes later); aim and focus on the camera's own "
                                                   "screen"))

    # ---- plan, check and run -----------------------------------------------------------------------------------
    @staticmethod
    def _plan(plan: dict) -> RunPlan:
        try:
            return RunPlan.from_dict(plan)
        except CoreRefusal as r:
            raise convert.refused(r) from None
        except (KeyError, TypeError, ValueError) as exc:
            raise refuse("R-FORM", f"the acquisition core could not read the plan: {exc}") from None

    def _may_release(self, plan: RunPlan) -> None:
        info = self._info(plan.camera)
        if not info.simulated and not approvals.real_device_outputs(plan.camera):
            raise convert.refused(core_refuse(
                "R-OUTPUT", f"{info.model}: a camera release on the real body waits for the author's go-ahead; "
                            "no device was opened", fix=CAMERA_OUTPUT_FIX))

    def _infos(self, plan: RunPlan) -> tuple:
        """The plan's camera and DAQ plug-ins."""
        return (self._info(plan.camera),) + ((self._info(plan.daq),) if plan.daq is not None else ())

    @contextmanager
    def _acquisition(self, plan: RunPlan, events: Callable[[Any], None] | None = None,
                     stop: threading.Event | None = None, **kw: Any) -> Iterator[Acquisition]:
        """One Acquisition on the plan's devices, closed afterwards. The devices are opened on one clock by
        `run.open_devices`, as `kdic-acquire run` opens them (so what the core passes to a real camera's open, such
        as lane SA2's settings writes, reaches it unchanged). If the DAQ fails to open after the camera opened,
        open_devices gives no camera to close: it is left to its own finaliser, as in `kdic-acquire run`.
        ACQ-GUI c: the camera's open is `dropouts.camera_open`: with `events` (a run) a camera that is away, or not
        listed, is waited for as `kdic-acquire run` waits; without (the Check) it is refused at once, marked away."""
        self._may_release(plan)
        infos = self._infos(plan)
        for info in infos:
            if info is not infos[0] or self._availability(info).state != dropouts.NOT_LISTED:
                self._ready(info)  # a camera not listed is refused, or waited for, by its open below
        clock = self._clock()
        with self._errors("the records folder", os_rule="R-ROOT"):
            self.policy.resolve_before_open(plan)  # Q15 (W-C1): a refused root refuses with every device untouched
        opened = dropouts.camera_open(self._availability, infos[0], plan, clock, on_event=events, stop=stop)
        with self._errors(" and ".join(info.model for info in infos), infos=infos):
            camera, daq = run.open_devices(plan, clock, camera_open=opened)
        try:
            acq = Acquisition(plan, camera, daq, clock=clock, root_policy=self.policy, **kw)
        except BaseException:
            for dev in (camera, daq):
                if dev is not None:
                    dev.close()
            raise
        with closed_after(acq.close, camera):
            yield acq

    def check(self, plan: dict) -> port.CheckReport:
        core_plan = self._plan(plan)
        with self._acquisition(core_plan, operator=lambda _prompt: False) as acq, \
                self._errors(core_plan.camera, infos=self._infos(core_plan)):
            report = acq.check()  # the operator is never asked during a check
        return dataclasses.replace(convert.check_report(report), camera_note=camera_note(acq.camera))

    def run(self, plan: dict, on_event: Callable[[port.RunEvent], None], stop: threading.Event,
            actions: tuple[dict, ...] = ()) -> port.RunResult:
        core_plan, control = self._plan(plan), _Control(stop)
        held: dict[str, Acquisition] = {}

        def emit(event: Any) -> None:
            if event.kind == "acquiring":  # the record's first files and journal are written: the probes go in
                self._probes.write_into(held["acq"], core_plan.camera)
            mapped = convert.event(event)
            if mapped is not None:
                if mapped.kind == "operator_prompt":
                    control.prompt_shown()
                on_event(mapped)

        with self._acquisition(core_plan, emit, stop, on_event=emit, operator=control.ask) as acq:
            held["acq"] = acq
            for action in actions:  # the user's log, into the record's journal before the check (FR-023)
                acq.log_action("gui_action", **dict(action))
            self._control = control
            control.start(acq)
            try:
                with self._errors(core_plan.camera, infos=self._infos(core_plan)):
                    acq.check()  # every check before the first image (FR-020); its refusal reaches the worker
                if stop.is_set():  # a Stop during the check: the run never starts, so no record folder (GA-13)
                    raise port.AcquireRefused(convert.refusal_parts(
                        "R-STOP", "stopped by the operator during the check, before the first image: no record was "
                                  "made", STOP_AT_CHECK_FIX, STOP_AT_CHECK_NEXT))
                with self._errors(core_plan.camera, os_rule="R-ROOT"):
                    result = acq.run()  # creates the record folder under the core's root
            finally:
                control.close()
                self._control = None
        return dataclasses.replace(convert.run_result(result), camera_note=camera_note(acq.camera),
                                   photos_missed=dropouts.missed(acq.images))

    def answer_operator(self, go: bool = True) -> None:
        """The operator's answer to an `operator_prompt` event: continue (True) or stop (False). Thread-safe."""
        control = self._control
        if control is not None:
            control.answer(go)

    def probe(self, plan: dict) -> port.ProbeResult:
        """One probe image with its per-file check, never part of a series (FR-016). Every datum from hardware is
        saved (D-44a): the image is kept and goes into the next run's record with this camera (folder probe/,
        never a measurement image; audit GA-09), and it is returned drawn at full size for the Live view. The probe
        opens the camera itself, not through `run.open_devices`, so the core's check of the plan's camera_options
        (KA-1a: a plan sets only width and height) is asked here, before anything is opened (KA-2)."""
        core_plan = self._plan(plan)
        with self._errors(core_plan.camera):
            devopen.check_camera_options(core_plan.camera_options)
        self._may_release(core_plan)
        info = self._info(core_plan.camera)
        self._ready(info)
        with self._errors("the records folder", os_rule="R-ROOT"):  # Q15: the probe's image needs a record to go into
            self.policy.resolve_before_open(core_plan)
        with self._opened(info, options=core_plan.camera_options) as cam:
            capture = cam.capture(0)
            check = cam.check_file(capture.data)
            # X2-GLARE: glare and exposure of the probe, on the plan's region; shown on the Live view, never a refusal
            glare = exposure.check_bytes(capture.data, core_plan.exposure_region, getattr(cam, "full_raster", None))
        self._probes.keep(info.backend_id, capture, check, taken_host_utc_ns=self._clock().utc_ns(),
                          camera_settings=core_plan.to_dict().get("camera_settings"))
        return port.ProbeResult(capture.camera_file_name, check.passed, check.rule_id, check.cause,
                                dict(check.details, exposure_check=glare), camera_note(cam),
                                preview.picture(capture.data), kept=True)

    # ---- records -----------------------------------------------------------------------------------------------
    def records_root(self, mode: str) -> Path:
        """Where the core writes a mode's records (spec 001 FR-033): the policy's choice, never the GUI's. On a PC
        with no lab records folder set, the Lab folder is the core's R-ROOT refusal, which names the route that
        sets it (D-105b): `kdic-acquire root set`, or the window's Set lab records folder button where this install
        has no such command."""
        if mode == "training":
            return self.policy.training_root
        with self._errors("the lab records folder", os_rule="R-ROOT"):
            return self.policy.lab_root()

    def lab_root_lines(self) -> tuple[tuple[str, ...], bool]:
        """`kdic-acquire root show`'s lines for this PC's lab records folder, and whether a lab-hardware record may
        be written there now (ROOTS round 3: the window's Lab records folder line)."""
        lines, usable = cli_root.show_lines(self.policy)
        return tuple(lines), usable

    def set_lab_root(self, folder: Path) -> tuple[str, ...]:
        """`kdic-acquire root set <folder>` from the window (its Set lab records folder button): the same checks and
        refusals (R-ROOT, nothing written), then this adapter reads the new setting, as root show does. The screen
        locks the button while a run goes; a run holds the policy it started with."""
        with self._errors("the lab records folder", os_rule="R-ROOT"):
            lines, self.policy = cli_root.root_set(str(folder), self.policy)
        return tuple(lines)

    @staticmethod
    def root_console() -> bool:  # whether this install has the kdic-acquire console command
        return rootroute.console_command()

    def record_status(self, path: Path) -> port.RecordStatus:
        return records.status(path)

    def image_notes(self, path: Path) -> tuple[port.ImageNote, ...]:
        return convert.image_notes(Path(path), verify.verify_record(Path(path)))

    def recover(self, path: Path) -> port.Recovery:
        return records.recover(path)

    def copy_record(self, path: Path, target_root: Path) -> port.CopyResult:
        """The checked copy (FR-031) with this PC's raw_data (acquire_core.records.copy)."""
        return records.copy(self.policy.raw_data_root, path, target_root)
