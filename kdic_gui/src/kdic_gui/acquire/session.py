# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The Acquire screens' state, Qt-free: mode, device choice, checklist ticks, overrides, the settings check and the
log of every user action (spec 001 FR-005 to FR-011, FR-013, FR-014, FR-019, FR-021 to FR-023, FR-027).

The GUI applies the mode and device rules itself so that a wrong choice is refused at once; the acquisition core
applies them again at its check, and its refusal reaches the user unchanged."""
from __future__ import annotations

import kdic_gui
from kdic_gui.acquire.overrides import OVERRIDE_LABEL
from kdic_gui.acquire.plan_form import PlanForm, build_plan
from kdic_gui.acquire.region import choose, roi_box, words
from kdic_gui.acquire.port import AcquireRefused, CheckReport, DeviceOption, GateRow, NotInBuild
from kdic_gui.acquire.texts import CAP_WORDS, GATE_WORDS, MODES, NO_DAQ, refuse



def gate_table(rows) -> list[tuple[str, str, str, str, str]]:
    """Rows as words: setting, plan, camera, status (symbol and word), rule."""
    def show(v) -> str:
        return "(not read)" if v is None else str(v)
    return [(r.setting, show(r.plan), show(r.camera), GATE_WORDS.get(r.status, r.status), r.rule_id) for r in rows]


class AcquireSession:
    def __init__(self, backend, *, build_label: str | None = None, release_label: str | None = None) -> None:
        self.backend = backend
        self.build_label, self.release_label = _labels(build_label, release_label)
        self.mode: str | None = None
        self.camera: str | None = None
        self.daq: str | None = None
        self.ticks: set[str] = set()
        self.overrides: tuple[str, ...] = ()
        self.report: CheckReport | None = None
        self.last_rows: tuple[GateRow, ...] = ()
        self.journal: list[dict] = []
        self.busy = False  # set by the screen while its worker runs a job (review round 1, RG3)
        self.analyse_roi = lambda: None  # ACQ-GUI a: the Analyse tab's region of interest (the screen sets it)
        self._devices: tuple[tuple[DeviceOption, ...], tuple[NotInBuild, ...]] | None = None

    # ---- the log (FR-023) ----------------------------------------------------------------------------------------
    def log(self, action: str, **data) -> None:
        self.journal.append({"action": action, **data})

    def ensure_idle(self, what: str) -> None:
        """Refuse (R-BUSY) while a run or a probe image goes: nothing reaches the devices from the GUI thread then."""
        if self.busy:
            raise refuse("R-BUSY", f"{what} was asked for while an acquisition or a probe image is running")

    # ---- mode and devices ----------------------------------------------------------------------------------------
    @staticmethod
    def mode_choices() -> tuple[str, ...]:
        return MODES

    def choose_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise refuse("R-MODE", f"'{mode}' is not a mode; the modes are Training and Lab hardware")
        self.ensure_idle("A mode change")
        if mode != self.mode:
            self.camera = self.daq = None
            self.ticks, self.overrides, self.report = set(), (), None
        self.mode = mode
        self.log("mode", mode=mode)

    def devices(self) -> tuple[tuple[DeviceOption, ...], tuple[NotInBuild, ...]]:
        if self._devices is None:
            self._devices = self.backend.devices()
        return self._devices

    def relist(self) -> tuple[tuple[DeviceOption, ...], tuple[NotInBuild, ...]]:
        """Read the devices again: one connected or switched on after start becomes ready (audit GA-07)."""
        self.ensure_idle("A new device list")
        self._devices = None
        return self.devices()

    def options(self, kind: str) -> tuple[DeviceOption, ...]:
        return tuple(o for o in self.devices()[0] if o.kind == kind)

    def option(self, backend_id: str) -> DeviceOption:
        for o in self.devices()[0]:
            if o.backend_id == backend_id:
                return o
        raise KeyError(backend_id)

    def not_in_build(self, kind: str | None = None) -> tuple[NotInBuild, ...]:
        return tuple(n for n in self.devices()[1] if kind is None or n.kind == kind)

    @staticmethod
    def not_in_build_text(item: NotInBuild) -> str:
        return f"{item.model}: not in this build"

    @staticmethod
    def availability_text(option: DeviceOption) -> str:
        a = option.availability
        parts = [a.message] + ([f"Fix: {a.fix}"] if a.fix else []) + ([f"Get it at: {a.link}"] if a.link else [])
        return " ".join(parts)

    def capability_rows(self, backend_id: str) -> list[tuple[str, str, str]]:
        return [(c.name, CAP_WORDS[c.status], c.evidence or c.note or "no record yet")
                for c in self.option(backend_id).capabilities]

    def _admit(self, option: DeviceOption) -> None:
        if self.mode is None:
            raise refuse("R-MODE", "no mode is chosen yet, so no device can be chosen")
        if self.mode == "training" and not option.simulated:
            raise refuse("R-TRAIN", f"Training mode uses simulated devices only, and {option.model} is a real device")
        if self.mode == "lab" and option.simulated:
            raise refuse("R-TRAIN", f"Lab hardware mode uses real devices only, and {option.label} is simulated",
                         fix="In Lab hardware choose a real device; to practise with simulated devices switch to "
                             "Training.")
        a = option.availability
        if a.state != "ready":  # looked for again before it is refused: connected or switched on since (GA-07)
            self.relist()
            a = self.option(option.backend_id).availability
        if a.state == "driver_missing":
            raise refuse("R-DRIVER", a.message, fix=" ".join(x for x in (a.fix, a.link and f"Get it at: {a.link}")
                                                             if x) or None, link=a.link)
        if a.state != "ready":
            raise refuse("R-DEVICE", a.message, fix=a.fix)

    def choose_camera(self, backend_id: str) -> None:
        self.ensure_idle("A camera choice")
        if self.mode is None:
            raise refuse("R-MODE", "no mode is chosen yet, so no device can be chosen")
        option = self.option(backend_id)
        self._admit(option)
        if backend_id != self.camera:
            self.ticks, self.report = set(), None
        self.camera = backend_id
        self.log("camera", backend_id=backend_id)

    def choose_daq(self, backend_id: str | None) -> None:
        self.ensure_idle("A DAQ choice")
        if backend_id is not None:
            self._admit(self.option(backend_id))
        self.daq, self.report = backend_id, None
        self.log("daq", backend_id=backend_id)

    def daq_text(self) -> str:
        return f"DAQ: none ({NO_DAQ})" if self.daq is None else f"DAQ: {self.option(self.daq).label}"

    def test_devices(self) -> dict[str, dict[str, str]]:
        self.ensure_idle("A device test")
        chosen = [b for b in (self.camera, self.daq) if b is not None]
        if not chosen:
            raise refuse("R-DEVICE", "no device is chosen yet, so there is nothing to test",
                         fix="Choose a camera (and a DAQ or 'none') on the Devices step.")
        self.log("test_devices", devices=chosen)
        found = {b: dict(self.backend.identify(b)) for b in chosen}
        self._devices = None  # read again: a real device's card is the one this test read (audit GA-08)
        return found

    # ---- plan, checklist, overrides and the check ----------------------------------------------------------------
    def checklist(self):
        return () if self.camera is None else tuple(self.backend.checklist(self.camera))

    def tick(self, item_id: str, done: bool) -> None:
        self.ticks = (self.ticks | {item_id}) if done else (self.ticks - {item_id})
        self.log("tick", item_id=item_id, done=bool(done))

    def add_override(self, check_id: str) -> None:
        self.overrides = tuple(dict.fromkeys(self.overrides + (check_id,)))
        self.log("override", check_id=check_id)

    def plan(self, form: PlanForm) -> dict:
        region = roi_box(self.analyse_roi())  # read when the plan is made: the ROI the Analyse tab has now
        self.log("form", form=form.to_dict(), **({} if region is None else {"analyse_region": list(region)}))
        return build_plan(form, mode=self.mode, camera=self.camera, daq=self.daq,
                          checklist_confirmed=tuple(self.ticks), overrides=self.overrides,
                          build_label=self.build_label, release_label=self.release_label, analyse_region=region)

    def region_text(self, form: PlanForm) -> str:
        """The plan step's line: the region the exposure check of each image judges (ACQ-GUI a)."""
        return words(*choose(roi_box(self.analyse_roi()), form.exposure_box))

    def check(self, form: PlanForm) -> CheckReport:
        self.ensure_idle("A check against the camera")
        plan = self.plan(form)
        self.log("check")
        self.report = None
        try:
            report = self.backend.check(plan)
        except AcquireRefused as exc:
            self.last_rows = tuple(exc.refusal.details.get("rows", ()))
            raise
        self.report, self.last_rows = report, tuple(report.rows)
        return report

    def cost_lines(self) -> list[str]:
        if self.report is None:
            return []
        c = self.report.cost
        power = ", ".join(f"{k}: {v}" for k, v in c.power.items()) or "not known"
        return [f"Images: {c.n_images}", f"Expected duration: {c.duration_s:.0f} s ({c.duration_label})",
                f"Operator waits: {c.operator_waits}", f"Disk use: {c.disk_bytes / 1e6:.0f} MB",
                f"Power: {power}", f"Records folder: {self.report.root}"] + [
                    f"Warning: {w}" for w in self.report.warnings]  # the tie, the battery (audit GA-04)

    def labels_for_run(self) -> tuple[str, ...]:
        labels = ("exploratory",) + (("simulated",) if self.mode == "training" else ())
        return labels + ((OVERRIDE_LABEL,) if self.overrides else ())

    def tie_text(self) -> str:
        """The DAQ-clock tie as the last check found it, never assumed (audit GA-04, D-77b)."""
        if self.report is None:
            return "clock tie: press Check"
        if self.report.tie is None:
            return "clock tie not stated by the acquisition core"
        provided, why = self.report.tie
        return "DAQ-clock tie active" if provided else f"clock tie NOT provided ({why})"

    def run_banner(self) -> str:
        daq = NO_DAQ if self.daq is None else f"DAQ {self.daq}: {self.tie_text()}"
        return f"{self.release_label}  |  {', '.join(self.labels_for_run())}  |  {daq}"


def _labels(build_label: str | None, release_label: str | None) -> tuple[str, str]:
    """The labels a record carries; unstated ones are kdic.release's, read when used (lead ruling 78 (c))."""
    return (kdic_gui.display_name() if build_label is None else build_label,
            kdic_gui.LABEL if release_label is None else release_label)


def plan_from_journal(journal: list[dict], *, build_label: str | None = None,
                      release_label: str | None = None) -> dict:
    """Rebuild the last plan from the user's log alone (FR-023)."""
    build_label, release_label = _labels(build_label, release_label)
    mode = camera = daq = None
    ticks: set[str] = set()
    overrides: tuple[str, ...] = ()
    form, region = PlanForm(), None
    for entry in journal:
        action = entry["action"]
        if action == "mode":
            if entry["mode"] != mode:
                camera = daq = None
                ticks, overrides = set(), ()
            mode = entry["mode"]
        elif action == "camera":
            ticks = set() if entry["backend_id"] != camera else ticks
            camera = entry["backend_id"]
        elif action == "daq":
            daq = entry["backend_id"]
        elif action == "tick":
            ticks = (ticks | {entry["item_id"]}) if entry["done"] else (ticks - {entry["item_id"]})
        elif action == "override":
            overrides = tuple(dict.fromkeys(overrides + (entry["check_id"],)))
        elif action == "form":
            form = PlanForm(**entry["form"])
            region = tuple(entry["analyse_region"]) if entry.get("analyse_region") else None
    return build_plan(form, mode=mode, camera=camera, daq=daq, checklist_confirmed=tuple(ticks), overrides=overrides,
                      build_label=build_label, release_label=release_label, analyse_region=region)
