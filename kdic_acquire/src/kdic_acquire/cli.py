"""kdic-acquire: list devices, check a device, run a planned acquisition, verify, recover or copy a record, the
read-only NI USB-6212 bring-up and its clock-tie output bring-up (D-69c), the a7 II bring-up SA2 (D-69b, D-70a),
the a7 II settings listing and the card copy check (D-70b), and this PC's lab records folder (``root show``,
``root set``; D-105b), and the glare and exposure check of captured images (``exposure-check``, X2-GLARE), and the
timed (continuous) plan (``plan-template --timed``, X4-CONT). Serial numbers are hidden unless ``--show-serial``
(they stay inside the records).

Exit codes: 0 done (sealed, verified); 1 refused or incomplete; 2 usage error, damaged or not a record.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__, approvals, dropout, openwait, registry, timed
from . import clock as ck
from .plan import CameraSettings, DaqChannel, DaqPlan, Programme, RunPlan
from .cli_args import _parser
from .cli_bringup import cmd_bringup, cmd_camera_settings, cmd_card_check
from .cli_exposure import cmd_exposure_check
from .cli_out import _camera_control, _notes, _print
from .cli_root import cmd_root
from .devices import DeviceLost
from .refusal import CAMERA_OUTPUT_FIX, Refusal, refuse
from .roots import RootPolicy
from .sensors import example_log
from .run import Acquisition, open_devices
from .tiehealth import tie_health
from .verify import verify_record


def training_template(images_per_step: int = 3, interval_s: float = 0.5) -> RunPlan:
    return RunPlan(mode="training", purpose="training", camera="fake_camera", daq="fake_daq",
                   camera_options={"width": 640, "height": 480},
                   camera_settings=CameraSettings(shutter_s=0.8, f_number=8.0, iso=100),  # the fake body (FR-011)
                   daq_plan=DaqPlan(channels=(DaqChannel("ai0", "load_cell (simulated)"),)),
                   programme=Programme.load_steps(n_reference=2, steps=("step 1", "step 2"), n_images=images_per_step,
                                                  interval_s=interval_s, settle="operator"),
                   checklist_confirmed=("raw_type",), operator={"role": "operator"})


def lab_template() -> RunPlan:
    return RunPlan(mode="lab", purpose="load-steps", camera="sony_a7ii", daq="ni_usb6212",
                   daq_options={"device": "Dev1"},
                   camera_settings=CameraSettings(shutter_s=0.8, f_number=8.0, iso=100),
                   daq_plan=DaqPlan(channels=(DaqChannel("ai0", "load_cell"),)),
                   programme=Programme.load_steps(n_reference=5, steps=("10 N", "20 N"), n_images=5, interval_s=1.0),
                   operator={"role": "operator"})


def with_sensor_log(plan: RunPlan) -> RunPlan:
    """``plan`` with its DAQ logging a named sensor beside the photos instead of the clock-tie stream: the example
    sensor is to be replaced by what is really wired, with the source of its scale."""
    return dataclasses.replace(plan, daq_plan=None, sensor_log=example_log())


def _hide(d: dict, show: bool) -> dict:
    return d if show else {k: ("hidden" if k == "serial" else v) for k, v in d.items()}


def cmd_list(a: argparse.Namespace) -> int:
    rows = []
    for b in registry.discover():
        av = b.probe()
        row = {"backend_id": b.backend_id, "kind": b.kind, "model": b.model, "simulated": b.simulated,
               "availability": av.to_dict(), "devices": []}
        if av.state == "ready" and b.discover is not None:
            try:
                row["devices"] = [_hide(d, a.show_serial) for d in b.discover()]
            except Refusal as r:
                row["availability"] = {"state": "error", "message": r.cause, "fix": r.fix, "link": None}
        rows.append(row)
    nib = [{"kind": m.kind, "model": m.model, "reason": m.reason} for m in registry.not_in_build()]
    problems = registry.discovery_problems()
    if a.json:
        _print(json.dumps({"backends": rows, "not_in_build": nib, "problems": problems}, indent=2))
        return 0
    _print(f"kdic-acquire {__version__}: device backends")
    for r in rows:
        av = r["availability"]
        _print(f"  [{r['kind']}] {r['backend_id']}: {r['model']}{' (simulated)' if r['simulated'] else ''}: "
               f"{av['state']}, {av['message']}" + (f" Fix: {av['fix']}" if av.get("fix") else "")
               + (f" ({av['link']})" if av.get("link") else ""))
        for d in r["devices"]:
            _print(f"      device {d.get('device')}: {d.get('model')}" + (" (NI simulated)" if d.get("simulated") else ""))
    for m in nib:
        _print(f"  [{m['kind']}] {m['model']}: not in this build ({m['reason']})")
    for p in problems:
        _print(f"  plug-in problem: {p}")
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    info = registry.get(a.backend)
    av = info.probe()
    if av.state != "ready":
        _print(f"{info.model}: {av.state}: {av.message}" + (f" Fix: {av.fix}" if av.fix else "")
               + (f" ({av.link})" if av.link else ""))
        return 1
    opts = {"device": a.device} if a.device else {}
    # identity and capabilities only: no image, no output, no settings write (FR-009)
    dev = (info.identify or info.open)(ck.HostClock(), **opts)
    try:
        ident = _hide(dev.identity.to_dict(), a.show_serial)
        caps = [c.to_dict() for c in dev.capabilities()]
        if a.json:
            _print(json.dumps({"identity": ident, "capabilities": caps}, indent=2))
            return 0
        _print(f"{ident['model']} (backend {ident['backend_id']}), serial {ident['serial']}, firmware "
               f"{ident['firmware']}, driver {ident['driver']} {ident['driver_version']}, data origin "
               f"{ident['data_origin']}")
        for c in caps:
            _print(f"  {c['status']:<11} {c['name']}" + (f"  (evidence: {c['evidence']})" if c["evidence"] else "")
                   + (f"  ({c['note']})" if c["note"] else ""))
        return 0
    finally:
        dev.close()


TIMED_OPTIONS = {"simulated": "simulated", "every": "every_s", "photos": "n_images", "duration": "duration_s",
                 "reference": "n_reference", "speed": "machine_speed_mm_per_min"}  # plan-template --timed (X4-CONT)


def cmd_template(a: argparse.Namespace) -> int:
    given = {kw: v for opt, kw in TIMED_OPTIONS.items() if (v := getattr(a, opt)) is not None and v is not False}
    if not a.timed:
        if given:
            names = ", ".join(f"--{opt}" for opt, kw in TIMED_OPTIONS.items() if kw in given)
            raise refuse("R-FORM", f"plan-template: {names} goes with --timed only (the timed plan's numbers)")
        plan = lab_template() if a.lab else training_template()
        _print((with_sensor_log(plan) if a.sensor_log else plan).to_json())
        return 0
    if a.sensor_log:  # MERGE3C: the timed plan of 11 Nov has no DAQ, and a sensor log is read by the plan's DAQ
        raise refuse("R-FORM", "plan-template: --sensor-log goes with the load-step templates (--training or --lab), "
                               "whose plan has a DAQ; the timed template has no DAQ to log a sensor with")
    try:  # the 11 Nov 2026 pulls as a plan to edit, or with the numbers given here
        plan = timed.template(**given)
    except ValueError as exc:
        raise refuse("R-FORM", f"plan-template --timed: {exc}") from None
    _print(timed.template_json(plan))  # the speed key printed empty with its hint when not typed (ACQ-FIX2 2)
    return 0


def _operator(auto: bool) -> Any:
    def ask(prompt: dict) -> bool:
        _print(f"[operator] {prompt['text']}")
        if auto:
            _print("[operator] continue (auto)")
            return True
        return input("Press Enter to continue, or type stop: ").strip().lower() != "stop"
    return ask


def not_taken_text(steps: list[dict]) -> str:
    """The planned steps not taken, in words (spec 001 FR-020, D-68a)."""
    return ", ".join(f"{s['label']} ({s['status']}" + (f", {s['n_images_saved']} of {s['n_images_planned']} images "
                                                       "saved" if s["status"] == "cut short" else "") + ")"
                     for s in steps) or "none"


def _event_line(ev: Any, as_json: bool) -> None:
    if as_json or ev.kind in ("daq_block", "marker", "checked"):
        return
    d = ev.data
    stopped = (f"; {d.get('end_reason')}; not taken: {not_taken_text(d.get('steps_not_taken', []))}"
               if d.get("stopped") else "")
    if d.get("photos_missed"):  # X5-DROP: said with the record's end, sealed or not
        stopped += f"; {d['photos_missed']} photos missed in {d['camera_dropouts']} camera drop-out(s), see README.md"
    text = {"image_saved": lambda: f"image {d['frame_index']} saved ({d['step_label']}, {d['file_name']})",
            "exposure_check": lambda: f"image {d['frame_index']} exposure {d['status']}: {d['advice']}",
            "start_mark": lambda: d["text"], **dict.fromkeys(dropout.EVENTS, lambda: d["text"]),
            "step_completed": lambda: f"step {d['label']} completed ({d['n_images']} images saved)",
            "refusal": lambda: f"REFUSED {d['rule_id']}: {d['cause']} Fix: {d['fix']} Next: {d['next']}",
            "warning": lambda: d["text"],
            "stopped": lambda: f"STOP {d['rule_id']}: {d['cause']}; the record is {d['outcome']}. Next: {d['next']}",
            "sealed": lambda: f"record sealed: {d['path']}, {d['n_files']} files, checksums OK{stopped}",
            "incomplete": lambda: f"record INCOMPLETE: {d['path']} ({d['reason']}){stopped}"}.get(ev.kind)
    _print(f"[{ev.kind}] {text() if text else json.dumps(d, default=str)}")


def _plan_file(path: str) -> RunPlan:
    """The run plan in ``path``, or R-FORM naming the file and the entry (AS-10, FR-022); R-OUTPUT stays itself."""
    try:
        return RunPlan.from_json(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise refuse("R-FORM", f"the plan file {path} cannot be read ({type(exc).__name__}: {exc})") from None
    except (ValueError, TypeError, KeyError, AttributeError) as exc:  # bad JSON, a bad entry, a missing key
        what = f"the entry {exc} is missing" if isinstance(exc, KeyError) else str(exc)
        raise refuse("R-FORM", f"the plan file {path}: {what}") from None


def cmd_run(a: argparse.Namespace, root_policy: RootPolicy | None) -> int:
    plan = _plan_file(a.plan) if a.plan else training_template(a.images_per_step, a.interval)
    if a.root:
        plan = RunPlan.from_dict(dict(plan.to_dict(), records_root=str(a.root)))
    if a.virtual_clock:
        real = [b for b in (plan.camera, plan.daq) if b is not None and not registry.get(b).simulated]
        if real:
            raise refuse("R-TRAIN", f"--virtual-clock is for simulated devices only; the plan uses the real device "
                                    f"backend(s) {', '.join(real)}, whose host times come from QPC (FR-025, FR-026)")
    cam_info = registry.get(plan.camera)
    if not cam_info.simulated and not approvals.real_device_outputs(plan.camera):
        # CW3: refused before any device opens (the a7 II's run handshake writes PriorityMode on the real body)
        raise refuse("R-OUTPUT", f"{cam_info.model}: a camera release on the real body waits for the author's "
                                 "go-ahead; no device was opened", fix=CAMERA_OUTPUT_FIX)
    if plan.camera_writes and not cam_info.simulated and not approvals.real_device_outputs(f"{plan.camera}_settings"):
        raise refuse("R-OUTPUT", f"{cam_info.model}: the plan writes {', '.join(plan.camera_writes)}; a settings write "
                                 "on the real body waits for the author's go-ahead (D-70a); no device was opened",
                     fix=CAMERA_OUTPUT_FIX)
    policy = root_policy or RootPolicy.default()
    policy.resolve_before_open(plan)  # Q15 (W-C1): a refused root refuses with every device untouched
    clock = ck.VirtualClock() if a.virtual_clock else ck.HostClock()
    wait = openwait.waiter(plan, clock, lambda ev: _event_line(ev, a.json))  # a camera away at the open (ACQ-FIX 6)
    camera, daq = open_devices(plan, clock, camera_open=wait)
    acq = Acquisition(plan, camera, daq, clock=clock, on_event=lambda ev: _event_line(ev, a.json),
                      operator=_operator(a.auto_continue), root_policy=policy)
    try:
        report = acq.check()
        if not a.json:
            c = report.cost
            _print(f"cost before start: {c.n_images} images, about {c.duration_s:.0f} s ({c.duration_label}) plus "
                   f"{c.operator_waits} operator waits, {c.disk_bytes / 1e6:.1f} MB, power {c.power}")
            for w in report.warnings:
                _print(f"warning: {w}")
        result = acq.run()
    except Refusal as r:
        if a.json:
            _print(json.dumps({"state": "refused", **r.to_dict()}))
        return 1
    finally:
        acq.close()
        if not a.json:
            _camera_control(getattr(camera, "priority_release", None))
    if a.json:
        _print(json.dumps({"state": result.state, "path": str(result.path), "n_saved": result.n_saved,
                           "reason": result.reason, "end_reason": result.reason or "programme completed",
                           "refusal": result.refusal, "stop": result.stop,
                           "steps_completed": list(result.steps_completed),
                           "steps_not_taken": list(result.steps_not_taken),
                           "camera_control": getattr(camera, "priority_release", None)}))
    return 0 if result.state == "sealed" else 1


def cmd_verify(a: argparse.Namespace) -> int:
    rep = verify_record(a.folder)
    is_run = (rep.manifest or {}).get("format") == "kdic acquisition_manifest 1"
    health = tie_health(a.folder) if is_run else None
    if a.json:
        _print(json.dumps(dict(rep.to_dict(), tie=health), indent=2, default=str))
    else:
        _print(f"{rep.path}: {rep.state}" + (", checksums OK" if rep.checksums_ok else ""))
        if rep.end_reason is not None:
            _print(f"  ended: {rep.end_reason}; planned steps not taken: {not_taken_text(rep.steps_not_taken)}")
        for p in rep.problems:
            _print(f"  problem: {p}")
        if rep.state != "not_a_record":
            _print(f"  images: {rep.images()}")
        if health is not None:
            if health.get("status") in ("ok", "suspect") and "fit" in health:
                f = health["fit"]
                _print(f"  clock tie: {health['n_pairs']} pairs of {health['n_markers']} markers, "
                       f"{health['n_edge_missing']} edges missing; rate {f['rate_ppm']:.2f} +- "
                       f"{f['sigma_rate_ppm']:.2f} ppm, residual rms {f['residual_rms_us']:.1f} us, "
                       f"{f['n_outside_bracket']} outside their bracket plus the fit's own 3 sd "
                       f"({health['label']})")
                if health["status"] == "suspect":  # ruling 230, F15
                    _print(f"  clock tie SUSPECT: {health['reason']}")
            else:  # a DAQ record (tie off, cut, not fittable) carries D-74a's label here too (lead ruling 109)
                _print(f"  clock tie: not provided ({health.get('reason')})"
                       + (f"; {health['calibration']}" if "calibration" in health else ""))
    return {"sealed": 0, "incomplete": 1}.get(rep.state, 2)


def cmd_recover(a: argparse.Namespace) -> int:
    """FR-029/FR-030: an interrupted record gets its checksum list over the files present; it stays incomplete."""
    from .record import RecordInUse, recover_record
    try:
        res = recover_record(a.folder)
    except RecordInUse as exc:  # a live run: nothing written; try again after the run ends
        _print(f"{a.folder}: in use; nothing written ({exc})")
        return 2
    _print(f"{res.path}: {res.state}; " + ("checksum list written over the files present (never sealed)"
                                            if res.wrote else res.note))
    return {"sealed": 0, "incomplete": 1}.get(res.state, 2)


def cmd_copy(a: argparse.Namespace) -> int:
    from .record import copy_record
    from .recovery import COPY_FIX
    try:
        rep = copy_record(a.folder, a.dest_root)
    except FileExistsError as exc:  # a copy never overwrites (AS-10: in four texts)
        raise refuse("R-ROOT", f"a copy of this record is already in {a.dest_root} ({exc.filename}); a copy never "
                               "overwrites", fix=COPY_FIX, next_step="Verify the existing copy with `kdic-acquire "
                                                                     "verify`, or copy into another folder.") from None
    _print(f"copy {rep.path}: {rep.state}" + (", checksums OK" if rep.checksums_ok else ""))
    return 0 if rep.state == "sealed" else 1


def main(argv: list[str] | None = None, *, root_policy: RootPolicy | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    a = _parser().parse_args(argv)
    a.argv, a.root_policy = argv, root_policy
    try:
        if a.cmd == "run":
            return cmd_run(a, root_policy)
        return {"list": cmd_list, "check": cmd_check, "plan-template": cmd_template, "verify": cmd_verify,
                "recover": cmd_recover, "copy": cmd_copy, "bringup": cmd_bringup,
                "camera-settings": cmd_camera_settings, "card-check": cmd_card_check, "root": cmd_root,
                "exposure-check": cmd_exposure_check}[a.cmd](a)
    except Refusal as r:
        _print(f"REFUSED {r.rule_id}: {r.cause} Fix: {r.fix} Next: {r.next}")
        _notes(r)
        return 1
    except DeviceLost as exc:  # a device found that stopped answering as it opened: no traceback (N5)
        _print(f"DEVICE LOST: {exc}")
        _notes(exc)
        return 1
    except KeyError as exc:
        _print(f"error: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
