"""The documents of a record, as pure functions: start manifest, devices.json, image sidecar (FRAME_SIDECAR v2
draft), the DAQ start file (FRAME_TIMES v2 draft producer file ``timebase_raw.json``), run_end.json and README.
Observations only (V13): no fitted offset, rate or mapped time appears in any of them."""
from __future__ import annotations

import hashlib
import json
import platform
from typing import Any

from . import __version__
from . import sensors as sn
from .clock import CLOCK_HOST
from .plan import NO_DAQ_LABEL, RunPlan
from .timed import readme_lines as timed_lines

CONTRACT_STATUS = "release_candidate"
EXPLORATORY = "exploratory: written by an acquisition preview; not a verified result (D-59d)"
# W1 (review STOP r1, SC-007): the seal writes README before SHA256SUMS and the read-only step, so the sealed line
# says what makes it hold; a seal cut in between leaves this line, and INCOMPLETE.txt then says it does not hold
SEAL_HOLDS = ("; the seal holds only when SHA256SUMS is present, there is no INCOMPLETE.txt and every file is "
              "read-only (check: `kdic-acquire verify <this folder>`)")
# D-74a's label (lead ruling 99 (t)): no kdic, kdic_acquire or kdic_gui code maps an image time onto the DAQ clock in
# this build, so no text says that one is computed (ruling 87 (c), ruling 99 (z)(6)).
NOT_CALIBRATED = "not calibrated (D-74a): this build computes no image time on the DAQ clock"
DAQ_TIME_REASON = f"the record holds the clock-tie observations (spec FR-028, Q3); {NOT_CALIBRATED}"
NO_DAQ_TOKEN = "N/A (no DAQ): traditional DIC, no DAQ time"
# D-4 (lead ruling 227 (d), LD 29): a README gives device models only; a serial number stays in devices.json (as
# usbid.py:6 and the bring-up READMEs keep it in identity.json; ruling 85 (a))
SERIAL_KEPT = "; its serial number is in devices.json"
SENSOR_LOG_LABEL = sn.LABEL  # a logging run: the DAQ read the named sensors on the host clock, with no tie


def daq_time_reason(plan: RunPlan, tie: tuple[bool, str] | None) -> str:
    """Why an image has no DAQ time in the record (FR-025, FR-027): no DAQ; the tie active, so the record holds the
    tie observations but this build computes no image time from them (D-74a); or the tie not provided, so nothing in
    the record can give one (AS-07). ``tie`` is the check's tie_outputs, None when not known (the active-tie text)."""
    if plan.daq is None:
        return NO_DAQ_LABEL
    if plan.sensor_log is not None:
        return sn.LABEL
    if tie is None or tie[0]:
        return DAQ_TIME_REASON
    return (f"not provided: the clock tie was not provided ({tie[1]}), so this record holds no clock-tie "
            "observations and no DAQ time can be computed for this image")


def _daq_time_line(plan: RunPlan, tie: tuple[bool, str] | None) -> str:
    if plan.daq is None:
        return "This record has no DAQ: traditional DIC: no DAQ time."
    if plan.sensor_log is not None:
        return f"The DAQ logged the plan's named sensors beside the photos. {sn.ALIGNMENT}"
    if tie is None or tie[0]:
        return ("Image times on the DAQ clock are not in this record. The record holds the clock-tie observations "
                f"(spec Q3); {NOT_CALIBRATED}.")
    return (f"Image times on the DAQ clock are not in this record and cannot be computed from it: the clock tie was "
            f"not provided ({tie[1]}).")


def capabilities_doc(caps: Any) -> tuple[list[dict], str]:
    rows = [c.to_dict() for c in caps]
    return rows, hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()


def daq_clock_id(identity: Any) -> str:
    return f"daq:{identity.backend_id}_{identity.serial}_osc"


def devices_doc(camera: Any, daq: Any, not_in_build: Any) -> dict:
    def one(dev: Any) -> dict:
        caps, sha = capabilities_doc(dev.capabilities())
        d = {"identity": dev.identity.to_dict(), "capabilities": caps, "capabilities_sha256": sha}
        if hasattr(dev, "checklist"):
            d["checklist"] = [c.to_dict() for c in dev.checklist()]
        return d

    return {"format": "kdic devices 1", "contract_status": CONTRACT_STATUS, "camera": one(camera),
            "daq": one(daq) if daq is not None else NO_DAQ_TOKEN,
            "motion": "none: gimbal telemetry is not in this build; K-DIC commands no motion (D-50c)",
            "not_in_build": [{"kind": m.kind, "model": m.model, "reason": m.reason} for m in not_in_build],
            "software": {"kdic_acquire": __version__, "python": platform.python_version(),
                         "os": platform.platform(terse=True)}}


def manifest(*, run_id: str, plan: RunPlan, data_origin: str, host_clock: dict, master_clock_id: str,
             devices_sha256: str, plan_sha256: str, gate: dict, cost: dict, labels: list[str],
             created: dict, tie: dict | None, records_root: dict | None = None, sensor_log: bool = False) -> dict:
    return {
        "format": "kdic acquisition_manifest 1", "format_revision": "1.0-rc1", "run_id": run_id,
        "created": created, "mode": plan.mode, "data_origin": data_origin, "contract_status": CONTRACT_STATUS,
        "scored_intent": False, "exploratory": True, "labels": labels,
        "producer": {"name": "kdic-acquire", "version": __version__,
                     "build": {"label": plan.build_label, "release_label": plan.release_label,
                               "flavour": "acquisition", "kdic_acquire_version": __version__}},
        "operator": plan.operator if plan.operator is not None else "not recorded",
        "block": {"block_id": plan.block_id, "view_id": plan.view_id, "programme": plan.programme.kind,
                  "n_images_planned": plan.programme.n_images},
        "host_clock": host_clock, "master_clock_id": master_clock_id,
        "daq_link": (sn.TOKEN if sensor_log else NO_DAQ_TOKEN) if tie is None else {
            "timebase_raw": "daq/timebase_raw.json", "tie": tie},
        **({"sensor_log": {"sensors": "sensors/sensors.json", "samples": "sensors/samples.csv",
                           "photos": "sensors/photos.csv", "alignment": sn.ALIGNMENT}} if sensor_log else {}),
        "devices_ref": {"file": "devices.json", "sha256": devices_sha256},
        "plan_ref": {"file": "plan.json", "sha256": plan_sha256},
        "settings_gate": gate, "cost_before_start": cost,
        "time_rule": "every time names its clock; host_mono is QPC in integer ns; no time is invented or "
                     "interpolated; a time not known is 'not provided' with its reason (FR-025, FR-026)",
        **({"records_root": records_root} if records_root is not None else {}),  # W-G2: lab records only
    }


def timebase_raw(*, run_id: str, data_origin: str, identity: Any, plan: Any, readback: dict, master_clock_id: str,
                 outputs: tuple[bool, str], caps_sha256: str) -> dict:
    roles = {plan.tie_ai_channel: ("tie", "clock tie: copy of the reserved DO line")}
    roles.update({c.physical: ("sensor", c.name) for c in plan.channels})
    chans = [{"physical": ch, "role": roles[ch][0], "name": roles[ch][1], "scan_index": i,
              "range_v": readback["range_v"][ch],
              "range_requested_v": (readback.get("range_requested_v") or readback["range_v"])[ch],
              "terminal": readback["terminal"],
              "scaling_coeffs": list(readback["scaling"][ch])} for i, ch in enumerate(readback["scan_order"])]
    accuracy = ({"ppm": 50, "basis": "typical at 25 C (NI datasheet; not warranted)"} if not identity.simulated
                else {"ppm": None, "basis": "simulated device"})
    return {
        "format": "kdic frame_times_raw 2", "format_revision": "2.0-rc1", "contract_status": CONTRACT_STATUS,
        "run_id": run_id, "run_type": "A0", "data_origin": data_origin,
        "backend": identity.to_dict(), "capabilities_sha256": caps_sha256, "master_clock_id": master_clock_id,
        "clocks": [{"clock_id": master_clock_id, "kind": "daq_onboard_oscillator", "tick_unit": "samples",
                    "nominal_hz": readback["rate_hz"], "accuracy": accuracy,
                    "epoch": {"definition": "the AI start trigger is DAQ t = 0; sample i of the channel at scan "
                                            "index k is converted at start_delay + sample_to_convert + "
                                            "k / ai_conv_rate + i / rate (55's R4, R5)",
                              "file": "daq/epoch.json"}}],
        "ai": {"file": "daq/ai_int16.bin", "dtype": "int16 little-endian, raw ADC codes",
               "layout": "interleaved by sample; channels in scan_order", "rate_requested_hz": plan.rate_hz,
               "rate_hz": readback["rate_hz"], "ai_conv_rate_hz": readback["ai_conv_rate_hz"],
               "sample_to_convert_s": readback["sample_to_convert_s"], "start_delay_s": readback["start_delay_s"],
               "timing_raw": readback.get("timing_raw", "not provided (simulated device)"),
               "scan_order": list(readback["scan_order"]), "channels": chans,
               "input_buf_size": readback.get("input_buf_size"), "blocks_file": "daq/blocks.csv"},
        "tie": {"do_line": plan.tie_do_line, "ai_channel": plan.tie_ai_channel,
                "status": "active" if outputs[0] else "not provided", "reason": outputs[1],
                "markers_file": "daq/markers.csv", "edges_file": "daq/events.csv",
                "schedule": {"seed": plan.marker_seed, "mean_interval_s": plan.marker_interval_s,
                             "jitter_s": plan.marker_jitter_s, "pulse_s": plan.marker_pulse_s,
                             "before_each_image": True, "after_last_image": True},
                "detection": "ai_threshold", "edge_used_for_ties": "active"},
        "observations_only": "no fit, offset or rate is written here (V13); `kdic-acquire verify` fits the tie as a "
                             "health view only",
        "calibration": NOT_CALIBRATED,
    }


def sidecar(*, run_id: str, plan: RunPlan, data_origin: str, camera_identity: Any, capture: Any, written: Any,
            file_name: str, frame_index: int, readback: dict, readback_bracket: Any, check: dict,
            timing: list[dict], step: dict, labels: list[str], measurement: bool, marker_seq: int | None,
            host_clock: dict, settings_written: list[dict] | None = None,
            daq_time_reason_text: str | None = None) -> dict:
    rb = {k: dict(v.to_dict(), lo=readback_bracket.lo, hi=readback_bracket.hi) for k, v in readback.items()}
    doc = {
        "format": "kdic frame_sidecar 2", "format_revision": "2.0-rc1", "contract_status": CONTRACT_STATUS,
        "run_id": run_id, "camera_class": "still_camera", "camera_serial": camera_identity.serial,
        "view_id": plan.view_id, "data_origin": data_origin, "build_label": plan.build_label, "preview": False,
        "measurement": measurement, "labels": labels,
        "image": {"file_name": file_name, "camera_file_name": capture.camera_file_name, "sha256": written.sha256,
                  "size_bytes": written.size, "media_type": capture.media_type, "frame_index": frame_index,
                  "width_px": capture.width_px, "height_px": capture.height_px},
        "readback": rb, "file_check": check,
        "timing": {"events": timing, "camera_counter": capture.camera_counter,
                   "hold_id": f"{plan.block_id}/step{step['step_index']}"},
        "host_timing": {"clock_id": CLOCK_HOST, "host_id": host_clock["host_id"], "boot_id": host_clock["boot_id"]},
        "programme": dict(step, block_id=plan.block_id, kind=plan.programme.kind),
        "daq_link": NO_DAQ_TOKEN if plan.daq is None else sn.TOKEN if plan.sensor_log is not None else {
            "marker_seq_before": marker_seq},
    }
    if isinstance(doc["daq_link"], dict) and marker_seq is None and daq_time_reason_text:  # AS-07: and why
        doc["daq_link"]["reason"] = daq_time_reason_text
    if settings_written is not None:  # the settings K-DIC wrote before the run, each read back (D-70a, FR-013a)
        doc["settings_written"] = settings_written
    return doc


def steps_lines(completed: list[dict], not_taken: list[dict]) -> list[str]:
    """The README's two step lines (spec 001 FR-020, D-68a): the steps completed and the planned steps not taken."""
    done = ", ".join(  # X5-DROP: a completed step that lost photos to a camera drop-out says how many
        f"{s['label']} ({s.get('n_images_saved', s['n_images'])} of {s['n_images']} images"
        + (f"; {s['n_images_missed']} missed in a camera drop-out)" if s.get("n_images_missed") else ")")
        for s in completed) or "none"
    left = ", ".join(
        f"{s['label']} (cut short: {s['n_images_saved']} of {s['n_images_planned']} images saved, kept, each with its "
        "note in run_end.json)" if s["status"] == "cut short" else f"{s['label']} (not started)"
        for s in not_taken) or "none"
    return [f"- Steps completed: {done}", f"- Planned steps not taken: {left}"]


def readme(*, folder: str, plan: RunPlan, state: str, reason: str | None, devices: dict, n_saved: int,
           data_origin: str, created_local: str, labels: list[str], steps_completed: list[dict] | None = None,
           steps_not_taken: list[dict] | None = None, tie: tuple[bool, str] | None = None,
           timed: dict | None = None, extra: tuple[str, ...] | list[str] = (),
           sensors: dict | None = None) -> str:
    cam = devices["camera"]["identity"]
    daq = devices["daq"]["identity"] if isinstance(devices["daq"], dict) else None
    steps = [] if steps_completed is None else steps_lines(steps_completed, steps_not_taken or [])
    lines = [f"# {folder}", "", f"K-DIC acquisition record. {plan.release_label}.", "",
             f"- State: **{state}**" + (f" ({reason})" if reason else "") + (SEAL_HOLDS if state == "sealed" else ""),
             f"- Made by: {plan.build_label} (kdic-acquire {__version__}); {EXPLORATORY}",
             f"- When: {created_local} (local time); host clock host_mono = QPC in integer ns",
             f"- Mode: {plan.mode}; data origin: {data_origin}",
             f"- Purpose: {plan.purpose}; programme: {plan.programme.kind}, {plan.programme.n_images} images planned, "
             f"{n_saved} saved", *steps, *timed_lines(plan, timed), *extra,
             f"- Camera: {cam['model']} (backend {cam['backend_id']}){SERIAL_KEPT}",
             f"- DAQ: {daq['model'] + ' (backend ' + daq['backend_id'] + ')' + SERIAL_KEPT if daq else NO_DAQ_LABEL}",
             *(sn.readme_lines(plan.sensor_log, sensors) if plan.sensor_log is not None else []),
             f"- Planned settings: {json.dumps(plan.camera_settings.planned())}",
             f"- Operator: {plan.operator if plan.operator else 'not recorded'}",
             f"- Labels: {'; '.join(labels)}", "",
             "Files: manifest.json (start manifest), plan.json, devices.json, journal.jsonl (every action), "
             "frame_times.csv (host brackets per image), camera/ (images and their sidecars), "
             + (sn.FILES if plan.sensor_log is not None else "daq/ (raw AI codes, tie markers and edges)")
             + ", run_end.json, and SHA256SUMS when sealed or INCOMPLETE.txt when not.",
             _daq_time_line(plan, tie),
             "", "Check: `kdic-acquire verify <this folder>`."]
    return "\n".join(lines) + "\n"


def recovered_readme(folder: Any, when_utc: str) -> str:
    """The README recovery writes for a killed run (FR-029: what, when, devices, settings and build; review R2,
    Gv3), built from the record's own plan.json, devices.json and manifest.json; a short text when they cannot be
    read (a cut before they were written, or a bring-up record)."""
    why = (f"the run did not end (killed, crashed or power cut); recovered by kdic-acquire {__version__} on "
           f"{when_utc} (UTC); the files are kept as found and the record is never sealed")
    try:
        plan = RunPlan.from_json((folder / "plan.json").read_text(encoding="utf-8"))
        devices = json.loads((folder / "devices.json").read_text(encoding="utf-8"))
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        link = manifest.get("daq_link")
        tie = (link["tie"]["status"] == "active", link["tie"]["reason"]) if isinstance(link, dict) else None
        return readme(folder=folder.name, plan=plan, state="incomplete", reason=why, devices=devices,
                      n_saved=len(list(folder.glob("camera/img_*.json"))), data_origin=manifest["data_origin"],
                      created_local=manifest["created"]["local"], labels=list(manifest.get("labels", [])), tie=tie)
    except Exception as exc:  # noqa: BLE001 (any missing or unreadable part: the short text)
        return (f"# {folder.name}\n\nINCOMPLETE record: {why}.\n\nA full description could not be built from the "
                f"record ({type(exc).__name__}: {exc}); manifest.json, plan.json and devices.json hold what was "
                "written.\n")