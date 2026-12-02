"""One image of a run: settings read back and gated, a tie marker, the capture bracketed, the per-file check,
the durable write ("received" and "safely saved" apart), the sidecar and the frame-times row (FR-013, FR-015,
FR-024, FR-030). An image whose capture fails is listed as lost; one that fails the per-file check is kept under
``camera/rejected/`` and never enters the record as a measurement image."""
from __future__ import annotations

from typing import Any

from . import clock as ck
from . import exposure, gate
from . import recordtexts as texts
from .devices import DeviceLost
from .record import csv_line
from .refusal import Refusal, refuse


def take_image(acq: Any, frame: int, step: dict) -> None:
    plan, cam, w = acq.plan, acq.camera, acq.w
    rb = acq.dropouts.camera_call(ck.bracket, acq.clock, cam.read_settings)  # X5-DROP: a loss here is the camera's
    rows = gate.compare(plan.camera_settings, rb.result)
    gate.require(rows, cam.checklist(), confirmed=plan.checklist_confirmed)
    marker = acq.session.marker(f"before image {frame}") if acq.session is not None else None
    acq._daq_alive()  # a DAQ lost during the read-back or the marker: no image is commanded (G1-r3c)
    row = {"frame_index": frame, "file_name": None, "camera_file_name": None, "sha256": None,
           "sidecar_sha256": None, "transferred": False, "durable": False, "status": "lost", "reason": None, **step}
    acq.images.append(row)
    acq.emit("image_command", frame_index=frame, **step)
    try:
        cb = acq.dropouts.camera_call(ck.bracket, acq.clock, cam.capture, frame)
    except ck.BracketedError as exc:
        if isinstance(exc.__cause__, Refusal):
            # CW2 (FR-022, SC-005): the camera's own gates refused before its release; no image was taken, so none
            # is listed lost, and the run ends with the refusal and its four texts
            acq.images.remove(row)
            raise exc.__cause__ from None
        row["reason"] = f"{type(exc.__cause__).__name__}: {exc.__cause__}"
        if isinstance(exc.__cause__, DeviceLost):
            raise exc.__cause__ from None
        raise
    cap = cb.result
    row.update(transferred=True, camera_file_name=cap.camera_file_name, camera_counter=cap.camera_counter)
    acq.emit("image_received", frame_index=frame, camera_file_name=cap.camera_file_name)
    check = cam.check_file(cap.data)
    # A file that fails the per-file check never becomes a measurement image (FR-015, SC-004); nothing overrides it.
    measurement = check.passed
    folder = "camera" if measurement else "camera/rejected"
    stem = f"img_{frame:06d}" if measurement else f"rejected_{frame:06d}"
    written = w.write_durable(f"{folder}/{stem}{cap.extension}", cap.data)
    # X2-GLARE (D-167f): glare and exposure, judged once the image is safe; it never stops a capture (no raise)
    glare = exposure.check_bytes(cap.data, plan.exposure_region, getattr(cam, "full_raster", None))
    why_no_daq_time = texts.daq_time_reason(plan, acq.report.tie_outputs)  # AS-07: the tie on or off, in words
    timing = [rb.entry("readback"), cb.entry("capture_call"), *cap.timing,
              written.written.entry("file_written"), written.durable.entry("file_durable"),
              ck.not_provided("frame_time", why_no_daq_time)]
    labels = acq._labels() + ([] if measurement else [f"not a measurement image: {check.cause}"])
    if cap.meta.get("power_gate"):  # a check the camera's gate could not make, in the image's own note (CW2)
        labels.append(str(cap.meta["power_gate"]))
    side = texts.sidecar(run_id=acq.run_id, plan=plan, data_origin=acq.report.data_origin,
                         camera_identity=cam.identity, capture=cap, written=written,
                         file_name=f"{stem}{cap.extension}", frame_index=frame, readback=rb.result,
                         readback_bracket=rb, check=check.to_dict(), timing=timing, step=step, labels=labels,
                         measurement=measurement, marker_seq=marker, host_clock=acq.host_clock,
                         settings_written=[{k: v for k, v in r.items() if k != "descriptor"}
                                           for r in acq.settings_written] if plan.camera_writes else None,
                         daq_time_reason_text=why_no_daq_time)
    side["exposure_check"] = glare
    since_mark = acq.timed.note(step, rb, cb, side, row)  # X4-CONT: a timed run's times since the start mark
    since_mark += acq.dropouts.after_gap(acq, side, row)  # X5-DROP: the first photo after a camera drop-out says so
    side_sha = w.write_json(f"{folder}/{stem}.json", side)
    row.update(file_name=f"{folder}/{stem}{cap.extension}", sha256=written.sha256, sidecar_sha256=side_sha,
               durable=True, status="saved" if measurement else "rejected", exposure=exposure.brief(glare))
    if not measurement:
        row["reason"] = check.cause
        acq.emit("image_rejected", frame_index=frame, **check.to_dict())
        raise refuse(check.rule_id or "R-QUAL", f"image {frame} failed the per-file check: {check.cause}",
                     {"file_check": check.to_dict()})
    acq.frames.write(csv_line([frame, row["file_name"], cap.camera_file_name, step["step_index"], step["step_label"],
               step["image_in_hold"], ck.CLOCK_HOST, rb.lo, rb.hi, cb.lo, cb.hi, written.written.hi,
               written.durable.hi, "" if marker is None else marker, "not provided", why_no_daq_time]
                                + since_mark))
    acq.frames.flush(durable=True)  # AS-04: the image's rows survive a power cut with its file and note
    if acq.session is not None:
        if hasattr(acq.session, "photo"):  # a sensor log: this photo's host time beside its nearest scan
            acq.session.photo(frame, row["file_name"], cb, cap.timing)
        acq.session.checkpoint()
    acq.journal.checkpoint()
    acq.emit("image_saved", frame_index=frame, file_name=row["file_name"], sha256=written.sha256, **step)
    acq.emit("exposure_check", frame_index=frame, file_name=row["file_name"], **exposure.brief(glare))
