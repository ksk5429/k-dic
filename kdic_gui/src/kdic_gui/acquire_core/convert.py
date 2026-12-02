# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""kdic_acquire's values as the Acquire screens' port values (kdic_gui.acquire.port), as pure functions: refusals with
their four texts, availability, capabilities, settings-gate rows, the cost, the check report, run events, the run
result with its Stop and steps (contract kdic_acquire_api.md §3a), a record's status with its manifest fields (§1,
§2), per-image notes (§3), the recovery checksum list and the checked copy. Qt-free; no device is touched here."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kdic_acquire import record
from kdic_acquire.refusal import CATALOGUE
from kdic_acquire.verify import NOT_CALIBRATED, tie_file_missing

from kdic_gui.acquire import port

SIDECAR_FORMAT = "kdic frame_sidecar 2"
# Events the screens' run log does without: DAQ blocks and markers, and the steps inside one image (the image line
# says received and safely saved together); every other event reaches the screen.
SILENT = frozenset({"daq_block", "marker", "image_command", "image_received", "acquiring"})


# ---- refusals ------------------------------------------------------------------------------------------------------
def _details(details: dict | None) -> dict:
    out = dict(details or {})
    if isinstance(out.get("rows"), list):
        out["rows"] = tuple(gate_row(r) for r in out["rows"])
    return out


def refusal_parts(rule_id: str, cause: str | None, fix: str | None, next_step: str | None,
                  details: dict | None = None) -> port.Refusal:
    rule = CATALOGUE.get(rule_id)
    return port.Refusal(rule_id, rule.title if rule else f"rule {rule_id} of the acquisition core",
                        cause or "(the acquisition core gave no cause)",
                        fix or (rule.fix if rule else "Read the cause; then check again."),
                        next_step or (rule.next if rule else "Press Check again."), _details(details))


def refusal(r: Any) -> port.Refusal:
    """A kdic_acquire.refusal.Refusal (an exception) as the port's Refusal."""
    return refusal_parts(r.rule_id, r.cause, r.fix, r.next, r.details)


def refusal_dict(d: dict | None) -> port.Refusal | None:
    """A refusal as kdic_acquire writes it into results and events: rule_id, cause, fix, next, details."""
    if not d:
        return None
    return refusal_parts(d["rule_id"], d.get("cause"), d.get("fix"), d.get("next"), d.get("details"))


def refused(r: Any) -> port.AcquireRefused:
    return port.AcquireRefused(refusal(r))


# ---- devices and the check -----------------------------------------------------------------------------------------
def availability(a: Any) -> port.Availability:
    return port.Availability(a.state, a.message, a.fix, a.link)


def capability(c: Any) -> port.Capability:
    return port.Capability(c.name, getattr(c.status, "value", c.status), c.evidence, c.note)


def gate_row(r: Any) -> port.GateRow:
    """A settings-gate row, from kdic_acquire's GateRow or its dict form (refusal details)."""
    d = r if isinstance(r, dict) else r.to_dict()
    return port.GateRow(d["setting"], d["plan"], d["camera"], d.get("source"), d["status"], d["rule_id"])


def check_report(rep: Any) -> port.CheckReport:
    c = rep.cost
    cost = port.Cost(c.n_images, c.duration_s, c.duration_label, c.operator_waits, c.disk_bytes, dict(c.power))
    tie = None if rep.tie_outputs is None else (bool(rep.tie_outputs[0]), str(rep.tie_outputs[1]))
    return port.CheckReport(Path(rep.root), rep.data_origin, tuple(gate_row(r) for r in rep.gate.rows), cost,
                            tuple(rep.warnings), (), tie)  # nothing is overridable in this build (FR-021: P10 only)


# ---- the run -------------------------------------------------------------------------------------------------------
def _ended(kind: str, d: dict) -> dict:
    return {"state": kind, "reason": d.get("reason") if kind == "incomplete" else d.get("end_reason"),
            "path": d.get("path"), "stopped": d.get("stopped", False),
            "steps_completed": list(d.get("steps_completed", ())), "steps_not_taken": list(d.get("steps_not_taken", ()))}


def event(ev: Any) -> port.RunEvent | None:
    """kdic_acquire's RunEvent as the port's, or None for the events the screen's log does without."""
    k, d = ev.kind, ev.data
    if k in SILENT:
        return None
    if k == "checked":
        data = {"n_images": d["cost"]["n_images"], "root": d["root"], "data_origin": d["data_origin"],
                "warnings": list(d.get("warnings", ()))}
    elif k == "record_created":
        k, data = "record", {"path": d["path"]}
    elif k == "image_saved":
        k, data = "image", {"frame": d["frame_index"], "file_name": d["file_name"], "step": d["step_label"],
                            "saved": True, "sha256": d["sha256"]}
    elif k == "image_rejected":
        k, data = "warning", {"text": f"image {d['frame_index']} failed the per-file check ({d.get('rule_id')}): "
                                      f"{d.get('cause')}; it is kept under camera/rejected and is never a measurement "
                                      "image"}
    elif k == "exposure_check":  # X2-GLARE: glare or a poor exposure is said in the run's log; a good image is not
        if d.get("status") not in ("WARN", "BAD"):
            return None
        k, data = "warning", {"text": f"image {d['frame_index']} exposure {d['status']}: {d['advice']}"}
    elif k in ("camera_dropout", "camera_waiting", "camera_back"):  # X5-DROP: the core's own sentence, in the log
        k, data = "warning", {"text": d["text"]}
    elif k in ("step_started", "step_completed"):
        k, data = "step", {"index": d["step_index"], "label": d["label"], "n_images": d["n_images"],
                           "state": "started" if k == "step_started" else "completed"}
    elif k == "operator_prompt":
        data = {"step_index": d["step_index"], "label": d["label"], "text": d["text"]}
    elif k in ("refusal", "stopped"):
        data = {key: d.get(key) for key in ("rule_id", "cause", "fix", "next")}
        if k == "stopped":
            data["outcome"] = d.get("outcome")
    elif k in ("sealed", "incomplete"):
        k, data = "ended", _ended(k, d)
    else:
        data = dict(d)
    return port.RunEvent(k, ev.t_host_ns, data)


def run_result(res: Any) -> port.RunResult:
    return port.RunResult(res.state, Path(res.path), res.n_saved, res.reason, refusal_dict(res.refusal),
                          stop=refusal_dict(res.stop), steps_completed=tuple(res.steps_completed),
                          steps_not_taken=tuple(res.steps_not_taken))


# ---- records -------------------------------------------------------------------------------------------------------
def daq_link_text(link: Any, missing: str | None = None) -> str | None:
    """The record view's DAQ line. A record with DAQ files also gets D-74a's label (lead ruling 99 (t), (z)(6)): this
    build computes no image time on the DAQ clock, for a record sealed before the label as well (computed here).
    ``missing``: why a DAQ record lacks its tie file, in kdic_acquire's words (damaged or incomplete; ruling 115 (b)(3))
    """
    if link is None or isinstance(link, str):
        return link
    if missing is not None:
        return f"DAQ files {link.get('timebase_raw', 'not stated')}: {missing}; {NOT_CALIBRATED}"
    tie = link.get("tie") or {}
    status = tie.get("status", "not stated")
    reason = f" ({tie['reason']})" if status != "active" and tie.get("reason") else ""
    return f"DAQ files {link.get('timebase_raw', 'not stated')}; clock tie {status}{reason}; {NOT_CALIBRATED}"


def record_status(rep: Any) -> port.RecordStatus:
    m = rep.manifest if isinstance(rep.manifest, dict) else {}
    sums = Path(rep.path) / record.SUMS
    build = ((m.get("producer") or {}).get("build") or {}).get("label")
    daq = daq_link_text(m.get("daq_link"), tie_file_missing(rep.path))
    return port.RecordStatus(Path(rep.path), rep.state, tuple(rep.problems), rep.n_files, tuple(m.get("labels") or ()),
                             build, m.get("data_origin"), daq,
                             record.sha256_file(sums) if sums.is_file() else None)


def _load(path: Path) -> dict | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _sidecar(folder: Path, rel: str | None) -> dict | None:
    if not rel:
        return None
    doc = _load((folder / rel).with_suffix(".json"))
    return doc if doc is not None and doc.get("format") == SIDECAR_FORMAT else None


def _rows_from_sidecars(folder: Path) -> list[dict]:
    """A record whose run never ended (killed, power cut) has no run_end.json: each image safely saved has its
    sidecar, and a `.part` file is an image received but never made durable."""
    rows = []
    for side_path in sorted(folder.glob("camera/**/*.json")):
        side = _load(side_path)
        if side is None or side.get("format") != SIDECAR_FORMAT:
            continue
        image = side.get("image") or {}
        rows.append({"frame_index": image.get("frame_index"), "transferred": True, "durable": True,
                     "file_name": side_path.with_name(image.get("file_name", "")).relative_to(folder).as_posix(),
                     "sha256": image.get("sha256"), "status": "saved" if side.get("measurement") else "rejected"})
    for part in sorted(folder.glob(f"camera/**/*{record.PART}")):
        rows.append({"file_name": part.relative_to(folder).as_posix(), "transferred": True, "durable": False,
                     "sha256": None, "status": "lost", "reason": "received, but never made durable (a .part file "
                                                                  "was left when the run stopped)"})
    return rows


def image_notes(folder: Path, rep: Any) -> tuple[port.ImageNote, ...]:
    """Each image's note: from run_end.json's rows, or from the sidecars of a record whose run never ended."""
    if rep.state == "not_a_record":
        return ()
    run_end = rep.run_end if isinstance(rep.run_end, dict) else None
    rows = run_end.get("images", []) if run_end is not None else _rows_from_sidecars(folder)
    notes = []
    for r in rows:
        rel = r.get("file_name")
        target = folder / rel if rel else None
        side = _sidecar(folder, rel) if rel and not rel.endswith(record.PART) else None
        measurement = bool(side.get("measurement")) if side else r.get("status") == "saved"
        labels = tuple(side.get("labels", ())) if side else ()
        notes.append(port.ImageNote(
            rel or f"frame {r.get('frame_index')} (no file: {r.get('status', 'lost')})", r.get("sha256"),
            record.sha256_file(target) if target is not None and target.is_file() else None,
            bool(r.get("transferred")), bool(r.get("durable")), measurement, labels, r.get("reason") or r.get("note")))
    return tuple(notes)


def recovery(res: Any) -> port.Recovery:
    sums = Path(res.path) / record.SUMS
    files = []
    if sums.is_file():
        for line in sums.read_text(encoding="utf-8").splitlines():
            sha, sep, rel = line.partition("  ")
            if sep:
                files.append((rel, sha))
    return port.Recovery(Path(res.path), bool(res.wrote), tuple(sorted(files)), res.note)


def copy_result(source: Path, rep: Any) -> port.CopyResult:
    return port.CopyResult(Path(source), Path(rep.path), rep.n_files, rep.state == "sealed", tuple(rep.problems))
