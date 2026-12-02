"""Each photo's time since the operator's start mark, read from a kdic_acquire record (X3-LOADS (b); D-167f X3).

Provenance: written by the X3-LOADS builder (TRAIN8 extras, 11 Nov 2026) from the files of the 11 Nov 2026 records
(read only) and kdic_acquire's own writers (run.py: the journal's "operator_continue"; sony/a7ii.py: the timing
events); no third-party code. Nothing of kdic_acquire is imported: the record's files are the interface.

What is read, all on the record's one host clock (integer ns):
- journal.jsonl: the start mark, the entry of kind "operator_continue" (the operator's Enter, pressed together with
  the machine's Start); with several marks the first, unless `start_step` names another (a note says so);
- frame_times.csv: frame_index, file_name, step_index, step_label and the capture call's bracket
  capture_host_lo_ns to capture_host_hi_ns (release to file received); a row without a file name (a photo missed in
  a camera drop-out) is not a photo and is left out, with a note that counts such rows;
- the photo's sidecar camera/<name>.json, when present: the events "command_issued" (the release command is sent)
  and "ready_observed" (the camera reports the image ready), and the shutter readback.

A record states no photo time by itself (its "frame_time" is "not provided" without a DAQ), so the time given here
is a bracket with its rule: the exposure lies between the release command and the ready event (without a sidecar:
inside the capture call), so its middle lies in that interval less half the shutter time at each end. `time_s` is
the centre of that bracket since the mark and `half_width_s` its half-width; where in the bracket the exposure
lies is not known. No device serial number is read or copied.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

FRAME_TIMES, JOURNAL, RUN_END = "frame_times.csv", "journal.jsonl", "run_end.json"
NEEDED = ("frame_index", "file_name", "capture_host_lo_ns", "capture_host_hi_ns")
START_KIND = "operator_continue"
BASIS_CALL = "frame_times.csv: the capture call (release to file received)"
BASIS_READY = "sidecar: release command to image ready, less the {shutter:g} s shutter"
BASIS_COMMAND = "sidecar: release command to the end of the capture call, less the {shutter:g} s shutter"


class PhotoTimesError(ValueError):
    """The folder cannot be read as a kdic_acquire record with a start mark; the text says what is missing."""


@dataclass(frozen=True)
class PhotoTime:
    """One photo: `time_s` since the start mark (the centre of the bracket of its exposure's middle),
    `half_width_s` of that bracket, and `basis`, the rule that gave the bracket."""

    frame_index: int
    file_name: str
    stem: str
    step_index: int | None
    step_label: str
    time_s: float
    half_width_s: float
    basis: str


@dataclass(frozen=True)
class PhotoTimes:
    photos: tuple[PhotoTime, ...]
    record_id: str
    start: Mapping
    clock: str
    files: Mapping[str, str]
    notes: tuple[str, ...]

    def document(self) -> dict:
        return {"record_id": self.record_id, "clock": self.clock, "start_mark": dict(self.start),
                "photos": len(self.photos), "files_sha256": dict(self.files), "notes": list(self.notes)}


def _read(root: Path, name: str) -> bytes:
    try:
        return (root / name).read_bytes()
    except OSError:
        raise PhotoTimesError(f"acquisition record: {root.name} holds no readable {name}; fix: give the folder of a "
                              "K-DIC acquisition record (it holds frame_times.csv and journal.jsonl)") from None


def _mark(journal: bytes, start_step: int | None, kind: str) -> tuple[dict, list[str]]:
    marks = []
    for n, line in enumerate(journal.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            raise PhotoTimesError(f"acquisition record: line {n} of {JOURNAL} is not JSON; fix: give the record as "
                                  "it was written") from None
        if not isinstance(entry, dict):         # LOADS-FIX 4 (X3-LOADSR WARN-1)
            raise PhotoTimesError(f"acquisition record: line {n} of {JOURNAL} is not a JSON object; fix: give the "
                                  "record as it was written")
        if entry.get("kind") == kind:
            marks.append(entry)
    step = lambda e: e["data"].get("step_index") if isinstance(e.get("data"), dict) else None    # noqa: E731
    if start_step is not None:
        marks = [e for e in marks if step(e) == start_step]
        if not marks:
            raise PhotoTimesError(f"acquisition record: {JOURNAL} holds no '{kind}' mark of step {start_step}; fix: "
                                  "give the step whose start the machine's Start was pressed with (--start-step)")
    if not marks:
        raise PhotoTimesError(f"acquisition record: {JOURNAL} holds no '{kind}' mark (the operator's start); fix: "
                              "give a record whose loading step waited for the operator")
    notes = []
    if len(marks) > 1:      # LOADS-FIX 1: a machine that runs its own method is started once, with the first mark
        steps = ", ".join(str(step(e)) for e in marks)
        notes.append(f"{JOURNAL} holds {len(marks)} '{kind}' marks (steps {steps}): the first (step "
                     f"{step(marks[0])}) is taken as the machine's Start, as for a machine that runs its own method "
                     "of ramps and holds from one Start; give --start-step N when the Start was pressed with another "
                     "step's mark")
    e = marks[0]
    if type(e.get("t_host_ns")) is not int:     # not a bool, a float or a text: the host clock counts integer ns
        raise PhotoTimesError(f"acquisition record: the '{kind}' mark of step {step(e)} in {JOURNAL} holds no integer "
                              "host time (t_host_ns); fix: give the record as it was written")
    return {"kind": kind, "step_index": step(e), "t_host_ns": e["t_host_ns"], "seq": e.get("seq"),
            "utc_ns": e.get("utc_ns")}, notes


def _sidecar(path: Path) -> tuple[int | None, int | None, float]:
    """(release command lo, image ready hi, shutter s) of a sidecar; None where it states none. Only the timing
    events and the shutter readback are read."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        events = {e.get("event"): e for e in doc["timing"]["events"] if isinstance(e, dict)}
        command = events.get("command_issued", {}).get("lo")
        ready = events.get("ready_observed", {}).get("hi")
        shutter = (doc.get("readback", {}).get("shutter_s") or {}).get("value")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None, None, 0.0
    shutter = float(shutter) if isinstance(shutter, (int, float)) and shutter > 0 else 0.0
    return (command if isinstance(command, int) else None, ready if isinstance(ready, int) else None, shutter)


def read_photo_times(record, *, start_step: int | None = None, start_kind: str = START_KIND) -> PhotoTimes:
    """The photos of the acquisition record folder `record` with their times since the start mark (the journal's
    entry of kind `start_kind`; with several, the first unless `start_step` names another step)."""
    root = Path(record)
    table, journal = _read(root, FRAME_TIMES), _read(root, JOURNAL)
    mark, notes = _mark(journal, start_step, start_kind)
    reader = csv.DictReader(io.StringIO(table.decode("utf-8-sig"), newline=""))
    missing = [c for c in NEEDED if c not in (reader.fieldnames or ())]
    if missing:
        raise PhotoTimesError(f"acquisition record: {FRAME_TIMES} has no column {', '.join(missing)}; fix: give a "
                              "record written by kdic-acquire")
    photos, plain, widened, missed, unnamed, clock = [], 0, 0, 0, 0, None
    for row in reader:
        clock = clock or row.get("host_clock") or None
        if not str(row.get("file_name") or "").strip():     # LOADS-FIX 3: a photo missed in a camera drop-out
            timed = any(str(row.get(c) or "").strip() for c in NEEDED[2:])     # LOADS-FIX2 3 (N5): it has no time
            unnamed += timed
            missed += not timed
            continue
        try:
            lo, hi = int(row["capture_host_lo_ns"]), int(row["capture_host_hi_ns"])
            index = int(row["frame_index"])
        except (TypeError, ValueError):
            raise PhotoTimesError(f"acquisition record: a row of {FRAME_TIMES} holds no integer frame index or "
                                  f"capture time ({row.get('file_name')}); fix: give the record as it was "
                                  "written") from None
        name = str(row["file_name"]).replace("\\", "/")
        basis, shutter_ns = BASIS_CALL, 0
        command, ready, shutter = _sidecar((root / name).with_suffix(".json"))
        if command is None:
            plain += 1
        else:
            end = hi if ready is None else ready
            if lo <= command <= end <= hi and end - command >= round(shutter * 1e9):
                lo, hi, shutter_ns = command, end, round(shutter * 1e9)
                basis = (BASIS_COMMAND if ready is None else BASIS_READY).format(shutter=shutter)
            else:
                widened += 1
        step = row.get("step_index")
        photos.append(PhotoTime(index, name.rsplit("/", 1)[-1], name.rsplit("/", 1)[-1].rsplit(".", 1)[0],
                                int(step) if step not in (None, "") else None, row.get("step_label") or "",
                                (lo + hi - 2 * mark["t_host_ns"]) / 2e9, (hi - lo - shutter_ns) / 2e9, basis))
    if not photos:
        raise PhotoTimesError(f"acquisition record: {FRAME_TIMES} lists no photo; fix: give a record with photos")
    if missed:
        notes.append(f"{missed} {'row' if missed == 1 else 'rows'} of {FRAME_TIMES} {'has' if missed == 1 else 'have'}"
                     " no file name (photos missed in a camera drop-out): left out, they are not photos")
    if unnamed:
        notes.append(f"{unnamed} {'row' if unnamed == 1 else 'rows'} of {FRAME_TIMES} "
                     f"{'has' if unnamed == 1 else 'have'} a capture time but no file name (a capture whose image file "
                     "is not named; not a photo missed in a camera drop-out, which has no time): left out, not photos")
    if plain:
        notes.append(f"{plain} of {len(photos)} photos have no sidecar with a release-command time: their time "
                     "bracket is the whole capture call")
    if widened:
        notes.append(f"{widened} of {len(photos)} photos have sidecar times that do not fit their capture call: "
                     "their time bracket is the whole capture call")
    try:
        record_id = str(json.loads((root / RUN_END).read_text(encoding="utf-8"))["run_id"])
    except (OSError, ValueError, KeyError, TypeError):
        record_id = root.name
    files = {FRAME_TIMES: hashlib.sha256(table).hexdigest(), JOURNAL: hashlib.sha256(journal).hexdigest()}
    return PhotoTimes(tuple(photos), record_id, mark, clock or "host clock", files, tuple(notes))
