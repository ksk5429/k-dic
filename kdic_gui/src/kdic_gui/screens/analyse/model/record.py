# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Opening a sealed record (data-model §2.1; FR-010, FR-029; edge case "an incomplete record").

The record is checked by `kdic_acquire.verify.verify_record` before it opens, read-only. A damaged record or a
folder that is not a record is refused, naming the file; one whose files cannot be read is refused as a read. An
incomplete record opens only after the member confirms; each image's note, file identity and "safely on disk" mark
are then checked by `image_notes`, and a failing image is refused, naming it. The record's labels, build label,
checksum-list fingerprint and DAQ line go with every run, and so do a sealed record's camera, image size and
exposure time (`record_hw`; the report's H1, H2 and H9, lead ruling 61 (b)).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from kdic_gui.screens.analyse.backend import EngineUnavailable
from kdic_gui.screens.analyse.model import refusals as R
from kdic_gui.screens.analyse.model.record_hw import record_hardware
from kdic_gui.screens.analyse.model.series import Series, call_open_series

INCOMPLETE_LABEL = "from an incomplete record"
NO_DAQ = "traditional DIC: no DAQ time"


class RecordRefused(Exception):
    def __init__(self, refusals) -> None:
        self.refusals = list(refusals)
        super().__init__(R.render(self.refusals))


class NeedsConfirmation(Exception):
    """An incomplete record: the member must confirm before it opens."""


@dataclass(frozen=True)
class RecordOpen:
    path: Path
    state: str
    labels: tuple[str, ...]
    build_label: str | None
    sums_fingerprint: str | None
    daq_link: str
    image_paths: tuple[Path, ...]
    manifest: dict
    hardware: dict = field(default_factory=dict)     # H1, H2, H9 of a sealed record (record_hw)

    @property
    def daq_statement(self) -> str | None:
        """FR-029's words for a record without a DAQ; None when the record has DAQ files."""
        link = self.daq_link.lower()
        return NO_DAQ if (link.startswith("n/a") or "no daq" in link) else None

    def record_meta(self) -> dict:
        """What `kdic.analyse(..., record=)` carries into the run folder (contract §5, T009 b)."""
        return {"path": str(self.path), "state": self.state, "labels": list(self.labels),
                "build_label": self.build_label, "sums_fingerprint": self.sums_fingerprint,
                "daq_link": self.daq_link, "daq_statement": self.daq_statement,
                "run_id": self.manifest.get("run_id"),
                "data_origin": self.manifest.get("data_origin"), "hardware": dict(self.hardware)}


def _measured_from_notes(path: Path) -> list[Path]:
    """A record whose run never ended has no run_end.json: its images are those whose note (sidecar) under camera/
    says they are measurements, in frame order."""
    found = []
    for side in path.glob("camera/**/*.json"):
        try:
            doc = json.loads(side.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if not isinstance(doc, dict) or doc.get("measurement") is not True or not isinstance(doc.get("image"), dict):
            continue
        image = doc["image"]
        frame = image.get("frame_index")
        if image.get("file_name"):
            found.append(((0, frame) if isinstance(frame, int) else (1, 0), side.with_name(str(image["file_name"]))))
    return [p for _, p in sorted(found, key=lambda x: (x[0], str(x[1]).lower()))]


def _images(path: Path, manifest: dict, run_end) -> tuple[Path, ...]:
    """The record's own images: manifest.json's list when it has one, else run_end.json's images saved as
    measurements, else (no run_end.json) the images whose notes say measurement. Never every image file under the
    record: a rejected image, a probe or a picture put into the folder is not a frame (FR-015, FR-016)."""
    listed = manifest.get("images")
    if listed:
        return tuple(path / rel for rel in listed)
    rows = run_end.get("images") if isinstance(run_end, dict) else None
    if rows is None:
        return tuple(_measured_from_notes(path))
    return tuple(path / r["file_name"] for r in rows
                 if isinstance(r, dict) and r.get("status") == "saved" and r.get("file_name"))


def _labels(manifest: dict, incomplete: bool) -> tuple[str, ...]:
    out = [str(x) for x in manifest.get("labels", ())]
    if manifest.get("data_origin") == "simulated" and "simulated" not in out:
        out.append("simulated")
    if incomplete:
        out.append(INCOMPLETE_LABEL)
    return tuple(dict.fromkeys(out))


def _refuse_state(path: Path, report) -> None:
    if report.state == "not_a_record":
        raise RecordRefused([R.own("only an acquisition record opens as a record",
                                   f"{path.name} is not an acquisition record ({'; '.join(report.problems)}).",
                                   "Open it as an image folder, or choose the record folder.",
                                   "Open another folder.", path.name)])
    if report.state == "damaged":
        named = "; ".join(report.problems) or "a file differs from its checksum"
        raise RecordRefused([R.own("a record whose checksums fail is refused (FR-010)", f"{named}.",
                                   "Use an intact copy of the record (for example the copy in raw_data).",
                                   "Open the intact copy.", path.name)])


def check_record(verifier, path, *, confirm_incomplete: bool = False) -> RecordOpen:
    path = Path(path)
    try:
        report = verifier.verify_record(path)
        _refuse_state(path, report)
        incomplete = report.state == "incomplete"
        if incomplete and not confirm_incomplete:      # verify_record's own cause and fix (audit GA-8)
            why = "; ".join(report.problems) or "it was not sealed"
            raise NeedsConfirmation(f"{path.name} is an incomplete record: {why}. Open it anyway? Every result will "
                                    f"be labelled \"{INCOMPLETE_LABEL}\", and each image is checked against its own "
                                    "note first.")
        if incomplete:
            failing = [n for n in verifier.image_notes(path) if n.reason]
            if failing:
                raise RecordRefused([R.own("in an incomplete record every image is checked against its note",
                                           f"{n.file_name}: {n.reason}.",
                                           "Leave this image out (copy the good images to a folder) or use an "
                                           "intact record.", "Open the record again.", n.file_name)
                                     for n in failing])
    except EngineUnavailable as exc:
        raise RecordRefused([R.unavailable(exc)]) from None
    manifest = report.manifest or {}
    sums = path / "SHA256SUMS"
    fingerprint = hashlib.sha256(sums.read_bytes()).hexdigest() if sums.is_file() else None
    daq = str(manifest.get("daq_link") or NO_DAQ)
    build = (manifest.get("producer") or {}).get("build", {}).get("label")
    return RecordOpen(path, report.state, _labels(manifest, incomplete), build, fingerprint, daq,
                      _images(path, manifest, getattr(report, "run_end", None)), manifest)


def open_record(engine, verifier, path, *, confirm_incomplete: bool = False,
                allow_mixed_depth: bool = False) -> Series:
    try:
        rec = check_record(verifier, path, confirm_incomplete=confirm_incomplete)
    except OSError as exc:                  # its manifest, SHA256SUMS or image list unread (review round 4 N14)
        raise RecordRefused([R.not_read(exc, "the record", Path(path).name)]) from None
    info = call_open_series(engine, rec.image_paths, allow_mixed_depth=allow_mixed_depth)
    if rec.state == "sealed":
        rec = dataclasses.replace(rec, hardware=record_hardware(rec.path, rec.manifest, rec.image_paths,
                                                                tuple(info.frames[0].shape)))
    return Series(info, "record", rec.path, record=rec)
