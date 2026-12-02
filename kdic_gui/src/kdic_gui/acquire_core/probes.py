# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The probe images a camera took on the Live view step, kept until its next run writes them into its record (audit
GA-09; D-44a: every datum from hardware is saved; spec 001 FR-016: a probe is never part of the series). Each goes in
through the record's own writer, so the seal lists it in SHA256SUMS: `probe/probe_NN<ext>.probe`, a sidecar
`probe/probe_NN<ext>.probe.json` (never a measurement image) and a journal line. The `.probe` suffix keeps it out of
every opener that takes a record's files by their image suffix (the Analyse tab's, review round 1 R1-1). Qt-free; used
on the worker thread only."""
from __future__ import annotations

from typing import Any

PROBE_FORMAT = "kdic probe_image 1"
PROBE_SUFFIX = ".probe"  # after the camera's own extension: probe_01.tif.probe
PROBE_NOTE = ("a probe image taken on the Live view step before this run (FR-016): not part of the series and never a "
              "measurement image; kept because every datum from hardware is saved (D-44a). Its file name ends in "
              f"{PROBE_SUFFIX} so that no image opener takes it as an image; its bytes are the camera's file")


class ProbeStore:
    def __init__(self) -> None:
        self._kept: dict[str, list[dict]] = {}  # per camera backend id, in the order taken

    def keep(self, camera_id: str, capture: Any, check: Any, *, taken_host_utc_ns: int,
             camera_settings: Any) -> None:
        self._kept.setdefault(camera_id, []).append({
            "data": capture.data, "extension": capture.extension, "camera_file_name": capture.camera_file_name,
            "media_type": capture.media_type, "taken_host_utc_ns": taken_host_utc_ns,
            "camera_settings": camera_settings,
            "per_file_check": {"passed": check.passed, "rule_id": check.rule_id, "cause": check.cause,
                               "details": dict(check.details)}})

    def write_into(self, acq: Any, camera_id: str) -> None:
        """Into the record `acq` writes (after its first files and journal), then forgotten: one record each."""
        for n, p in enumerate(self._kept.get(camera_id, []), start=1):
            rel = f"probe/probe_{n:02d}{p['extension']}{PROBE_SUFFIX}"
            sha = acq.w.write_durable(rel, p["data"]).sha256
            side = {"format": PROBE_FORMAT, "file": rel, "sha256": sha, "size_bytes": len(p["data"]),
                    "measurement": False, "note": PROBE_NOTE,
                    **{k: v for k, v in p.items() if k not in ("data", "extension")}}
            acq.w.write_json(f"{rel}.json", side)
            acq.log_action("probe_image", file=rel, sha256=sha, camera_file_name=p["camera_file_name"],
                           passed=p["per_file_check"]["passed"])
        self._kept.pop(camera_id, None)
