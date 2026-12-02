# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""GPG Table 6.1's H1 (camera), H2 (image size) and H9 (exposure time) from a sealed record's own files (lead ruling
61 (b)): the camera model of devices.json (the file the manifest names, by its sha256; never its serial number,
which stays in the record: lead ruling 85 (a)), the size in the first image's
frame note beside the analysed size, and the shutter time the settings gate read back from the camera. Each value
names where it comes from; a value the record does not hold is left out, so the report says "not provided" (KR-200).
The run carries them in run_info.json's record block; `kdic.report.record_rows` fills the rows when the run folder
has no hardware.json.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _json(path: Path) -> dict:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _camera(path: Path, manifest: dict) -> str | None:
    ref = manifest.get("devices_ref") or {}
    devices = path / str(ref.get("file") or "")
    if not ref.get("file") or not devices.is_file():
        return None
    if hashlib.sha256(devices.read_bytes()).hexdigest() != ref.get("sha256"):
        return None                          # not the file the manifest names
    ident = ((_json(devices).get("camera") or {}).get("identity") or {})
    if not ident.get("model"):
        return None
    return f"{ident['model']} (the record's devices.json)"     # the model only: a report is shared (ruling 85 (a))


def _image_size(image_paths, shape) -> str:
    h, w = (int(v) for v in shape)
    first = Path(image_paths[0]) if image_paths else None
    note = (_json(first.with_suffix(".json")).get("image") or {}) if first is not None else {}
    raw_w, raw_h = note.get("width_px"), note.get("height_px")
    if not (isinstance(raw_w, int) and isinstance(raw_h, int)):
        return f"{w} x {h} px (the analysed images)"
    if (raw_w, raw_h) == (w, h):
        return f"{w} x {h} px (the record's frame notes and the analysed images)"
    cell = ", one grey value per 2 x 2 Bayer cell" if first.suffix.lower() == ".arw" else ""
    return f"{raw_w} x {raw_h} px (the camera's files, the record's frame notes); analysed at {w} x {h} px{cell}"


def _exposure(manifest: dict) -> str | None:
    rows = (manifest.get("settings_gate") or {}).get("rows") or []
    row = next((r for r in rows if r.get("setting") == "shutter_s" and r.get("status") == "ok"), None)
    value = row.get("camera") if row else None
    if not isinstance(value, (int, float)) or value <= 0:
        return None
    where = f"read back from the camera, {row.get('tag') or 'its setting'}; the record's settings gate"
    inverse = 1.0 / value
    if value < 1 and abs(inverse - round(inverse)) < 1e-6 * inverse:
        return f"1/{round(inverse)} s ({value:.4g} s; {where})"
    return f"{value:g} s ({where})"


def record_hardware(path, manifest: dict, image_paths, shape) -> dict[str, str]:
    """{"camera", "image_size", "exposure_time"}: those the record holds (image_size always, from the images)."""
    path = Path(path)
    out = {"camera": _camera(path, manifest), "image_size": _image_size(image_paths, shape),
           "exposure_time": _exposure(manifest)}
    return {k: v for k, v in out.items() if v}
