# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The run plan form: what the member types for one block (FR-011, FR-018), turned into the plan dict of
`kdic_acquire.plan.RunPlan.to_dict()`. Bad entries are refused in words (R-FORM). Qt-free; no exposure is ever set
over the cable: the planned values are only compared with what the camera reads back (FR-017)."""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass

from kdic_gui.acquire.region import choose
from kdic_gui.acquire.texts import refuse

PROGRAMMES = ("static_series", "load_steps", "timed")
OPERATOR = "operator"
TIMED_LABEL = "continuous pull"  # kdic_acquire.timedplan.TIMED_LABEL: the command line's timed step (ACQ-GUI b)


@dataclass(frozen=True)
class PlanForm:
    """The form's fields as typed (strings), with the block defaults of D-46a."""

    purpose: str = ""
    quality: str = "RAW"
    raw_type: str = "uncompressed"
    drive: str = "single"
    aspect: str = "3:2"
    focus_mode: str = "MF"
    shutter: str = ""
    f_number: str = ""
    iso: str = ""
    programme: str = "static_series"
    n_reference: str = "5"
    holds: str = "5"
    steps: str = ""
    n_images: str = "5"
    interval_s: str = "0"
    operator_initials: str = ""
    exposure_box: str = ""  # ACQ-GUI a: x, y, width, height when the Analyse tab has no region of interest
    every_s: str = ""  # ACQ-GUI b, the timed programme: one photo every N s counted from the operator's go
    timed_photos: str = ""  # the photos after the go, or
    timed_duration_s: str = ""  # the length of the timed step in seconds (one of the two)
    machine_speed: str = ""  # mm/min, typed by the operator: no default (X4 Q3)
    camera_wait_s: str = ""  # ACQ-GUI c: camera_reconnect_wait_s; empty: the core's 120 s

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _bad(field: str, value: str, fix: str):
    return refuse("R-FORM", f"the {field} entry '{value}' cannot be read", fix=fix, field=field)


def parse_shutter(text: str) -> float:
    """'1/20', '0.8', '0.8 s' or '2' to seconds."""
    raw = text.strip().removesuffix("s").strip()
    fix = "Type the shutter time as on the body, for example 1/20 or 0.8 (seconds)."
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", raw)
    try:
        value = float(m.group(1)) / float(m.group(2)) if m else float(raw)
    except (ValueError, ZeroDivisionError):
        raise _bad("shutter", text, fix) from None
    if not value > 0:
        raise _bad("shutter", text, fix)
    return value


def parse_f_number(text: str) -> float:
    raw = text.strip().lower().removeprefix("f/").removeprefix("f").strip()
    try:
        value = float(raw)
    except ValueError:
        raise _bad("aperture (F-number)", text, "Type the F-number, for example f/8 or 8.") from None
    if not value > 0:
        raise _bad("aperture (F-number)", text, "Type the F-number, for example f/8 or 8.")
    return value


def parse_iso(text: str) -> int:
    raw = text.strip()
    if not raw.isdigit() or int(raw) < 1:
        raise _bad("ISO", text, "Type the ISO as a whole number, for example 100.")
    return int(raw)


def _count(field: str, text: str) -> int:
    raw = text.strip()
    if not raw.isdigit() or int(raw) < 1:
        raise _bad(field, text, f"Type the number of {field} as a whole number of 1 or more.")
    return int(raw)


def _seconds(field: str, text: str) -> float:
    try:
        value = float(text.strip() or "0")
    except ValueError:
        raise _bad(field, text, f"Type the {field} in seconds, for example 0 or 2.5.") from None
    if value < 0:
        raise _bad(field, text, f"Type the {field} in seconds, 0 or more.")
    return value


def _positive(field: str, text: str, fix: str) -> float:
    try:
        value = float(text.strip())
    except ValueError:
        raise _bad(field, text, fix) from None
    if not 0 < value < float("inf"):
        raise _bad(field, text, fix)
    return value


def _timed_step(form: PlanForm) -> dict:
    """The timed step as `kdic-acquire plan-template --timed` writes it: paced by every_s from the operator's go."""
    every = _positive("time between photos", form.every_s, "Type one photo every how many seconds, counted from "
                      "your go, for example 14.6 (start to start; at least the camera's cycle).")
    photos, duration = form.timed_photos.strip(), form.timed_duration_s.strip()
    if bool(photos) == bool(duration):
        raise _bad("timed series length", f"{photos} photos, {duration} s" if photos else "",
                   "Type the photos after the go, or the duration in seconds, one of the two.")
    length = ({"n_images": _count("photos after the go", photos)} if photos else
              {"duration_s": _seconds("duration", duration)})
    return {"label": TIMED_LABEL, **length, "interval_s": 0.0, "settle": OPERATOR, "every_s": every}


def machine_speed(form: PlanForm) -> dict:
    """The plan's machine_speed_mm_per_min, only when typed for a timed programme (K-DIC never reads the machine)."""
    if form.programme != "timed" or not form.machine_speed.strip():
        return {}
    return {"machine_speed_mm_per_min": _positive(
        "machine speed", form.machine_speed, "Type the speed set on the testing machine in mm/min, for example 2; or "
        "leave it empty (the record then holds no stroke at each photo).")}


def camera_wait(form: PlanForm) -> dict:
    """The plan's camera_reconnect_wait_s when typed: how long a run waits for a camera that is away at the open or
    drops out in the series (X5-DROP, ACQ-FIX 6)."""
    raw = form.camera_wait_s.strip()
    if not raw:
        return {}
    fix = ("Type how long a run waits for a camera that stops answering, in seconds from 0 (do not wait) to 3600; or "
           "leave it empty for 120 s.")
    try:
        value = float(raw)
    except ValueError:
        raise _bad("camera wait", form.camera_wait_s, fix) from None
    if not 0 <= value <= 3600:
        raise _bad("camera wait", form.camera_wait_s, fix)
    return {"camera_reconnect_wait_s": value}


def _steps(form: PlanForm) -> list[dict]:
    if form.programme not in PROGRAMMES:
        raise _bad("programme", form.programme, "Choose a static series, load steps or a timed series.")
    interval = _seconds("interval between images", form.interval_s)
    steps = [{"label": "reference", "n_images": _count("reference images", form.n_reference),
              "interval_s": interval, "settle": 0.0}]
    if form.programme == "timed":
        return steps + [_timed_step(form)]
    if form.programme == "static_series":
        parts = [p.strip() for p in form.holds.split(",") if p.strip()]
        if not parts:
            raise _bad("holds", form.holds, "Type the image count of each hold, separated by commas, for example 5, 5.")
        for i, part in enumerate(parts):
            steps.append({"label": f"hold {i + 1}", "n_images": _count("hold images", part),
                          "interval_s": interval, "settle": 0.0})
        return steps
    labels = [p.strip() for p in form.steps.split(",") if p.strip()]
    if not labels:
        raise _bad("load steps", form.steps, "Type the load steps' names, separated by commas, for example 10 N, 20 N.")
    n = _count("images per step", form.n_images)
    return steps + [{"label": lab, "n_images": n, "interval_s": interval, "settle": OPERATOR} for lab in labels]


def _operator(initials: str) -> dict:
    raw = initials.strip()
    if raw and not re.fullmatch(r"[A-Za-z]{1,4}", raw):
        raise _bad("operator initials", initials, "Type initials only (one to four letters), never a full name; "
                                                  "or leave the field empty.")
    return {"role": "operator", **({"initials": raw.upper()} if raw else {})}


def build_plan(form: PlanForm, *, mode: str | None, camera: str | None, daq: str | None,
               checklist_confirmed: tuple[str, ...] = (), overrides: tuple[str, ...] = (), build_label: str,
               release_label: str, analyse_region: tuple[int, int, int, int] | None = None) -> dict:
    """The plan dict for the acquisition core, or a refusal naming the first bad entry. ``analyse_region``: the
    Analyse tab's region of interest as a box (`region.roi_box`), judged by the exposure check in place of the typed
    box; with neither, the plan has no exposure_region and the whole frame is judged (ACQ-GUI a)."""
    if mode is None:
        raise refuse("R-MODE", "no mode is chosen yet")
    if camera is None:
        raise refuse("R-DEVICE", "no camera is chosen yet", fix="Choose a camera on the Devices step.")
    if not re.search(r"[A-Za-z0-9]", form.purpose):
        raise _bad("purpose", form.purpose, "Type a short purpose with letters or digits; it names the record folder.")
    settings = {"quality": form.quality.strip(), "raw_type": form.raw_type.strip(), "drive": form.drive.strip(),
                "aspect": form.aspect.strip(), "focus_mode": form.focus_mode.strip(),
                "shutter_s": parse_shutter(form.shutter), "f_number": parse_f_number(form.f_number),
                "iso": parse_iso(form.iso)}
    for name in ("quality", "raw_type", "drive", "aspect", "focus_mode"):
        if not settings[name]:
            raise _bad(name.replace("_", " "), "", "Enter the block's planned value of every setting.")
    region, _source = choose(analyse_region, form.exposure_box)
    extra = ({} if region is None else {"exposure_region": list(region)}) | machine_speed(form) | camera_wait(form)
    return {
        **extra, "mode": mode, "purpose": form.purpose.strip(), "camera": camera,
        "programme": {"kind": form.programme, "steps": _steps(form)},
        "camera_settings": settings, "daq": daq, "daq_plan": None if daq is None else {},
        "camera_options": {}, "daq_options": {},
        "checklist_confirmed": sorted(checklist_confirmed), "overrides": list(overrides),
        "operator": _operator(form.operator_initials), "build_label": build_label, "release_label": release_label,
    }
