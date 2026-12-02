"""Force, stroke, nominal stress and gauge strain at every photo of an acquisition record (X3-LOADS (b), (c);
D-167f X3).

Provenance: written by the X3-LOADS builder (TRAIN8 extras, 11 Nov 2026) from the unit's brief; no third-party code.

The time link. A photo's time since the operator's start mark (`post.photo_times`) becomes a machine time by
`machine_time = time_since_start_mark + offset`: the offset is the machine's own time at the mark (0 when Start and
the mark were pressed together; positive when the machine started first). Its standard uncertainty is the root sum
of squares of the offset's (default `DEFAULT_U_OFFSET_S`, 1 s [prop]) and of the photo's time bracket
(half-width / sqrt 3, a rectangular distribution).

Force and stroke at a photo are the machine record's, interpolated linearly to the machine time. The time
uncertainty is carried into them through the local rate: `u_force` is half the range of the force over
machine_time +- u_machine_time (cut at the record's ends), which is rate x u_time on a ramp and stays above zero at
a peak, where a slope alone would say zero; `force_rate` is the chord slope over the same window. The machine's own
force uncertainty is added in quadrature only when the user states it; otherwise the column says it is not
included. A photo outside the machine record gets no force, with the reason.

Without a machine record (or without a stroke column) the stroke is the one implied by a stated constant speed,
speed x machine time, 0 before the start and held at a stated end of travel: every such value is marked "derived
from the stated speed" and never as a measurement.

Nominal stress is force / (width x thickness) of the cross-section the user states with its source. Strain is a
K-DIC gauge's mean axial and lateral strain per frame (`GaugeStrain`), joined to the photos by image name; the
run's reference image has strain 0 by definition. Every column carries its unit and its source: measured by the
testing machine, stated by the user, measured by K-DIC, read from the K-DIC acquisition record, or derived.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

# [prop] LOADS-FIX 5 (lead decision 12 Nov 2026; was 0.3 s, an operator's reaction time): on the real 11 Nov 2026
# records LOAD-SYNC read the offset two ways (the stop at the end of travel, the first motion) and the readings
# disagree by 0.7 to 0.9 s, both within 1 s; the default offset stays 0 s
DEFAULT_U_OFFSET_S = 1.0
DEFAULT_LINK_SOURCE = ("default: the machine's Start pressed with the start mark; uncertainty 1 s [prop]: on the "
                       "11 Nov 2026 records two readings of the offset (the stop at the end of travel, the first "
                       "motion) disagree by 0.7 to 0.9 s, both within 1 s")
BY_MACHINE, BY_USER, BY_KDIC = "measured by the testing machine", "stated by the user", "measured by K-DIC"
BY_ACQUISITION, DERIVED_WORD = "K-DIC acquisition record", "derived"
MEASURED = BY_MACHINE + " (interpolated to the photo's time)"
DERIVED = "derived from the stated speed"
BEFORE_START, AFTER_END = DERIVED + " (before the start mark: no travel)", DERIVED + " (after the stated end of travel)"
BEFORE_RECORD = "no value: the photo was taken before the machine record starts"
AT_REST = "at rest, before Start: the machine record's first sample (the machine had not started)"
AFTER_RECORD = "no value: the photo was taken after the machine record ends"
NO_RECORD = "no machine record given"
NO_STROKE = "no value: the machine record has no stroke column and no speed was stated"
REFERENCE_IMAGE = "reference image of the K-DIC run: strain zero by definition"
NOT_IN_RUN = "no value: this photo is not in the K-DIC run"
NO_GAUGE_VALUE = "no value: the gauge holds no valid point in this frame"
NO_RUN = "no K-DIC run given"
AXIAL = {"y": ("eyy", "exx"), "x": ("exx", "eyy")}      # axis of the pull -> (axial, lateral) strain component


class LoadsError(ValueError):
    """The inputs cannot be linked as asked; the text says why and what to give."""


@dataclass(frozen=True)
class TimeLink:
    """machine time = time since the start mark + `offset_s`; `u_offset_s` is the offset's standard uncertainty."""

    offset_s: float = 0.0
    u_offset_s: float = DEFAULT_U_OFFSET_S
    source: str = DEFAULT_LINK_SOURCE


@dataclass(frozen=True)
class StatedSpeed:
    mm_per_min: float
    source: str
    end_mm: float | None = None


@dataclass(frozen=True)
class CrossSection:
    width_mm: float
    thickness_mm: float
    source: str
    u_width_mm: float | None = None
    u_thickness_mm: float | None = None


@dataclass(frozen=True)
class GaugeStrain:
    """A K-DIC gauge's mean strain per frame: `stems` names each frame's image, `reference_stem` the run's
    reference image; `axial` and `lateral` (None where the gauge has no value) with their sigmas or None."""

    reference_stem: str
    stems: tuple[str, ...]
    axial: tuple
    lateral: tuple
    u_axial: tuple | None
    u_lateral: tuple | None
    measure: str
    method: str
    axis: str
    gauge_id: str
    sigma_label: str | None = None
    origin: Mapping = field(default_factory=dict)


@dataclass(frozen=True)
class ColumnDoc:
    name: str
    unit: str
    source: str


@dataclass(frozen=True, eq=False)
class LoadsTable:
    """One row per photo (`rows`: column name -> value or None), each column's unit and source (`columns`), what
    was read (`inputs`), remarks (`notes`) and the machine's curve (time, force, stroke or None) for the figure."""

    columns: tuple[ColumnDoc, ...]
    rows: tuple[Mapping, ...]
    inputs: Mapping
    notes: tuple[str, ...]
    curve: tuple | None = None


# ------------------------------------------------------------------ checks
def _positive(value, what: str) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise LoadsError(f"{what}: takes a positive number, got {value!r}; fix: give {what} as a positive number")
    return float(value)


def _check(link: TimeLink, speed, section, strain, record_stems) -> None:
    if not math.isfinite(link.offset_s) or not math.isfinite(link.u_offset_s) or link.u_offset_s < 0:
        raise LoadsError(f"time link: the offset must be a number and its uncertainty zero or more, got offset "
                         f"{link.offset_s!r} s, uncertainty {link.u_offset_s!r} s; fix: correct the offset")
    if speed is not None:
        _positive(speed.mm_per_min, "the stated speed (mm/min)")
        if speed.end_mm is not None:
            _positive(speed.end_mm, "the stated end of travel (mm)")
    if section is not None:
        _positive(section.width_mm, "the cross-section's width (mm)")
        _positive(section.thickness_mm, "the cross-section's thickness (mm)")
        if not str(section.source).strip():
            raise LoadsError("cross-section: its source is empty; fix: say where the width and thickness come from "
                             "(for example 'nominal, from the print file' or 'caliper, 3 readings')")
        for u, what in ((section.u_width_mm, "width"), (section.u_thickness_mm, "thickness")):
            if u is not None and (not math.isfinite(u) or u < 0):
                raise LoadsError(f"cross-section: the {what} uncertainty must be zero or more, got {u!r}")
    if strain is not None:
        if strain.axis not in AXIAL:
            raise LoadsError(f"strain: the axis of the pull is 'x' or 'y' (image axes), got {strain.axis!r}")
        n = len(strain.stems)
        if any(v is not None and len(v) != n for v in (strain.axial, strain.lateral, strain.u_axial, strain.u_lateral)):
            raise LoadsError("strain: the gauge's values do not match the run's frames in number")
        absent = [s for s in dict.fromkeys((strain.reference_stem, *strain.stems)) if s not in record_stems]
        if absent:
            more = "" if len(absent) <= 5 else f" and {len(absent) - 5} more"
            raise LoadsError(f"strain: {len(absent)} images of the K-DIC run are not photos of this record "
                             f"({', '.join(absent[:5])}{more}); fix: give the record the run's images come from")


# ------------------------------------------------------------------ values at one photo
def _window(time, values, tm: float, u: float):
    """(value at tm, half the range over tm +- u cut at the record's ends, chord rate there, whether cut)."""
    lo, hi = max(tm - u, float(time[0])), min(tm + u, float(time[-1]))
    value = float(np.interp(tm, time, values))
    if hi > lo:
        ends = np.interp([lo, hi], time, values)
        span = np.concatenate([ends, values[(time > lo) & (time < hi)]])
        cut = bool(tm - u < time[0] or tm + u > time[-1])
        return value, float(span.max() - span.min()) / 2, float(ends[1] - ends[0]) / (hi - lo), cut
    i = int(np.clip(np.searchsorted(time, tm, side="right"), 1, len(time) - 1))
    dt = float(time[i] - time[i - 1])
    return value, 0.0, (float(values[i] - values[i - 1]) / dt if dt > 0 else None), False


def _from_machine(time, values, tm: float, u: float, extra: float | None = None):
    """(value, u, rate, source, cut) of a machine column at machine time tm, or no value outside the record. A photo
    before the machine's Start (tm < 0) of a record that starts at or before the Start gets the record's first
    sample, at rest (LOADS-FIX2 4, LOAD-SYNC F5): no rate, and half the range over the window when the window
    reaches into the record."""
    at_rest = tm < time[0] <= 0.0
    if not at_rest and (tm < time[0] or tm > time[-1]):
        return None, None, None, BEFORE_RECORD if tm < time[0] else AFTER_RECORD, False
    value, half, rate, cut = _window(time, values, tm, u)
    if at_rest and tm + u <= time[0]:
        rate = None
    if extra is not None:
        half = math.sqrt(half * half + extra * extra)
    return value, half, rate, AT_REST if at_rest else MEASURED, cut


def _from_speed(speed: StatedSpeed, tm: float, u: float):
    rate = speed.mm_per_min / 60.0
    top = math.inf if speed.end_mm is None else speed.end_mm
    law = lambda t: min(max(rate * t, 0.0), top)      # noqa: E731
    source = BEFORE_START if tm < 0 else AFTER_END if rate * tm > top else DERIVED
    return law(tm), (law(tm + u) - law(tm - u)) / 2, source


def _strain_at(strain: GaugeStrain | None, stem: str) -> dict:
    out = dict.fromkeys(("strain_axial", "u_strain_axial", "strain_lateral", "u_strain_lateral",
                         "poisson_type_ratio", "u_poisson_type_ratio"))
    if strain is None:
        return {**out, "strain_source": NO_RUN}
    if stem == strain.reference_stem:
        return {**out, "strain_axial": 0.0, "strain_lateral": 0.0, "strain_source": REFERENCE_IMAGE}
    if stem not in strain.stems:
        return {**out, "strain_source": NOT_IN_RUN}
    k = strain.stems.index(stem)
    a, b = strain.axial[k], strain.lateral[k]
    ua = None if strain.u_axial is None or a is None else strain.u_axial[k]
    ub = None if strain.u_lateral is None or b is None else strain.u_lateral[k]
    out.update(strain_axial=a, u_strain_axial=ua, strain_lateral=b, u_strain_lateral=ub)
    if a is not None and b is not None and a != 0:
        out["poisson_type_ratio"] = -b / a
        if ua is not None and ub is not None and b != 0:
            out["u_poisson_type_ratio"] = abs(-b / a) * math.sqrt((ua / a) ** 2 + (ub / b) ** 2)
    source = NO_GAUGE_VALUE if a is None else f"{BY_KDIC} (mean over gauge {strain.gauge_id})"
    return {**out, "strain_source": source}


def _stress(force, u_force, section: CrossSection | None):
    if section is None or force is None:
        return None, None
    stress = force / (section.width_mm * section.thickness_mm)
    rw = (section.u_width_mm or 0.0) / section.width_mm
    rt = (section.u_thickness_mm or 0.0) / section.thickness_mm
    if force == 0:
        return stress, u_force / (section.width_mm * section.thickness_mm)
    return stress, abs(stress) * math.sqrt((u_force / force) ** 2 + rw ** 2 + rt ** 2)


# ------------------------------------------------------------------ the columns' units and sources
def _columns(photos, machine, link, speed, section, strain, u_machine) -> tuple[ColumnDoc, ...]:
    acq = f"{BY_ACQUISITION} (frame_times.csv)"
    mark = photos.start
    use = {} if machine is None else machine.columns

    def col(q: str) -> str:
        name = f" '{use[q].header}'" if use[q].header else ""
        return (f"{BY_MACHINE} (column {use[q].position}{name}, in {use[q].unit}), interpolated linearly to "
                "machine_time_s; before the machine's Start, its first sample (at rest)")

    if "stroke" in use:
        stroke = col("stroke")
    elif speed is not None:
        stroke = (f"{DERIVED} {speed.mm_per_min:g} mm/min ({speed.source}) and machine_time_s; not a reading of "
                  "the testing machine")
    else:
        stroke = f"{DERIVED_WORD}: no value (no stroke column and no stated speed)"
    force = col("force") if machine is not None else f"{DERIVED_WORD}: no value ({NO_RECORD})"
    own = (f"; the machine's own force uncertainty {u_machine:g} N ({BY_USER}) added in quadrature"
           if u_machine is not None else "; the testing machine's own force uncertainty is not included (none stated)")
    if section is None:
        stress = u_stress = f"{DERIVED_WORD}: no value (no cross-section stated)"
    else:
        stress = (f"{DERIVED_WORD}: nominal stress, force / (width x thickness), with {section.width_mm:g} mm x "
                  f"{section.thickness_mm:g} mm {BY_USER} ({section.source})")
        dims = [f"u({n}) {u:g} mm" for n, u in (("width", section.u_width_mm), ("thickness", section.u_thickness_mm))
                if u]
        u_stress = (f"{DERIVED_WORD}: first order from u_force_n" + (
            f" and {', '.join(dims)} ({BY_USER})" if dims else
            "; the uncertainties of the width and the thickness are not included (none stated)"))
    if strain is None:
        e_unit, axial, lateral, sigma = "1", *(f"{DERIVED_WORD}: no value ({NO_RUN})",) * 3
    else:
        e_unit = f"1 ({strain.measure} strain)"
        names = AXIAL[strain.axis]
        axial, lateral = (f"{BY_KDIC}: mean {c} over gauge {strain.gauge_id} (strain method {strain.method}; "
                          f"pull along image {strain.axis}), from the run's reference image" for c in names)
        sigma = f"{BY_KDIC}: the gauge's sigma ({strain.sigma_label or 'no label'})"
    window = "machine_time_s +- u_machine_time_s"
    return tuple(ColumnDoc(*c) for c in (
        ("frame_index", "-", acq), ("file_name", "-", acq), ("step_label", "-", acq),
        ("time_since_start_mark_s", "s", f"{BY_ACQUISITION}: centre of the bracket of the photo's exposure middle, "
         f"since the journal's '{mark.get('kind')}' mark of step {mark.get('step_index')}"),
        ("u_photo_time_s", "s", f"{DERIVED_WORD}: half-width of that bracket / sqrt 3 (rectangular distribution)"),
        ("machine_time_s", "s", f"{DERIVED_WORD}: time_since_start_mark_s + offset {link.offset_s:g} s "
         f"({link.source})"),
        ("u_machine_time_s", "s", f"{DERIVED_WORD}: root sum of squares of the offset's uncertainty "
         f"{link.u_offset_s:g} s and u_photo_time_s"),
        ("stroke_mm", "mm", stroke),
        ("u_stroke_mm", "mm", f"{DERIVED_WORD}: half the range of the stroke over {window} (the time link only)"),
        ("stroke_source", "-", f"{DERIVED_WORD}: where this row's stroke comes from"),
        ("force_n", "N", force),
        ("u_force_n", "N", f"{DERIVED_WORD}: half the range of the force over {window}, cut at the record's ends "
         f"(the time link, through the local force rate){own}"),
        ("force_rate_n_per_s", "N/s", f"{DERIVED_WORD}: chord slope of the force over {window}"),
        ("force_source", "-", f"{DERIVED_WORD}: where this row's force comes from"),
        ("stress_mpa", "MPa", stress), ("u_stress_mpa", "MPa", u_stress),
        ("strain_axial", e_unit, axial), ("u_strain_axial", "1", sigma),
        ("strain_lateral", e_unit, lateral), ("u_strain_lateral", "1", sigma),
        ("poisson_type_ratio", "1", f"{DERIVED_WORD}: -strain_lateral / strain_axial of the two gauge means (a "
         "Poisson-type ratio; a material's Poisson ratio only where the stress is uniaxial and uniform)"),
        ("u_poisson_type_ratio", "1", f"{DERIVED_WORD}: first order from the two gauge sigmas, their correlation "
         "neglected"),
        ("strain_source", "-", f"{DERIVED_WORD}: where this row's strain comes from"),
    ))


def _inputs(photos, machine, link, speed, section, strain, u_machine) -> dict:
    doc = photos.document()
    doc["time_bracket_rules"] = sorted({p.basis for p in photos.photos})
    area = None if section is None else section.width_mm * section.thickness_mm
    return {
        "record": doc,
        "machine_record": None if machine is None else machine.document(),
        "machine_force_uncertainty_n": u_machine,
        "time_link": {"offset_s": link.offset_s, "u_offset_s": link.u_offset_s, "source": link.source,
                      "rule": "machine time = time since the start mark + offset_s"},
        "stated_speed": None if speed is None else {"mm_per_min": speed.mm_per_min, "end_mm": speed.end_mm,
                                                    "source": speed.source},
        "cross_section": None if section is None else {
            "width_mm": section.width_mm, "thickness_mm": section.thickness_mm, "area_mm2": area,
            "source": section.source, "u_width_mm": section.u_width_mm, "u_thickness_mm": section.u_thickness_mm},
        "strain": None if strain is None else {
            **dict(strain.origin), "gauge": strain.gauge_id, "measure": strain.measure, "method": strain.method,
            "axis_of_pull": strain.axis, "axial": AXIAL[strain.axis][0], "lateral": AXIAL[strain.axis][1],
            "sigma_label": strain.sigma_label, "reference_image": strain.reference_stem,
            "frames": len(strain.stems)},
    }


def link_loads(photos, *, machine=None, link: TimeLink = TimeLink(), speed: StatedSpeed | None = None,
               section: CrossSection | None = None, strain: GaugeStrain | None = None,
               u_force_machine_n: float | None = None) -> LoadsTable:
    """The table of one row per photo of `photos` (`post.photo_times.PhotoTimes`): time, stroke, force with its
    uncertainty, nominal stress and gauge strain, from a machine record (`post.machine_record.MachineRecord`) or,
    without one, the stroke a stated speed implies."""
    if machine is None and speed is None:
        raise LoadsError("loads: no machine record and no stated speed, so neither force nor stroke can be given; "
                         "fix: give the machine's exported table, or the constant speed of the pull in mm/min")
    _check(link, speed, section, strain, {p.stem for p in photos.photos})
    if u_force_machine_n is not None:
        u_force_machine_n = _positive(u_force_machine_n, "the machine's force uncertainty (N)")
    rows, cut = [], 0
    for p in photos.photos:
        tm = p.time_s + link.offset_s
        u_t = math.sqrt(link.u_offset_s ** 2 + p.half_width_s ** 2 / 3.0)
        force = u_force = rate = stroke = u_stroke = None
        force_source, stroke_source = NO_RECORD, NO_STROKE
        if machine is not None:
            force, u_force, rate, force_source, was_cut = _from_machine(machine.time_s, machine.force_n, tm, u_t,
                                                                        u_force_machine_n)
            cut += was_cut
            if machine.stroke_mm is not None:
                stroke, u_stroke, _, stroke_source, _ = _from_machine(machine.time_s, machine.stroke_mm, tm, u_t)
        if (machine is None or machine.stroke_mm is None) and speed is not None:
            stroke, u_stroke, stroke_source = _from_speed(speed, tm, u_t)
        stress, u_stress = _stress(force, u_force, section)
        rows.append({
            "frame_index": p.frame_index, "file_name": p.file_name, "step_label": p.step_label,
            "time_since_start_mark_s": p.time_s, "u_photo_time_s": p.half_width_s / math.sqrt(3.0),
            "machine_time_s": tm, "u_machine_time_s": u_t, "stroke_mm": stroke, "u_stroke_mm": u_stroke,
            "stroke_source": stroke_source, "force_n": force, "u_force_n": u_force, "force_rate_n_per_s": rate,
            "force_source": force_source, "stress_mpa": stress, "u_stress_mpa": u_stress,
            **_strain_at(strain, p.stem)})
    notes = list(photos.notes) + ([f"machine record: {n}" for n in machine.notes] if machine is not None else [])
    if cut:
        notes.append(f"{cut} photos lie within the time uncertainty of the machine record's start or end: their "
                     "force window was cut at the record, so their force uncertainty may be understated")
    if machine is not None and machine.stroke_mm is not None and speed is not None:
        notes.append("the stated speed was not used: the machine record has a stroke column")
    if u_force_machine_n is None and machine is not None:
        notes.append("the force uncertainty holds the time link only; the testing machine's own force accuracy "
                     "(load cell class, range) is not included because none was stated")
    curve = None if machine is None else (machine.time_s, machine.force_n, machine.stroke_mm)
    return LoadsTable(_columns(photos, machine, link, speed, section, strain, u_force_machine_n), tuple(rows),
                      _inputs(photos, machine, link, speed, section, strain, u_force_machine_n), tuple(notes), curve)
