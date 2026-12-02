"""The sensors a plan names as wired, for a sensor log beside a photo series (the author's wish of 11 Nov 2026).

A plan's ``sensor_log`` section gives the scan rate and, for each analog input that has a sensor on it: a name, what
it measures, its unit, its scale and offset (``volts_per_unit`` and ``zero_v``, entered as the maker's data sheet or a
calibration prints them: value = (volts - zero_v) / volts_per_unit), the source of those two numbers, its expected
range and its terminal configuration. An input the plan does not name is treated as unconnected: it is not read and
nothing is stored for it. The log is software-timed on the host clock; it reads analog inputs only, drives no output
and makes no hardware clock tie (D-69c, D-77b).

A reading at the rail of its input, or outside the sensor's expected range, is flagged, never stored as a plain
measurement: ``flag_of``.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from .refusal import refuse

FORMAT = "kdic sensor_log 1"
TERMINALS = ("DIFF", "RSE", "NRSE")
MAX_RATE_HZ = 100.0   # one USB round trip per scan; a faster log needs the DAQ sample clock and its tie (D-77b)
MAX_RANGE_V = 10.0
RAIL_FRACTION = 1.03  # a reading at or beyond 1.03 x the input range read back is at the rail (10.3 V on +-10 V)
RAIL, OUT_OF_RANGE = "RAIL", "OUT_OF_RANGE"
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_PHYSICAL = re.compile(r"ai\d{1,2}")
_UNIT_BAD = re.compile(r"[\[\],;\"'\x00-\x1f]")
SOFTWARE_TIMED = ("software-timed: one on-demand scan of the named inputs per request, no DAQ sample clock; each scan "
                  "is stamped with the host-clock bracket (host_mono, integer ns) of its own read call")
ALIGNMENT = ("Photos and sensor scans line up by the host clock only (tens of milliseconds), not by a hardware tie: "
             "each scan carries the host-clock bracket of its own read call and each photo the host-clock bracket of "
             "its own capture call (the release command's bracket where the camera gives one). There is no hardware "
             "clock tie and no time on a DAQ clock in this record, and no time was mapped or interpolated.")
UNNAMED = ("an analog input the plan does not name as a sensor is treated as unconnected: it is not read and nothing "
           "is stored for it")
FLAG_TEXTS = {
    RAIL: f"the reading is at or beyond {RAIL_FRACTION:g} x the input range read back (the rail): the input is "
          "saturated or miswired, so the raw volts are kept and no scaled value is stored",
    OUT_OF_RANGE: "the scaled value lies outside the sensor's expected range: it is kept with this flag",
}
LABEL = "sensor log on the host clock: no clock tie, no DAQ time"
TOKEN = "N/A (no DAQ clock): sensor log on the host clock, no clock tie, no DAQ time"


def _text(who: str, key: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{who}: {key} is missing (a text is needed)")
    return value


def _number(who: str, key: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{who}: {key} must be a number, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class Sensor:
    """One wired sensor: value [unit] = (volts - zero_v) / volts_per_unit. ``source`` says where volts_per_unit and
    zero_v come from (a data sheet, a calibration record); expected_min and expected_max are in ``unit``."""

    physical: str
    name: str
    measures: str
    unit: str
    volts_per_unit: float
    zero_v: float
    source: str
    expected_min: float
    expected_max: float
    terminal: str = "DIFF"
    range_v: float = 10.0

    def __post_init__(self) -> None:
        who = f"sensor {self.name!r}"
        if not isinstance(self.name, str) or not _NAME.fullmatch(self.name):
            raise ValueError(f"{who}: the name is letters, digits and '_' and starts with a letter (it heads the "
                             "sensor's columns in the log)")
        if not isinstance(self.physical, str) or not _PHYSICAL.fullmatch(self.physical):
            raise ValueError(f"{who}: physical is an analog input such as ai0, got {self.physical!r}")
        _text(who, "measures (what the sensor measures)", self.measures)
        _text(who, "source (where volts_per_unit and zero_v come from, such as the maker's data sheet)", self.source)
        if not isinstance(self.unit, str) or not self.unit.strip() or len(self.unit) > 16 \
                or _UNIT_BAD.search(self.unit):
            raise ValueError(f"{who}: the unit is a short text such as deg, N or mm (no brackets, commas or quotes), "
                             f"got {self.unit!r}")
        if self.terminal not in TERMINALS:
            raise ValueError(f"{who}: terminal must be one of {', '.join(TERMINALS)}, got {self.terminal!r}")
        for key in ("volts_per_unit", "zero_v", "expected_min", "expected_max", "range_v"):
            object.__setattr__(self, key, _number(who, key, getattr(self, key)))
        if self.volts_per_unit == 0.0:
            raise ValueError(f"{who}: volts_per_unit (volts per {self.unit}) cannot be 0")
        if not self.expected_min < self.expected_max:
            raise ValueError(f"{who}: expected_min must be below expected_max, got {self.expected_min:g} and "
                             f"{self.expected_max:g} {self.unit}")
        if not 0.0 < self.range_v <= MAX_RANGE_V:
            raise ValueError(f"{who}: range_v (the input range, +-V) must be above 0 and at most {MAX_RANGE_V:g}")
        lo, hi = self.expected_v
        if lo < -self.range_v or hi > self.range_v:
            raise ValueError(f"{who}: its expected range {self.expected_min:g} to {self.expected_max:g} {self.unit} "
                             f"is {lo:g} to {hi:g} V, which does not fit the +-{self.range_v:g} V input range planned")

    def value(self, volts: float) -> float:
        return (volts - self.zero_v) / self.volts_per_unit

    def volts(self, value: float) -> float:
        return self.zero_v + value * self.volts_per_unit

    @property
    def expected_v(self) -> tuple[float, float]:
        ends = (self.volts(self.expected_min), self.volts(self.expected_max))
        return min(ends), max(ends)

    @property
    def formula(self) -> str:
        return f"value = (volts - {self.zero_v!r}) / {self.volts_per_unit!r}"

    @property
    def columns(self) -> tuple[str, str]:
        return f"{self.name} raw [V]", f"{self.name} [{self.unit}]"


@dataclass(frozen=True)
class SensorLog:
    """The plan's sensor log: ``rate_hz`` scans per second (software-timed) of the named sensors."""

    rate_hz: float = 10.0
    sensors: tuple[Sensor, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "sensors", tuple(self.sensors))
        object.__setattr__(self, "rate_hz", _number("sensor_log", "rate_hz", self.rate_hz))
        if not 0.0 < self.rate_hz <= MAX_RATE_HZ:
            raise ValueError(f"sensor_log: the rate must be above 0 and at most {MAX_RATE_HZ:g} scans per second (the "
                             f"log is software-timed, one read per scan), got {self.rate_hz:g}")
        if not self.sensors:
            raise ValueError("sensor_log: name at least one sensor (an input without a sensor entry is treated as "
                             "unconnected and is not read)")
        for what, values in (("name", [s.name for s in self.sensors]),
                             ("analog input", [s.physical for s in self.sensors])):
            twice = sorted({v for v in values if values.count(v) > 1})
            if twice:
                raise ValueError(f"sensor_log: the {what} {', '.join(twice)} is used twice")

    @classmethod
    def from_dict(cls, d: dict) -> "SensorLog":
        d = dict(d)
        return cls(sensors=tuple(Sensor(**s) for s in d.pop("sensors", ())), **d)


def check_channels(log: SensorLog, *, inputs: tuple[str, ...], tie_channel: str, model: str) -> None:
    """Refuse a sensor on the reserved clock-tie input (R-TIE, D-59c) or on an input the device's log does not read."""
    for s in log.sensors:
        if s.physical == tie_channel:
            raise refuse("R-TIE", f"sensor {s.name} is planned on {s.physical}, the reserved clock-tie input of the "
                                  f"{model}; a sensor log leaves it alone")
        if s.physical not in inputs:
            raise refuse("R-RATE", f"sensor {s.name} is planned on {s.physical}; a sensor log on the {model} reads "
                                   f"{inputs[0]} to {inputs[-1]}",
                         fix=f"Wire the sensor to one of {inputs[0]} to {inputs[-1]} and name that input in the plan.",
                         next_step="Edit the plan's sensor_log, then check again.")


def flag_of(sensor: Sensor, volts: float, range_v: float) -> str:
    """"" for a plain reading, RAIL at the rail of the input, OUT_OF_RANGE outside the sensor's expected range."""
    if not abs(volts) < RAIL_FRACTION * range_v:  # a NaN is no reading either
        return RAIL
    return "" if sensor.expected_min <= sensor.value(volts) <= sensor.expected_max else OUT_OF_RANGE


def cells(sensors: tuple[Sensor, ...], ranges: list[float], volts: tuple[float, ...]) -> tuple[list[str], list[str]]:
    """One scan's CSV cells (raw volts and scaled value per sensor; no scaled value at the rail) and its flags."""
    out, flags = [], []
    for s, rng, v in zip(sensors, ranges, volts):
        flag = flag_of(s, v, rng)
        out += [repr(float(v)), "" if flag == RAIL else repr(s.value(float(v)))]
        flags.append(flag)
    return out, flags


def flags_text(sensors: tuple[Sensor, ...], flags: list[str]) -> str:
    return ";".join(f"{s.name}:{f}" for s, f in zip(sensors, flags) if f)


def channel_doc(s: Sensor, rb: dict) -> dict:
    """A sensor as sensors.json states it: the plan's entry, its formula, and the input as the device read it back."""
    lo, hi = s.expected_v
    return {"physical": s.physical, "name": s.name, "measures": s.measures, "unit": s.unit,
            "volts_per_unit": s.volts_per_unit, "zero_v": s.zero_v, "formula": s.formula, "source": s.source,
            "expected": {"min": s.expected_min, "max": s.expected_max, "unit": s.unit}, "expected_v": [lo, hi],
            "terminal": rb["terminal"], "terminal_planned": s.terminal, "range_v": rb["range_v"],
            "range_requested_v": s.range_v, "rail_v": RAIL_FRACTION * rb["range_v"],
            "columns": {"raw_volts": s.columns[0], "value": s.columns[1]}}


def warning(s: Sensor, row: dict) -> str:
    """The plain warning for a channel the check before the series flagged (``row``: its check statistics)."""
    n, total = row["n_rail"] or row["n_out_of_range"], row["n_scans"]
    if row["flag"] == RAIL:
        return (f"sensor {s.name} ({s.physical}) sits at the rail of its +-{row['range_v']:g} V input: "
                f"{row['mean_v']:.2f} V in {n} of {total} scans (flat to {row['sd_v'] * 1e3:.1f} mV). This is not a "
                f"reading of {s.measures}: check the sensor's supply, signal and ground wires and the plan's terminal "
                "setting. The series can still run: these scans are stored as raw volts with the flag RAIL and no "
                "scaled value.")
    lo, hi = s.expected_v
    return (f"sensor {s.name} ({s.physical}) reads {row['mean_v']:.3f} V = {s.value(row['mean_v']):.3g} {s.unit}, "
            f"outside its expected range {s.expected_min:g} to {s.expected_max:g} {s.unit} ({lo:g} to {hi:g} V), in "
            f"{n} of {total} scans: check the wiring and the plan's scale (volts_per_unit, zero_v). The series can "
            "still run: these scans are stored with the flag OUT_OF_RANGE.")


def readme_lines(log: SensorLog, summary: dict | None) -> list[str]:
    """The README's sensor lines: what the plan names as wired, what was logged and what was flagged."""
    named = "; ".join(f"{s.name} on {s.physical} [{s.unit}] ({s.measures}; {s.formula}; scale from: {s.source})"
                      for s in log.sensors)
    lines = [f"- Sensors the plan names as wired ({log.rate_hz:g} scans per second, software-timed): {named}"]
    if summary is None:
        lines.append("- Sensor log: not summarised (the run did not end its log); sensors/samples.csv holds the scans "
                     "read")
    else:
        flagged = [f"{name} {kind} in {c[key]} of {summary['scans']} scans ({note})"
                   for name, c in summary["channels"].items()
                   for kind, key, note in ((RAIL, "n_rail", "raw volts kept, no scaled value"),
                                           (OUT_OF_RANGE, "n_out_of_range", "value kept with its flag")) if c[key]]
        lines.append(f"- Sensor log: {summary['scans']} scans, {summary['late_scans']} of them late; "
                     + ("FLAGGED, not plain measurements: " + "; ".join(flagged) if flagged else "no scan flagged"))
    lines.append(f"- {UNNAMED[0].upper()}{UNNAMED[1:]}.")
    return lines


def example_log() -> SensorLog:
    """The plan template's example: a Seika NA2-10 inclinometer on ai0, with the maker's data-sheet values stated as
    such (they are not a calibration of the lab's own sensor)."""
    return SensorLog(rate_hz=10.0, sensors=(Sensor(
        "ai0", "tilt", "tilt angle (Seika NA2-10 inclinometer)", "deg", volts_per_unit=0.2, zero_v=2.5,
        source="maker's data sheet (Seika NA2-10): nominal sensitivity 200 mV per degree, output 2.5 V +- 2 V over "
               "+-10 deg (about 2.5 V at level), supply 9 to 30 V external; data-sheet values, not a calibration of "
               "this sensor",
        expected_min=-10.0, expected_max=10.0, terminal="DIFF"),))


FILES = ("sensors/ (sensors.json: the named sensors, their scales and sources, the input read-backs and the check "
         "before the series; sensors/samples.csv: every scan's raw volts and scaled values with units, its host "
         "bracket and its flags; sensors/photos.csv: each photo's host bracket beside the scan nearest to it)")
