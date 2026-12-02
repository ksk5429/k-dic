"""PTP and Sony PC Remote facts and dataset decoding for the a7 II plug-in.

Ported from session 53's own camera lab (``camera_lab/t1_wpd_capture.py`` and ``capture_once.py``, 2026-10-23,
reuse allowed for this lane), which took the protocol facts from libgphoto2's ptp2 sources read only (no code
copied) and the a7 II study (``plans/experiments_work/reviews/sony_a7ii/A7II_PYTHON_USB.md``). That route delivered
whole uncompressed ARWs on the lab's body (records ``2026-10-23_a7ii_capture-once-*``).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Protocol

OK = 0x2001
DEVICE_BUSY = 0x2019
GET_DEVICE_INFO, GET_OBJECT_INFO, GET_OBJECT = 0x1001, 0x1008, 0x1009
SDIO_CONNECT, SDIO_GET_EXT_INFO, SDIO_SET_EXT_PROP, SDIO_CONTROL, SDIO_GET_ALL_PROPS = (0x9201, 0x9202, 0x9205,
                                                                                       0x9207, 0x9209)
SHOT = 0xFFFFC001  # Sony "shot in memory" handle: a transfer handle, never an image identity
S1, S2, OIM, PRIORITY = 0xD2C1, 0xD2C2, 0xD215, 0xD25A
# PriorityMode 0xD25A (INT8): 0 Camera, 1 Application (PC Remote), libgphoto2's names as
# camera_lab/P2_SONY_PTP_PROTOCOL.md sections 4 (row 6) and 8.1 record them. The a7 II does not list 0xD25A, yet
# answered OK to 1 in every session. K-DIC sends 0 at the end of a session;
# whether this frees the body's buttons is to be confirmed at the bench.
PRIORITY_BODY, PRIORITY_PC = 0, 1
P_QUALITY, P_FNUMBER, P_FOCUS, P_PROGRAM, P_DRIVE = 0x5004, 0x5007, 0x500A, 0x500E, 0x5013
P_SHUTTER, P_ASPECT, P_BATTERY, P_ISO, P_MOVIE = 0xD20D, 0xD211, 0xD218, 0xD21E, 0xD21D
P_WB, P_EXPCOMP = 0x5005, 0x5010
QUALITY = {0x01: "JPEG Light", 0x02: "JPEG Standard", 0x03: "JPEG Fine", 0x04: "JPEG Extra Fine", 0x10: "RAW",
           0x11: "RAW+JPEG", 0x12: "RAW+JPEG", 0x13: "RAW+JPEG", 0x14: "RAW+JPEG"}
FOCUS = {1: "MF", 2: "AF-S", 0x8004: "AF-C", 0x8005: "AF-A", 0x8006: "DMF"}
PROGRAM = {1: "M", 2: "P", 3: "A", 4: "S"}
DRIVE = {1: "single", 2: "continuous hi", 0x8012: "continuous lo", 0x8015: "continuous mid"}
ASPECT = {1: "3:2", 2: "16:9"}
_DTYPE = {1: "b", 2: "B", 3: "h", 4: "H", 5: "i", 6: "I", 7: "q", 8: "Q"}


@dataclass(frozen=True)
class Reply:
    code: int
    params: tuple
    data: bytes | None


class Transport(Protocol):
    """One PTP transaction at a time (WPD MTP-extension pass-through, or a recorded fake)."""

    simulated: bool

    def transaction(self, opcode: int, params: tuple = (), data_out: bytes | None = None,
                    read: bool = False) -> Reply: ...
    def close(self) -> None: ...


class Rd:
    def __init__(self, b: bytes, off: int = 0) -> None:
        self.b, self.o = b, off

    def left(self) -> int:
        return len(self.b) - self.o

    def un(self, fmt: str) -> Any:
        v = struct.unpack_from("<" + fmt, self.b, self.o)[0]
        self.o += struct.calcsize(fmt)
        return v

    def s(self) -> str:
        n = self.un("B")
        txt = self.b[self.o:self.o + 2 * n].decode("utf-16-le", "replace")
        self.o += 2 * n
        return txt.rstrip("\x00")

    def arr(self, fmt: str) -> list:
        return [self.un(fmt) for _ in range(self.un("I"))]

    def value(self, dt: int) -> Any:
        if dt in _DTYPE:
            return self.un(_DTYPE[dt])
        if dt in (9, 10):
            v = self.b[self.o:self.o + 16].hex()
            self.o += 16
            return v
        if dt & 0x4000 and (dt & 0xFF) in _DTYPE:
            return self.arr(_DTYPE[dt & 0xFF])
        if dt == 0xFFFF:
            return self.s()
        raise ValueError(f"unknown PTP datatype 0x{dt:04X} at offset {self.o}")


def parse_device_info(b: bytes) -> dict:
    r = Rd(b)
    d = {"StandardVersion": r.un("H"), "VendorExtensionID": r.un("I"), "VendorExtensionVersion": r.un("H"),
         "VendorExtensionDesc": r.s(), "FunctionalMode": r.un("H"), "OperationsSupported": r.arr("H"),
         "EventsSupported": r.arr("H"), "DevicePropertiesSupported": r.arr("H"), "CaptureFormats": r.arr("H"),
         "ImageFormats": r.arr("H"), "Manufacturer": r.s(), "Model": r.s(), "DeviceVersion": r.s(),
         "SerialNumber": r.s()}
    return d


def parse_object_info(b: bytes) -> dict:
    r = Rd(b)
    keys = [("StorageID", "I"), ("ObjectFormat", "H"), ("ProtectionStatus", "H"), ("ObjectCompressedSize", "I"),
            ("ThumbFormat", "H"), ("ThumbCompressedSize", "I"), ("ThumbPixWidth", "I"), ("ThumbPixHeight", "I"),
            ("ImagePixWidth", "I"), ("ImagePixHeight", "I"), ("ImageBitDepth", "I"), ("ParentObject", "I"),
            ("AssociationType", "H"), ("AssociationDesc", "I"), ("SequenceNumber", "I")]
    d = {k: r.un(f) for k, f in keys}
    for k in ("Filename", "CaptureDate", "ModificationDate", "Keywords"):
        d[k] = r.s() if r.left() else None
    return d


def _dpd(r: Rd) -> dict:
    """Sony DPD: code u16, type u16, getset u8, is_enabled u8, default, current, form flag u8, form."""
    code, dt, getset, enabled = r.un("H"), r.un("H"), r.un("B"), r.un("B")
    d = {"code": code, "datatype": dt, "getset": getset, "is_enabled": enabled, "default": r.value(dt)}
    if not (dt == 0xFFFF and r.left() == 0):
        d["current"] = r.value(dt)
        if r.left() >= 1:
            ff = r.un("B")
            d["form_flag"] = ff
            if ff == 1:
                d["range"] = [r.value(dt) for _ in range(3)]
            elif ff == 2:
                d["enum"] = [r.value(dt) for _ in range(r.un("H"))]
                if r.left() >= 2 and struct.unpack_from("<H", r.b, r.o)[0] < 0x200:  # newer bodies' second list
                    d["enum2"] = [r.value(dt) for _ in range(r.un("H"))]
    return d


def parse_all_props(b: bytes) -> dict[int, dict]:
    """The 0x9209 reply: every Sony device-property descriptor, by property code."""
    r = Rd(b)
    r.un("I")
    r.un("I")
    props = {}
    while r.left() > 0:
        d = _dpd(r)
        props[d["code"]] = d
    return props


def shutter_seconds(v: int | None) -> float | None:
    """0xD20D is numerator << 16 | denominator; 0 is BULB."""
    if not v:
        return None
    num, den = v >> 16, v & 0xFFFF
    return num / den if den else None


def battery_percent(d: dict | None) -> int | None:
    if not d or d.get("current") is None:
        return None
    v = d["current"]
    if v == -1:  # not known (the recorded body's default), never 0 % (audit 2, ACQ-SONY-6)
        return None
    if d.get("form_flag") == 1:
        lo, hi = d["range"][0], d["range"][1]
        lo = 0 if lo == -1 else lo
        return None if hi - lo + 1 == 0 else int((v - lo + 1) * 100 / (hi - lo + 1))
    return v


def key_settings(p: dict[int, dict]) -> dict:
    """The settings the gate compares, in the plan's words (None where the body did not report one)."""
    def cur(code: int) -> Any:
        return p.get(code, {}).get("current")

    iso, fnum, q = cur(P_ISO), cur(P_FNUMBER), cur(P_QUALITY)
    return {"quality": None if q is None else QUALITY.get(q, f"code {q}"),
            "drive": None if cur(P_DRIVE) is None else DRIVE.get(cur(P_DRIVE), f"code {cur(P_DRIVE)}"),
            "aspect": None if cur(P_ASPECT) is None else ASPECT.get(cur(P_ASPECT), f"code {cur(P_ASPECT)}"),
            "focus_mode": None if cur(P_FOCUS) is None else FOCUS.get(cur(P_FOCUS), f"code {cur(P_FOCUS)}"),
            "shutter_s": shutter_seconds(cur(P_SHUTTER)),
            "f_number": None if not fnum else fnum / 100,
            "iso": None if iso is None else ("AUTO" if iso & 0xFFFFFF == 0xFFFFFF else iso & 0xFFFFFF),
            "program": None if cur(P_PROGRAM) is None else PROGRAM.get(cur(P_PROGRAM), f"code {cur(P_PROGRAM)}"),
            "white_balance": None if cur(P_WB) is None else white_balance(cur(P_WB)),
            "exposure_comp": None if cur(P_EXPCOMP) is None else cur(P_EXPCOMP) / 1000,
            "battery_pct": battery_percent(p.get(P_BATTERY)), "object_in_memory": cur(OIM),
            "movie_recording": cur(P_MOVIE)}


TAGS = {"quality": "PTP 0x5004", "drive": "PTP 0x5013", "aspect": "PTP 0xD211", "focus_mode": "PTP 0x500A",
        "shutter_s": "PTP 0xD20D", "f_number": "PTP 0x5007", "iso": "PTP 0xD21E", "program": "PTP 0x500E",
        "white_balance": "PTP 0x5005", "exposure_comp": "PTP 0x5010"}

# ---- settings writes (author D-70a, spec 001 FR-013a) -----------------------------------------------------------
# Property names: the PTP standard's own (ISO 15740 device property codes 0x5001-0x5013) and the Sony codes this
# plug-in already uses; any other code is listed by its number only.
PROP_NAMES = {0x5001: "BatteryLevel", 0x5002: "FunctionalMode", 0x5003: "ImageSize",
              0x5004: "CompressionSetting (Sony: image quality)", 0x5005: "WhiteBalance", 0x5006: "RGBGain",
              0x5007: "FNumber", 0x5008: "FocalLength", 0x5009: "FocusDistance", 0x500A: "FocusMode",
              0x500B: "ExposureMeteringMode", 0x500C: "FlashMode", 0x500D: "ExposureTime",
              0x500E: "ExposureProgramMode", 0x500F: "ExposureIndex", 0x5010: "ExposureBiasCompensation",
              0x5011: "DateTime", 0x5012: "CaptureDelay", 0x5013: "StillCaptureMode (Sony: drive mode)",
              P_SHUTTER: "Sony shutter speed", P_ASPECT: "Sony aspect ratio", OIM: "Sony object in memory",
              P_BATTERY: "Sony battery level", P_MOVIE: "Sony movie recording", P_ISO: "Sony ISO",
              PRIORITY: "Sony priority mode", S1: "Sony S1 button (half press)", S2: "Sony S2 button (full press)"}
WHITE_BALANCE = {1: "manual", 2: "automatic", 3: "one-push automatic", 4: "daylight", 5: "fluorescent",
                 6: "tungsten", 7: "flash"}  # the PTP standard's values; Sony's own (0x8000 and up) by code only


def white_balance(v: int) -> str:
    return WHITE_BALANCE.get(v, f"code 0x{v:04X}")


def _iso(v: int) -> Any:
    return "AUTO" if v & 0xFFFFFF == 0xFFFFFF else v & 0xFFFFFF


def _shutter_raw(seconds: Any) -> int:
    """Seconds to 0xD20D's numerator << 16 | denominator (1/15 s -> 1 << 16 | 15)."""
    f = Fraction(str(seconds)).limit_denominator(0xFFFF)
    if f <= 0 or f.numerator > 0xFFFF:
        raise ValueError(f"{seconds} s has no 0xD20D form")
    return f.numerator << 16 | f.denominator


@dataclass(frozen=True)
class Setting:
    """One setting K-DIC may write (D-70a): the plan's word, its property, the decoding into the plan's words and,
    for numbers, the encoding of a planned value (``None``: the planned word is looked up in the camera's list)."""

    name: str
    code: int
    decode: Callable[[int], Any]
    encode: Callable[[Any], int] | None = None


SETTINGS = {s.name: s for s in (
    Setting("program", P_PROGRAM, lambda v: PROGRAM.get(v, f"code {v}")),
    Setting("shutter_s", P_SHUTTER, shutter_seconds, _shutter_raw),
    Setting("f_number", P_FNUMBER, lambda v: v / 100 if v else None, lambda x: round(float(x) * 100)),
    Setting("iso", P_ISO, _iso, lambda x: 0xFFFFFF if str(x).upper() == "AUTO" else int(x)),
    Setting("white_balance", P_WB, white_balance),
    Setting("drive", P_DRIVE, lambda v: DRIVE.get(v, f"code {v}")),
    Setting("focus_mode", P_FOCUS, lambda v: FOCUS.get(v, f"code {v}")),
    Setting("quality", P_QUALITY, lambda v: QUALITY.get(v, f"code {v}")),
    Setting("exposure_comp", P_EXPCOMP, lambda v: v / 1000, lambda x: round(float(x) * 1000)))}
WRITE_CODES = frozenset(s.code for s in SETTINGS.values())
NO_PROPERTY = {"raw_type": "RAW File Type has no PTP property on the a7 II; set it on the body (MENU > Camera "
                           "Settings > RAW File Type); the first ARW proves it (Compression 1)"}


def settable(d: dict) -> bool:
    """The camera declares the property settable: get/set flag 1 (PTP Get/Set) and enabled 1. The button controls
    (flag 0x81 or 0x83) are not settings."""
    return d.get("getset") == 1 and d.get("is_enabled") == 1


def is_allowed(d: dict, raw: int) -> bool:
    """``raw`` is a value the camera lists as allowed: in its enumeration (and in its second list, where a body
    reports one), or on its range's grid; a property with neither allows nothing."""
    if d.get("form_flag") == 2:
        return raw in d.get("enum", ()) and ("enum2" not in d or raw in d["enum2"])
    if d.get("form_flag") == 1:
        lo, hi, step = d["range"]
        return lo <= raw <= hi and (step == 0 and raw == lo or step > 0 and (raw - lo) % step == 0)
    return False


def encode(datatype: int, raw: int) -> bytes:
    """A value in the property's own PTP datatype, for 0x9205 (struct.error when it does not fit)."""
    if datatype not in _DTYPE:
        raise ValueError(f"PTP datatype 0x{datatype:04X} cannot be written")
    return struct.pack("<" + _DTYPE[datatype], raw)


def decode_value(datatype: int, data: bytes) -> int | None:
    """The value a 0x9205 data phase carries, or None when its length is not the datatype's."""
    fmt = "<" + _DTYPE.get(datatype, "")
    if datatype not in _DTYPE or len(data) != struct.calcsize(fmt):
        return None
    return struct.unpack(fmt, data)[0]


def describe(d: dict) -> dict:
    """One descriptor as a listing row: code, name, settable flag, current and allowed values (raw and, for the
    D-70a settings, in the plan's words)."""
    setting = next((s for s in SETTINGS.values() if s.code == d["code"]), None)
    words = (lambda v: in_words(setting, v)) if setting else (lambda v: v)
    row = {"code": f"0x{d['code']:04X}", "name": PROP_NAMES.get(d["code"], "not named in K-DIC"),
           "setting": setting.name if setting else None, "datatype": f"0x{d['datatype']:04X}",
           "getset": d.get("getset"), "is_enabled": d.get("is_enabled"), "settable": settable(d),
           "current_raw": d.get("current"), "current": words(d.get("current")), "default_raw": d.get("default")}
    if d.get("form_flag") == 2:
        row["allowed"] = {"form": "enumeration", "raw": list(d.get("enum", ())),
                          "values": [words(v) for v in d.get("enum", ())]}
        if "enum2" in d:
            row["allowed"]["raw_second_list"] = list(d["enum2"])
    elif d.get("form_flag") == 1:
        lo, hi, step = d["range"]
        row["allowed"] = {"form": "range", "raw": [lo, hi, step], "values": [words(lo), words(hi), step]}
    else:
        row["allowed"] = {"form": "none", "raw": [], "values": []}
    return row


def in_words(setting: Setting, v: Any) -> Any:
    try:
        return None if v is None or isinstance(v, str) else setting.decode(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return f"code {v}"
