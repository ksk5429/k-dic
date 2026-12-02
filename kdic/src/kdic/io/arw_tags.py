"""The a7 II ARW's TIFF tags and the per-file conditions for analysis (lane RAW, D-64b; KR-005; S7r).

Provenance: written from the a7 II study (plans/experiments_work/reviews/sony_a7ii/SONY_A7II_STUDY.md §0 item 2,
§3.1-§3.4) and the public TIFF 6.0 layout (header, IFD entries, SubIFDs, EXIF IFD); no LibRaw or other RAW-decoder
source was read. The Sony maker note is read as a plain IFD whose offsets count from the file start (as in the
lab's v3.10 files), after an optional 12-byte "SONY DSC" header.

The study's five conditions, each checked on every file from its own tags:
1. firmware >= 2.00 (IFD0 Software "ILCE-7M2 vX.YY"), the first to write uncompressed RAW;
2. RAW File Type Uncompressed: SubIFD Compression 1 (and SonyRawFileType 0x7000 = 0 where present); Sony's
   compressed ARW is lossy (§3.2);
3. Drive Single Shooting and 5. no Bulb: SubIFD BitsPerSample 14, because the body records 12-bit RAW under
   continuous drive and bulb (§3.1); `kdic.io.raw_arw` also checks that the stored values use all 14 bits;
4. Long Exposure NR Off: maker note 0x2008 = 0 (0x10001 = a dark frame was subtracted, 12 bits).
Besides: the container (a TIFF-based ARW with a colour-filter-array SubIFD, not a DNG), the body (Make SONY, Model
ILCE-7M2, maker note SonyModelID 0xB001 = 340 where readable) and the RGGB 2 x 2 colour-filter layout.

The drive state (lane RAWDUP, lead ruling 32 (c)) is recorded, not a condition: maker note 0xB049 ReleaseMode and
0xB04A SequenceNumber (int16u), with the values of ExifTool's public Sony tag page
https://exiftool.org/TagNames/Sony.html ("Sony Tags" table; the copy fetched 2026-10-28 has sha256
da5b6d6e3ae71af0ca1f148429f1334dcc3d8425527c6f4b5ff4cb954e8fc881, the copy the a7 II study recorded). An absent tag,
an unreadable maker note or a value the page does not list is "not checked", never guessed. Under White Balance or
DRO bracketing the a7 II writes one exposure several times, which `kdic.io.images` refuses by its equal raw samples
(spec 002 FR-009); on the bench of 2026-10-26 such files carry ReleaseMode 6 and SequenceNumber 1, 2, 3.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from typing import Mapping

from kdic.io.images import UnsupportedImageError

EXPECTED_MAKE = "SONY"
EXPECTED_MODEL = "ILCE-7M2"
SONY_MODEL_ID = 340                   # maker note 0xB001 for the ILCE-7M2 (study §3.1, Format row)
MIN_FIRMWARE = (2, 0)                 # firmware 2.00 added RAW File Type Uncompressed (study §3.1)
TAG_CONDITIONS = ("arw_container", "body", "firmware_2_00", "uncompressed", "single_shooting",
                  "long_exposure_nr_off", "no_bulb", "cfa_rggb")
MAKERNOTE_TAGS = {0x2008: "long_exposure_nr", 0x2009: "high_iso_nr", 0x2011: "shading_comp",
                  0x2012: "chromatic_aberration_comp", 0x2013: "distortion_comp", 0x201A: "e_front_curtain",
                  0xB001: "sony_model_id", 0xB026: "steadyshot", 0xB027: "lens_type",
                  0xB049: "release_mode", 0xB04A: "sequence_number"}
# Maker note 0xB049 ReleaseMode and 0xB04A SequenceNumber as ExifTool's Sony tag page lists them (module docstring)
RELEASE_MODES = {0: "Normal", 2: "Continuous", 5: "Exposure Bracketing", 6: "White Balance Bracketing",
                 8: "DRO Bracketing"}
BRACKETING_MODES = (5, 6, 8)
NOT_AVAILABLE = 65535                 # "n/a" for both tags
BRACKET_STATES = ("not bracketed", "bracketed", "continuous", "not checked")

_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4}
_MAX_ENTRIES = 1024
_CFA_RGGB = bytes((0, 1, 1, 2))      # TIFF/EP CFAPattern codes: 0 red, 1 green, 2 blue
_FIRMWARE = re.compile(r"v(\d+)\.(\d+)\s*$")


class ArwRefusedError(UnsupportedImageError):
    """An ARW file that K-DIC refuses for analysis, with the reason and what to do."""


@dataclass(frozen=True)
class Condition:
    name: str
    passed: bool
    evidence: str
    problem: str = ""
    remedy: str = ""


@dataclass(frozen=True)
class BracketState:
    """The drive state the maker note records (one of BRACKET_STATES) and the tags it rests on, as stored."""

    state: str
    release_mode: int | None
    sequence_number: int | None
    evidence: str

    @property
    def mode_name(self) -> str | None:
        return RELEASE_MODES.get(self.release_mode)


@dataclass(frozen=True)
class ArwTags:
    """The tags of one ARW that the conditions and the reader use (values as stored)."""

    make: str
    model: str
    software: str
    firmware: tuple[int, int] | None
    orientation: int | None
    dng: bool
    subifd_offset: int
    width: int
    height: int
    bits_per_sample: int | None
    compression: int | None
    photometric: int | None
    cfa: str | None                   # "RGGB" or the stored codes
    sony_raw_file_type: int | None
    strip_offsets: tuple[int, ...]
    strip_byte_counts: tuple[int, ...]
    exposure_time_s: float | None
    f_number: float | None
    iso: int | None
    camera_time: str
    focal_length_mm: float | None
    lens_model: str
    makernote: Mapping[int, int] | None    # the MAKERNOTE_TAGS found (first value), None if unreadable

    @property
    def firmware_text(self) -> str:
        return "unknown" if self.firmware is None else f"{self.firmware[0]}.{self.firmware[1]:02d}"

    @property
    def long_exposure_nr(self) -> int | None:
        return None if self.makernote is None else self.makernote.get(0x2008)

    @property
    def sony_model_id(self) -> int | None:
        return None if self.makernote is None else self.makernote.get(0xB001)


# ------------------------------------------------------------------ TIFF walk (little-endian only: Sony writes II)
def _ifd(b: bytes, off: int) -> dict[int, tuple[int, int, bytes, int | None]]:
    n = struct.unpack_from("<H", b, off)[0]
    if not 0 < n <= _MAX_ENTRIES:
        raise ValueError(f"an IFD at byte {off} has {n} entries")
    out = {}
    for k in range(n):
        tag, typ, count, field = struct.unpack_from("<HHI4s", b, off + 2 + 12 * k)
        size = _SIZES.get(typ, 1) * count
        ptr = None
        if size <= 4:
            data = field[:size]
        else:
            ptr = struct.unpack("<I", field)[0]
            if ptr + size > len(b):
                raise ValueError(f"tag {tag:#06x} points outside the file")
            data = b[ptr:ptr + size]
        out[tag] = (typ, count, data, ptr)
    return out


def _ints(entry) -> tuple[int, ...]:
    typ, count, data, _ = entry
    fmt = {1: "B", 3: "H", 4: "I", 6: "b", 7: "B", 8: "h", 9: "i", 13: "I"}.get(typ)
    if fmt is None:
        raise ValueError(f"TIFF type {typ} is not an integer type")
    return struct.unpack(f"<{count}{fmt}", data)


def _text(entry) -> str:
    return entry[2].split(b"\x00")[0].decode("latin-1").strip()


def _ratio(entry) -> float | None:
    typ, _, data, _ = entry
    if typ not in (5, 10) or len(data) < 8:
        return None
    n, d = struct.unpack("<II" if typ == 5 else "<ii", data[:8])
    return None if d == 0 else n / d


def _get(ifd, tag, fn, default=None):
    return fn(ifd[tag]) if tag in ifd else default


def _makernote(b: bytes, exif: dict) -> dict[int, int] | None:
    entry = exif.get(0x927C)
    if entry is None or entry[3] is None:
        return None
    start = entry[3] + (12 if b[entry[3]:entry[3] + 4] == b"SONY" else 0)
    try:
        mn = _ifd(b, start)
    except (struct.error, ValueError, IndexError):
        return None
    out = {}
    for tag in MAKERNOTE_TAGS:
        if tag in mn and mn[tag][1] >= 1 and mn[tag][0] in (1, 3, 4, 7, 8, 9, 13):
            out[tag] = _ints(mn[tag])[0]
    return out


def parse_arw(data: bytes, name: str) -> ArwTags:
    """The tags of a TIFF-based Sony ARW; anything else is refused as not an ARW."""
    try:
        if data[:4] != b"II*\x00":
            raise ValueError("no little-endian TIFF header")
        i0 = _ifd(data, struct.unpack_from("<I", data, 4)[0])
        if 0x014A not in i0:
            raise ValueError("no raw SubIFD")
        sub_off = _ints(i0[0x014A])[0]
        sub = _ifd(data, sub_off)
        exif = _ifd(data, _ints(i0[0x8769])[0]) if 0x8769 in i0 else {}
        software = _get(i0, 0x0131, _text, "")
        fw = _FIRMWARE.search(software)
        cfa_codes = _get(sub, 0x828E, lambda e: bytes(e[2]))
        cfa_dim = _get(sub, 0x828D, _ints)
        cfa = ("RGGB" if cfa_codes == _CFA_RGGB and cfa_dim == (2, 2)
               else None if cfa_codes is None else f"codes {list(cfa_codes)} in {cfa_dim}")
        return ArwTags(
            make=_get(i0, 0x010F, _text, ""), model=_get(i0, 0x0110, _text, ""), software=software,
            firmware=(int(fw[1]), int(fw[2])) if fw else None, orientation=_get(i0, 0x0112, lambda e: _ints(e)[0]),
            dng=0xC612 in i0, subifd_offset=sub_off, width=_ints(sub[0x0100])[0], height=_ints(sub[0x0101])[0],
            bits_per_sample=_get(sub, 0x0102, lambda e: _ints(e)[0]),
            compression=_get(sub, 0x0103, lambda e: _ints(e)[0]),
            photometric=_get(sub, 0x0106, lambda e: _ints(e)[0]), cfa=cfa,
            sony_raw_file_type=_get(sub, 0x7000, lambda e: _ints(e)[0]),
            strip_offsets=_get(sub, 0x0111, _ints, ()), strip_byte_counts=_get(sub, 0x0117, _ints, ()),
            exposure_time_s=_get(exif, 0x829A, _ratio), f_number=_get(exif, 0x829D, _ratio),
            iso=_get(exif, 0x8827, lambda e: _ints(e)[0]), camera_time=_get(exif, 0x9003, _text, ""),
            focal_length_mm=_get(exif, 0x920A, _ratio), lens_model=_get(exif, 0xA434, _text, ""),
            makernote=_makernote(data, exif))
    except (struct.error, ValueError, IndexError, KeyError) as exc:
        raise ArwRefusedError(f"{name} is not a Sony ARW file that K-DIC can read ({exc}); K-DIC reads the a7 II's "
                              "own uncompressed ARW files") from exc


def looks_like_sony_raw(data: bytes) -> bool:
    """A TIFF whose IFD0 says Make SONY and points to a SubIFD: an ARW, whatever its file name."""
    try:
        if data[:4] != b"II*\x00":
            return False
        i0 = _ifd(data, struct.unpack_from("<I", data, 4)[0])
        return 0x014A in i0 and _get(i0, 0x010F, _text, "").upper() == EXPECTED_MAKE
    except (struct.error, ValueError, IndexError):
        return False


# ------------------------------------------------------------------ the conditions
def _bits_condition(name: str, t: ArwTags) -> Condition:
    ok = t.bits_per_sample == 14
    return Condition(name, ok, f"SubIFD BitsPerSample {t.bits_per_sample}",
                     "" if ok else f"it holds {t.bits_per_sample}-bit RAW (BitsPerSample {t.bits_per_sample}), "
                                   "which the a7 II writes in continuous drive, for Bulb exposures and under "
                                   "long-exposure noise reduction",
                     "" if ok else "Use Drive Mode Single Shooting, no Bulb and Long Exposure NR Off.")


def _lenr_problem(t: ArwTags) -> str:
    if t.makernote is None:
        return "its Sony maker note could not be read, so Long Exposure NR Off cannot be confirmed"
    if t.long_exposure_nr is None:
        return "its maker note has no Long Exposure NR setting (0x2008), so Off cannot be confirmed"
    return f"Long Exposure NR was on (maker note 0x2008 = {t.long_exposure_nr:#x})"


def check_conditions(t: ArwTags) -> tuple[Condition, ...]:
    """Each tag condition of the module docstring, in TAG_CONDITIONS order (problems without a final period)."""
    model_id = t.sony_model_id
    container = not t.dng and t.photometric == 32803
    body = (t.make.upper() == EXPECTED_MAKE and t.model == EXPECTED_MODEL
            and model_id in (None, SONY_MODEL_ID))
    firmware = t.firmware is not None and t.firmware >= MIN_FIRMWARE
    uncompressed = t.compression == 1 and t.sony_raw_file_type in (None, 0)
    lenr = t.long_exposure_nr == 0
    rggb = t.cfa == "RGGB"
    return (
        Condition("arw_container", container, f"TIFF ARW, raw SubIFD at byte {t.subifd_offset}, "
                  f"PhotometricInterpretation {t.photometric}, DNG {t.dng}",
                  "" if container else ("it is a DNG, not the camera's own ARW" if t.dng else
                                        "its raw SubIFD is not a colour-filter-array image"),
                  "" if container else "Open the ARW file the camera wrote."),
        Condition("body", body, f"Make {t.make!r}, Model {t.model!r}, SonyModelID {model_id}",
                  "" if body else f"it was not taken with a Sony a7 II ({EXPECTED_MODEL}): Make {t.make!r}, "
                                  f"Model {t.model!r}, SonyModelID {model_id}",
                  "" if body else "K-DIC Lab Release 1.0 reads RAW files of the lab's a7 II only."),
        Condition("firmware_2_00", firmware, f"Software {t.software!r}",
                  "" if firmware else f"its camera firmware ({t.software!r}) is older than 2.00, the first "
                                      "that writes uncompressed RAW",
                  "" if firmware else "Update the camera firmware and take the images again."),
        Condition("uncompressed", uncompressed, f"SubIFD Compression {t.compression}, SonyRawFileType "
                  f"{t.sony_raw_file_type}",
                  "" if uncompressed else f"its RAW File Type is Compressed (Compression {t.compression}, "
                                          f"SonyRawFileType {t.sony_raw_file_type}), and Sony's compressed RAW "
                                          "is lossy",
                  "" if uncompressed else "Set MENU > RAW File Type to Uncompressed and take the images again."),
        _bits_condition("single_shooting", t),
        Condition("long_exposure_nr_off", lenr, "maker note unreadable" if t.makernote is None
                  else f"maker note 0x2008 LongExposureNoiseReduction {t.long_exposure_nr}",
                  "" if lenr else _lenr_problem(t),
                  "" if lenr else "Set Long Exposure NR Off and take the images again."),
        _bits_condition("no_bulb", t),
        Condition("cfa_rggb", rggb, f"SubIFD CFAPattern {t.cfa}",
                  "" if rggb else f"its colour-filter layout is {t.cfa}, not the a7 II's RGGB",
                  "" if rggb else "K-DIC's superpixel rule needs the RGGB layout."),
    )


def _sequence_text(value: int | None) -> str:
    if value is None:
        return "no SequenceNumber tag (0xB04A)"
    meaning = {0: "Single", NOT_AVAILABLE: "n/a"}.get(value, f"shot {value}")
    return f"0xB04A SequenceNumber {value} ({meaning})"


def bracket_state(t: ArwTags) -> BracketState:
    """The drive state from maker note 0xB049 ReleaseMode (and 0xB04A SequenceNumber); "not checked" when the maker
    note is unreadable, the tag is absent or its value is n/a or not on ExifTool's Sony tag page."""
    if t.makernote is None:
        return BracketState("not checked", None, None, "the Sony maker note could not be read")
    mode, seq = t.makernote.get(0xB049), t.makernote.get(0xB04A)
    if mode is None:
        return BracketState("not checked", None, seq, f"the maker note has no ReleaseMode tag (0xB049); "
                                                      f"{_sequence_text(seq)}")
    if mode == NOT_AVAILABLE:
        mode_text = f"0xB049 ReleaseMode {mode} (n/a)"
    elif mode in RELEASE_MODES:
        mode_text = f"0xB049 ReleaseMode {mode} ({RELEASE_MODES[mode]})"
    else:
        mode_text = f"0xB049 ReleaseMode {mode} is not a documented value"
    state = ("bracketed" if mode in BRACKETING_MODES else "continuous" if mode == 2 else
             "not bracketed" if mode == 0 else "not checked")
    return BracketState(state, mode, seq, f"maker note {mode_text}; {_sequence_text(seq)}")


def refuse_unless_ok(conditions, name: str) -> None:
    """Raise ArwRefusedError naming the file and every failed condition, with what to do."""
    failed = [c for c in conditions if not c.passed]
    if failed:
        problems = "; ".join(dict.fromkeys(c.problem for c in failed if c.problem))
        remedies = " ".join(dict.fromkeys(c.remedy for c in failed if c.remedy))
        raise ArwRefusedError(f"{name} is refused for analysis: {problems}. {remedies}")
