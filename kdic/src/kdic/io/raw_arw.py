"""The a7 II's RAW (ARW) files as analysis images (lane RAW, D-64b; spec 002 FR-011; KR-005, KR-307; S7r).

Provenance: written from the a7 II study (§0, §3.1-§3.4, §4.2), KR-002, KR-004, KR-005 and KR-307 (specification
level). rawpy (MIT; LibRaw is LGPL, an optional extra under KR-151) is used through its public API only, on a file
object (KR-001); no RAW-decoder source was read.

Reading, in order; any failure refuses the file, naming it, with the reason and what to do:
1. a `PREVIEW_` file name is a live-view preview, never a measurement image (KR-307);
2. the per-file conditions of `kdic.io.arw_tags` (firmware, Uncompressed, Single Shooting, Long Exposure NR Off,
   no Bulb, the body, the container, RGGB);
3. rawpy decodes the raw colour-filter samples (`raw_image`; no demosaicing; the embedded JPEG preview is never
   touched), and the decode must equal the stored 16-bit samples of the SubIFD strip, read here independently;
4. the stored values must use all 14 bits: each share of (DN mod 4) over the photosites not flagged as possibly
   saturated lies in LOWBIT_SHARE_BAND (12-bit data under a 14-bit header give 1, 0, 0, 0).
The record also holds the maker note's drive state (`ArwMetadata.bracket`: 0xB049 ReleaseMode, 0xB04A SequenceNumber,
or "not checked"; `kdic.io.arw_tags`); one exposure written several times is refused per series (FR-009, lane RAWDUP).

The analysis image is one superpixel per 2 x 2 RGGB cell of LibRaw's visible area (4024 x 6024 photosites on the
a7 II; Sony's 6000 x 4000 image lies inside it): grey = (R + G + G + B) / 4 after the per-channel black level, the
one documented rule of FR-011 (KR-005's bin2x2). Green weighting: each photosite has weight 1/4, so green carries
1/2 because the cell holds two green photosites, and no channel gain is applied: a neutral flat field stays flat
(KR-005), OpteCAL's 1.5x green is not repeated (KR-004, KR-005), and with R and B weighted equally the value is
centred on the cell centre, the point the study's 2 x 2 superpixel scale and pitch refer to (11.93 um; §0 item
4, §3.1). The study verified that the camera does not resample RAW for distortion or shading on the green
photosites (§4.2); whether Chro. Aber. Comp. resamples red and blue is open (§10 item 14), so the reader records
maker note 0x2012 and notes when it is not Off. Lens distortion is not corrected (§4.2). Black-subtracted values
below zero are kept. Photosites at or above camera white - SATURATION_NEAR_FRACTION x (camera white - black) are
flagged possibly saturated, and so is their superpixel (`ArwImage.saturated`); a superpixel whose four photosites are
all flagged is clipped (`ArwImage.clipped`): its grey no longer carries the pattern, so it leaves the correlation
(D-166e), while a superpixel with only some photosites flagged (green clips first) keeps a grey that still varies and
stays in it with flag SATURATED. Reads are bit-identical: the same bytes give the same float64 array, because every
step is an exact integer operation or a division by 4.
"""
from __future__ import annotations

import dataclasses
import io
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

from kdic.io import arw_tags, heldout, near_white
from kdic.io.arw_tags import ArwRefusedError, ArwTags, BracketState, Condition
from kdic.io.images import FrameInfo, ImageReaderWarning, LoadedImage, UnsupportedImageError
from kdic.settings import ImageOp

SUPERPIXEL_RULE = "mean4"
SATURATION_NEAR_FRACTION = 0.02          # [prop] step_tolerances S7r.saturation_near_fraction (until SA2 measures)
LOWBIT_SHARE_BAND = (0.2, 0.3)           # [prop] step_tolerances S7r.lowbit_share_mod4_band
SENSOR_MM = (35.8, 23.9)                 # Sony's sensor size and 6000 x 4000 image (study §3.1)
IMAGE_PX = (6000, 4000)
PHOTOSITE_PITCH_UM = (SENSOR_MM[0] / IMAGE_PX[0] * 1000, SENSOR_MM[1] / IMAGE_PX[1] * 1000)
SUPERPIXEL_PITCH_UM = (2 * SENSOR_MM[0] / IMAGE_PX[0] * 1000, 2 * SENSOR_MM[1] / IMAGE_PX[1] * 1000)
PITCH_BASIS = ("[inferred] from Sony's 35.8 x 23.9 mm sensor and 6000 x 4000 image; Sony does not state the "
               "pitch (a7 II study §3.1)")
DATA_CONDITIONS = ("decoder_matches_stored_samples", "all_14_bits_used")
PREVIEW_PREFIX = "PREVIEW_"
_RGGB_PATTERN = ((0, 1), (3, 2))         # rawpy raw_pattern with colour_desc b"RGBG": R, G / G2, B


DRIVE_STATE_NOT_READ = BracketState("not checked", None, None, "the maker note's drive tags were not read for this "
                                    "record (0xB049 ReleaseMode, 0xB04A SequenceNumber)")


@dataclass(frozen=True)
class ArwMetadata:
    """What the ARW says and what the reader did, for the record and the report (values as stored)."""

    make: str
    model: str
    software: str
    firmware: str
    camera_time: str                     # EXIF DateTimeOriginal: 1 s, no UTC offset (study §3.3)
    exposure_time_s: float | None
    f_number: float | None
    iso: int | None
    focal_length_mm: float | None        # whole millimetres on the SEL2870 (study §4.3)
    lens_model: str
    orientation: int | None              # stored, not applied (KR-005)
    raw_size: tuple[int, int]            # (rows, columns) of the SubIFD raster
    visible_size: tuple[int, int]        # LibRaw's visible area, origin at row 0, column 0
    compression: int
    bits_per_sample: int
    sony_raw_file_type: int | None
    cfa: str
    black_level: tuple[int, ...]         # by cell position R, G, G, B
    camera_white_level: tuple[int, ...]  # by cell position R, G, G, B
    white_level: int
    saturation_threshold_dn: tuple[float, ...]
    saturated_photosites: int
    saturated_superpixels: int
    lowbit_shares: tuple[float, ...]     # shares of DN mod 4 = 0, 1, 2, 3
    makernote: tuple[tuple[str, int | None], ...]
    # the drive state of maker note 0xB049 / 0xB04A, or "not checked"; keyword-only with a default so that a record
    # built without the drive tags (a later step's helper) states them as not read, never guesses them
    bracket: BracketState = dataclasses.field(default=DRIVE_STATE_NOT_READ, kw_only=True)
    decoder: str
    superpixel_rule: str
    superpixel_pitch_um: tuple[float, float]     # (x, y)
    photosite_pitch_um: tuple[float, float]
    pitch_basis: str
    conditions: tuple[Condition, ...]
    notes: tuple[str, ...]

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class ArwFrameInfo(FrameInfo):
    """`full_scale` is the data's own top, (camera white - black) averaged over the cell (14848 DN on the lab's
    files): the black-subtracted grey of a fully clipped cell, so KR-084 counts a clip. The 14-bit container's
    2^14 - 1 is `arw.white_level`."""

    arw: ArwMetadata

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["arw"] = self.arw.to_dict()
        return d


@dataclass(frozen=True, eq=False)
class ArwImage(LoadedImage):
    """`data`: superpixel grey (float64); `native`: the visible mosaic (uint16); `saturated`: per superpixel, any
    photosite near white; `clipped`: per superpixel, all four near white (D-166e), or None when not known (an image
    built without it, such as a preprocessed frame: then only the grey at full scale counts as clipped)."""

    saturated: np.ndarray
    clipped: np.ndarray | None = None


class _Decoded(NamedTuple):
    raw_image: np.ndarray
    top: int
    left: int
    height: int
    width: int
    pattern: tuple
    color_desc: bytes
    black: tuple[int, ...]               # per colour index of `pattern`
    camera_white: tuple[int, ...] | None
    white_level: int
    decoder: str


# ------------------------------------------------------------------ pure steps (tested on synthetic arrays)
def _cells(mosaic: np.ndarray) -> np.ndarray:
    m = np.asarray(mosaic)
    if m.ndim != 2 or m.shape[0] % 2 or m.shape[1] % 2 or not m.size:
        raise ArwRefusedError(f"the colour-filter mosaic {m.shape} is not made of whole 2 x 2 cells "
                              "(rows and columns must be even)")
    return m


def superpixel_mean4(mosaic, pattern, black) -> np.ndarray:
    """(R + G + G + B) / 4 per 2 x 2 cell after the black level of each photosite's colour (float64)."""
    m, p = _cells(mosaic), np.asarray(pattern)
    c = [[m[r::2, k::2].astype(np.float64) - float(black[p[r, k]]) for k in (0, 1)] for r in (0, 1)]
    return ((c[0][0] + c[0][1]) + (c[1][0] + c[1][1])) / 4.0


def saturation_thresholds(camera_white, black) -> tuple[float, ...]:
    """Per colour index: camera white - SATURATION_NEAR_FRACTION x (camera white - black), in raw DN."""
    return tuple(w - SATURATION_NEAR_FRACTION * (w - b) for w, b in zip(camera_white, black))


def saturation_mask(mosaic, pattern, thresholds) -> np.ndarray:
    """Photosites at or above their colour's threshold (bool, mosaic shape)."""
    m, p = _cells(mosaic), np.asarray(pattern)
    out = np.zeros(m.shape, dtype=bool)
    for r in (0, 1):
        for k in (0, 1):
            out[r::2, k::2] = m[r::2, k::2] >= thresholds[p[r, k]]
    return out


def superpixel_any(mask: np.ndarray) -> np.ndarray:
    m = _cells(mask)
    return m[0::2, 0::2] | m[0::2, 1::2] | m[1::2, 0::2] | m[1::2, 1::2]


def superpixel_all(mask: np.ndarray) -> np.ndarray:
    """Per 2 x 2 cell: all four photosites flagged (a clipped superpixel, D-166e)."""
    m = _cells(mask)
    return m[0::2, 0::2] & m[0::2, 1::2] & m[1::2, 0::2] & m[1::2, 1::2]


def lowbit_shares(mosaic, exclude) -> tuple[float, float, float, float]:
    """Shares of DN mod 4 = 0, 1, 2, 3 over the photosites not excluded."""
    values = np.asarray(mosaic)[~np.asarray(exclude)]
    if not values.size:
        raise ArwRefusedError("no photosite below the saturation flag is left to check the low bits of the file")
    counts = np.bincount((values & 3).ravel(), minlength=4)
    return tuple(float(c) / values.size for c in counts)


def check_lowbits(shares, name: str) -> None:
    low, high = LOWBIT_SHARE_BAND
    if not all(low <= s <= high for s in shares):
        listing = ", ".join(f"{s:.4f}" for s in shares)
        raise ArwRefusedError(
            f"{name} is refused for analysis: its stored values do not use all 14 bits (shares of DN mod 4: "
            f"{listing}; an uncompressed 14-bit file gives about 0.25 each), so it may hold 12-bit or lossy data "
            "under a 14-bit header. Take the images again with RAW File Type Uncompressed, Single Shooting and "
            "Long Exposure NR Off.")


# ------------------------------------------------------------------ decoding
def _decode(data: bytes) -> _Decoded:
    import rawpy                          # optional extra (KR-151): absent means "not in this build"
    with rawpy.imread(io.BytesIO(data)) as r:
        s, cam = r.sizes, r.camera_white_level_per_channel
        version = ".".join(str(v) for v in rawpy.libraw_version)
        return _Decoded(np.array(r.raw_image, copy=True), int(s.top_margin), int(s.left_margin), int(s.height),
                        int(s.width), tuple(tuple(int(v) for v in row) for row in r.raw_pattern),
                        bytes(r.color_desc), tuple(int(v) for v in r.black_level_per_channel),
                        None if cam is None else tuple(int(v) for v in cam), int(r.white_level),
                        f"rawpy {rawpy.__version__} (LibRaw {version})")


def _stored(data: bytes, t: ArwTags, name: str) -> np.ndarray:
    size = t.width * t.height * 2
    if len(t.strip_offsets) != 1 or t.strip_byte_counts != (size,) or t.strip_offsets[0] + size > len(data):
        raise ArwRefusedError(f"{name} is refused for analysis: its raw data are not one strip of "
                              f"{t.height} x {t.width} 16-bit samples (strips {t.strip_byte_counts})")
    return np.frombuffer(data, dtype="<u2", count=t.width * t.height, offset=t.strip_offsets[0]).reshape(
        t.height, t.width)


def _decode_checked(data: bytes, t: ArwTags, name: str) -> tuple[_Decoded, Condition]:
    try:
        dec = _decode(data)
    except ImportError as exc:
        raise UnsupportedImageError(f"{name}: a7 II RAW input: not in this build (the optional rawpy package, "
                                    "LGPL LibRaw, is not installed)") from exc
    except Exception as exc:              # LibRaw's own errors: refuse, never pass a partial decode on
        raise UnsupportedImageError(f"{name}: LibRaw could not decode the raw data "
                                    f"({type(exc).__name__}: {exc})") from exc
    same = (dec.raw_image.shape == (t.height, t.width) and dec.raw_image.dtype == np.uint16
            and np.array_equal(dec.raw_image, _stored(data, t, name)))
    layout = (dec.pattern == _RGGB_PATTERN and dec.color_desc == b"RGBG" and (dec.top, dec.left) == (0, 0)
              and dec.camera_white is not None)
    if not (same and layout):
        raise ArwRefusedError(f"{name} is refused for analysis: {dec.decoder} disagrees with the stored samples "
                              f"or the RGGB layout (decode equals the stored samples: {same}; pattern "
                              f"{dec.pattern}, colours {dec.color_desc!r}, origin ({dec.top}, {dec.left}), camera "
                              f"white {dec.camera_white})")
    return dec, Condition("decoder_matches_stored_samples", True,
                          f"{dec.decoder} raw_image equals the stored 16-bit samples; pattern RGGB at the origin")


# ------------------------------------------------------------------ the reader
def is_arw(data: bytes, name: str) -> bool:
    """True for a .ARW name or for any TIFF that is a Sony raw file (so an ARW is never read as its preview)."""
    return Path(name).suffix.lower() == ".arw" or arw_tags.looks_like_sony_raw(data)


def read_arw(path) -> ArwImage:
    """One a7 II ARW as a superpixel analysis image, after the held-back check (D-64d)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"image not found: {p}")
    data = p.read_bytes()
    return read_arw_bytes(data, p)


def _by_position(values, pattern) -> tuple:
    return tuple(values[pattern[r][k]] for r in (0, 1) for k in (0, 1))


def _notes(t: ArwTags) -> tuple[str, ...]:
    notes = ["Lens distortion is not corrected: the a7 II leaves the RAW mosaic unresampled (SEL2870 -3.9 % to "
             "+6.3 % at the corner, a7 II study §4.2); a distortion calibration (PX1-03) is the remedy.",
             "The camera time is a 1 s calendar time with no UTC offset (a7 II study §3.3)."]
    ca = (t.makernote or {}).get(0x2012)
    if ca != 0:
        notes.append(f"Chro. Aber. Comp. is not Off in this file (maker note 0x2012 = {ca}); whether it resamples "
                     "the red and blue photosites in RAW is not verified (a7 II study §10 item 14), so the red and "
                     "blue quarters of each superpixel are unverified; the study sets it Off (§3.4).")
    return tuple(notes)


def _ops(dec: _Decoded, t: ArwTags, black: tuple) -> tuple[ImageOp, ...]:
    return (
        ImageOp.reader_conversion("arw_bayer_mosaic", (
            f"raw colour-filter samples of SubIFD 0 decoded by {dec.decoder} from a file object and checked equal "
            f"to the stored 16-bit samples; LibRaw's visible area {dec.height} x {dec.width} (rows x columns) at "
            f"row 0, column 0 of the {t.height} x {t.width} raster; no demosaicing; the embedded JPEG preview is "
            f"not used; EXIF orientation {t.orientation} not applied")),
        ImageOp.reader_conversion("black_level_subtracted", (
            "black level per photosite R {}, G {}, G {}, B {} DN from the file's metadata subtracted; values below "
            "black kept, not clipped".format(*black))),
        ImageOp.reader_conversion("bayer_superpixel_mean4", (
            "each 2 x 2 RGGB cell becomes one value (R + G + G + B) / 4: equal weight per photosite, so green "
            "carries half by count; no channel gains (no white balance); superpixel (row i, column j) is centred "
            "at photosite (x, y) = (2j + 0.5, 2i + 0.5); pitch {:.3f} x {:.3f} um {}".format(
                *SUPERPIXEL_PITCH_UM, PITCH_BASIS))),
    )


def read_arw_bytes(data: bytes, path, *, sha256: str | None = None) -> ArwImage:
    """The reader on the file's bytes (as read once by the caller); `path` names the file in records.

    The held-back check (D-64d) always runs on the bytes here; a given `sha256` must equal theirs."""
    p = Path(path)
    own = heldout.refuse_heldout(data, p.name)
    if sha256 is not None and sha256.lower() != own:
        raise ValueError(f"{p.name}: the given sha256 {sha256} is not that of the bytes ({own})")
    if p.name.upper().startswith(PREVIEW_PREFIX):
        raise ArwRefusedError(f"{p.name} is refused for analysis: a {PREVIEW_PREFIX} file is a live-view preview "
                              "frame, never a measurement image (preview firewall, KR-307)")
    t = arw_tags.parse_arw(data, p.name)
    conditions = arw_tags.check_conditions(t)
    arw_tags.refuse_unless_ok(conditions, p.name)
    dec, decoded = _decode_checked(data, t, p.name)
    visible = dec.raw_image[:dec.height, :dec.width]
    thresholds = saturation_thresholds(dec.camera_white, dec.black)
    flagged = saturation_mask(visible, dec.pattern, thresholds)
    shares = lowbit_shares(visible, flagged)
    check_lowbits(shares, p.name)
    grey = superpixel_mean4(visible, dec.pattern, dec.black)
    saturated = superpixel_any(flagged)
    black = _by_position(dec.black, dec.pattern)
    white = _by_position(dec.camera_white, dec.pattern)
    lowbits = Condition("all_14_bits_used", True, "shares of DN mod 4: " + ", ".join(f"{s:.4f}" for s in shares))
    meta = ArwMetadata(
        make=t.make, model=t.model, software=t.software, firmware=t.firmware_text, camera_time=t.camera_time,
        exposure_time_s=t.exposure_time_s, f_number=t.f_number, iso=t.iso, focal_length_mm=t.focal_length_mm,
        lens_model=t.lens_model, orientation=t.orientation, raw_size=(t.height, t.width),
        visible_size=(dec.height, dec.width), compression=t.compression, bits_per_sample=t.bits_per_sample,
        sony_raw_file_type=t.sony_raw_file_type, cfa=t.cfa, black_level=black,
        camera_white_level=white, white_level=dec.white_level,
        saturation_threshold_dn=_by_position(thresholds, dec.pattern), saturated_photosites=int(flagged.sum()),
        saturated_superpixels=int(saturated.sum()), lowbit_shares=shares,
        makernote=tuple((label, (t.makernote or {}).get(tag)) for tag, label in arw_tags.MAKERNOTE_TAGS.items()),
        bracket=arw_tags.bracket_state(t),
        decoder=dec.decoder, superpixel_rule=SUPERPIXEL_RULE, superpixel_pitch_um=SUPERPIXEL_PITCH_UM,
        photosite_pitch_um=PHOTOSITE_PITCH_UM, pitch_basis=PITCH_BASIS,
        conditions=conditions + (decoded, lowbits), notes=_notes(t))
    info = ArwFrameInfo(
        path=str(p), name=p.name, sha256=own, format="arw",
        reader=dec.decoder, compression="uncompressed", photometric="cfa_rggb",
        shape=(int(grey.shape[0]), int(grey.shape[1])), samples_per_pixel=1, dtype="uint16",
        bits_per_sample=t.bits_per_sample, value_bits=int(visible.max()).bit_length(),
        value_min=float(visible.min()), value_max=float(visible.max()),
        full_scale=sum(w - b for w, b in zip(white, black)) / 4.0,
        n_pages=1, page=0, colormap_sha256=None, colormap_identity_grey=None, conversions=_ops(dec, t, black),
        arw=meta)
    if meta.saturated_superpixels:
        warnings.warn(near_white.sentence(p.name, meta.saturated_superpixels, saturated.size, min(thresholds)),
                      ImageReaderWarning, stacklevel=2)
    return ArwImage(_frozen(grey), _frozen(visible), info, _frozen(saturated), _frozen(superpixel_all(flagged)))


def _frozen(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    a.setflags(write=False)
    return a
