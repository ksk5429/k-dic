"""Unicode-safe, bit-exact image input: depth, hash and every reader conversion recorded
(KR-001-004; ARCH 3 `io/images.py`; REG OI-7).

Provenance: written from KR-001-004, ARCH 3 and REG OI-7 (specification level), with tifffile and OpenCV as
the decoders; no third-party DIC code.

- Files are read as bytes through Python's wide-character file API and decoded from memory: tifffile for TIFF
  (uncompressed, PackBits, deflate; a palette TIFF returns its stored indices), OpenCV `imdecode` for the TIFF
  compressions tifffile cannot decode without imagecodecs (LZW, REG OI-7) and for PNG, BMP, JPEG and the other
  OpenCV formats. No narrow-string path reaches a C library (KR-001), and no cv2 function gets a file path:
  cv2.imdecode decodes the bytes, cv2.imencode's buffer is written by Python (plan S9g C7; imagecodecs is not in
  the lock). The decoder that ran is recorded; an OpenCV decode whose shape or dtype differs from the TIFF tags
  is refused, never accepted converted; so is a file OpenCV would convert at the same shape (an LZW TIFF that is
  MinIsWhite or has an Orientation other than 1, an indexed PNG), with a fix line.
- Values are the stored integers (or floats) as float64, never stretched, gamma-corrected or rescaled
  (KR-002); 12-bit data stored in uint16 stay 0-4095. Each frame records its dtype, bits per sample (the
  container), the bit length of its largest value and the sha256 of the file (`kdic.io.runstore.sha256_file`).
- A series that mixes bit depths is refused, naming every file, unless the caller confirms it (KR-002).
- A series in which two frames have equal raw samples is refused, naming the files (spec 002 FR-009's duplicate
  rule; lead ruling 32 (c)): an ARW is compared by the decoded raw mosaic the reader uses, another image by its
  decoded pixels (sample type, shape and values), whatever the files' metadata, layout or format
  (`kdic.io.equal_samples`; `kdic.metrology.floors.static_floor` refuses its static images by the same rule).
- Images of a pair or series must have one size; an explicit crop (x0, y0, width, height), applied to every
  image and recorded as an `ImageOp`, is the only remedy; nothing is padded or resampled (KR-003).
- Colour becomes grey with documented weights (KR-004): "luma" (ITU-R BT.601: 0.299 R + 0.587 G + 0.114 B,
  the default), "green" (G) or "equal" ((R + G + B) / 3). An alpha channel is dropped. Both are recorded.
- Every reader conversion (colour to grey, alpha dropped, palette indices, min-is-white kept raw) is an
  `ImageOp` that `with_image_filtering` adds to `AnalysisSettings.image_filtering` (GPG Table 6.2 row A2).
"""
from __future__ import annotations

import dataclasses
import hashlib
import io
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import tifffile

from kdic.io import heldout
from kdic.io.runstore import sha256_file
from kdic.settings import AnalysisSettings, ImageOp

COLOUR_WEIGHTS = {"luma": (0.299, 0.587, 0.114), "green": (0.0, 1.0, 0.0), "equal": (1 / 3, 1 / 3, 1 / 3)}
_MAGIC = ((b"II*\x00", "tiff"), (b"MM\x00*", "tiff"), (b"II+\x00", "tiff"), (b"MM\x00+", "tiff"),
          (b"\x89PNG\r\n\x1a\n", "png"), (b"\xff\xd8\xff", "jpeg"), (b"BM", "bmp"))
_TIFF_ERRORS = (ValueError, KeyError, NotImplementedError, RuntimeError)


class ImageSizeError(ValueError):
    """Images of one pair or series differ in size and no explicit crop was given (KR-003)."""


class MixedBitDepthError(ValueError):
    """A series mixes bit depths and the caller did not confirm it (KR-002)."""


class UnsupportedImageError(ValueError):
    """The file is not an image K-DIC can read exactly."""


class EqualSamplesError(ValueError):
    """Frames of one series hold equal raw samples: one image more than once (spec 002 FR-009's duplicate rule)."""


class ImageReaderWarning(UserWarning):
    """A reader fact the user should see (for example a palette that is not the identity grey map)."""


@dataclass(frozen=True)
class FrameInfo:
    """Per-frame metadata for provenance (KR-002, KR-113)."""

    path: str
    name: str
    sha256: str
    format: str
    reader: str                     # "tifffile" or "opencv"
    compression: str
    photometric: str
    shape: tuple[int, int]          # (rows, columns) of the grey data
    samples_per_pixel: int
    dtype: str                      # stored sample type
    bits_per_sample: int            # container bits
    value_bits: int                 # bit length of the largest stored value (0 for float data)
    value_min: float
    value_max: float
    full_scale: float | None        # 2^bits - 1 for integer data, None for float data
    n_pages: int
    page: int
    colormap_sha256: str | None
    colormap_identity_grey: bool | None
    conversions: tuple[ImageOp, ...]

    @property
    def depth(self) -> str:
        return f"{self.dtype}, {self.bits_per_sample} bit"

    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        d["shape"] = list(self.shape)
        d["conversions"] = [op.describe() for op in self.conversions]
        return d


@dataclass(frozen=True, eq=False)
class LoadedImage:
    data: np.ndarray                # float64 grey, read-only
    native: np.ndarray              # the decoded samples (2-D, or rows x columns x channels), read-only
    info: FrameInfo


def _union(ops: Iterable[ImageOp]) -> tuple[ImageOp, ...]:
    return tuple(dict.fromkeys(ops))


@dataclass(frozen=True, eq=False)
class ImageSeries:
    images: tuple[LoadedImage, ...]
    mixed_depth_confirmed: bool = False

    @property
    def infos(self) -> tuple[FrameInfo, ...]:
        return tuple(i.info for i in self.images)

    @property
    def image_filtering(self) -> tuple[ImageOp, ...]:
        return _union(op for i in self.images for op in i.info.conversions)

    def to_dict(self) -> dict:
        return {"frames": [i.to_dict() for i in self.infos], "mixed_depth_confirmed": self.mixed_depth_confirmed}


@dataclass(frozen=True, eq=False)
class CheckedImages:
    """Arrays of equal size, ready for correlation, with the crop (if any) that made them so (KR-003)."""

    arrays: tuple[np.ndarray, ...]
    infos: tuple[FrameInfo, ...]
    crop: ImageOp | None

    @property
    def image_filtering(self) -> tuple[ImageOp, ...]:
        ops = [op for info in self.infos for op in info.conversions]
        return _union(ops + ([self.crop] if self.crop is not None else []))

    def to_dict(self) -> dict:
        return {"frames": [i.to_dict() for i in self.infos],
                "crop": None if self.crop is None else dict(self.crop.params),
                "image_filtering": [op.describe() for op in self.image_filtering]}


# ------------------------------------------------------------------ decoding
def _frozen(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    a.setflags(write=False)
    return a


def _opencv(raw: bytes, name: str) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise UnsupportedImageError(f"{name}: not an image format K-DIC can read (OpenCV could not decode it)")
    if arr.ndim == 3 and arr.shape[2] in (3, 4):          # OpenCV order BGR(A) -> RGB(A)
        arr = arr[..., [2, 1, 0, 3][:arr.shape[2]]]
    return arr


def _palette_op(cmap: np.ndarray, name: str) -> tuple[ImageOp, str, bool]:
    cmap = np.ascontiguousarray(cmap)
    sha = hashlib.sha256(cmap.tobytes()).hexdigest()
    idx = np.arange(cmap.shape[-1], dtype=np.int64)
    grey = cmap.ndim == 2 and cmap.shape[0] == 3 and bool(np.all(cmap == cmap[0]))
    identity = grey and any(np.array_equal(cmap[0].astype(np.int64), idx * k) for k in (1, 256, 257))
    if not identity:
        warnings.warn(f"{name}: the TIFF colormap is not the identity grey map; K-DIC uses the stored palette "
                      f"indices as grey levels (colormap sha256 {sha})", ImageReaderWarning, stacklevel=4)
    op = ImageOp.reader_conversion("palette_indices", "stored palette indices used as grey levels; colormap not "
                                   f"applied (identity grey: {identity}; colormap sha256 {sha})")
    return op, sha, identity


def _decode_tiff(raw: bytes, page: int, name: str) -> tuple[np.ndarray, dict]:
    with tifffile.TiffFile(io.BytesIO(raw)) as tf:
        n_pages = len(tf.pages)
        if isinstance(page, bool) or not isinstance(page, int) or not 0 <= page < n_pages:
            raise ValueError(f"{name}: page {page!r} is not in 0..{n_pages - 1}")
        pg = tf.pages[page]
        meta = {"format": "tiff", "compression": pg.compression.name.lower(),
                "photometric": pg.photometric.name.lower(), "bits_per_sample": int(pg.bitspersample),
                "n_pages": n_pages, "page": page, "colormap": pg.colormap, "conversions": []}
        separate = pg.planarconfig == tifffile.PLANARCONFIG.SEPARATE and pg.samplesperpixel > 1
        shape = tuple(pg.shape)
        expected = (shape[1:] + shape[:1] if separate else shape, np.dtype(pg.dtype))
        try:
            arr, meta["reader"] = pg.asarray(), "tifffile"
            if separate:                                   # (samples, rows, columns) -> rows x columns x samples
                arr = np.moveaxis(arr, 0, -1)
        except _TIFF_ERRORS as exc:
            if "imagecodecs" not in str(exc):
                raise UnsupportedImageError(f"{name}: {exc}") from exc
            arr, orientation = None, pg.tags[274].value if 274 in pg.tags else 1   # only OpenCV applies it
    if arr is None:
        if meta["photometric"] == "palette" or page != 0:
            raise UnsupportedImageError(f"{name}: a {meta['compression']} TIFF that is a palette image or a later "
                                        "page needs imagecodecs; OpenCV would convert it")
        integer = isinstance(orientation, int) and not isinstance(orientation, bool)
        trap = ("MinIsWhite: OpenCV would invert its grey levels" if meta["photometric"] == "miniswhite" else
                f"Orientation {orientation!r} that is not an integer" if not integer else
                f"Orientation {int(orientation)}: OpenCV would turn or mirror the stored raster" if orientation != 1
                else "")
        if trap:                                           # AUD2 IO-2, IO-3 (ruling 79 (c)): tifffile keeps both raw
            raise UnsupportedImageError(f"{name}: a {meta['compression']} TIFF with {trap}; fix: save it as an "
                                        "uncompressed or deflate TIFF (read as stored)")
        arr, meta["reader"] = _opencv(raw, name), "opencv"
        if (tuple(arr.shape), arr.dtype) != expected:
            raise UnsupportedImageError(f"{name}: OpenCV decoded {arr.shape} {arr.dtype}, the TIFF tags say "
                                        f"{expected[0]} {expected[1]}; a converted read is refused")
    if meta["photometric"] == "palette":
        op, meta["colormap_sha256"], meta["identity"] = _palette_op(meta["colormap"], name)
        meta["conversions"].append(op)
    elif meta["photometric"] == "miniswhite":
        meta["conversions"].append(ImageOp.reader_conversion("photometric_miniswhite",
                                                             "stored values used as grey levels; not inverted"))
    return arr, meta


def _decode_other(raw: bytes, fmt: str, name: str) -> tuple[np.ndarray, dict]:
    if fmt == "png" and raw[12:16] == b"IHDR" and raw[25:26] == b"\x03":    # colour type 3 (AUD2 IO-4)
        raise UnsupportedImageError(f"{name}: an indexed (palette) PNG; OpenCV would apply its palette and give "
                                    "colour; fix: save it as a greyscale PNG or a palette TIFF (read as indices)")
    arr = _opencv(raw, name)
    photometric = "minisblack" if arr.ndim == 2 else {2: "grey+alpha", 3: "rgb", 4: "rgba"}.get(arr.shape[2], "?")
    return arr, {"format": fmt, "compression": fmt, "photometric": photometric,
                 "bits_per_sample": int(arr.dtype.itemsize * 8), "n_pages": 1, "page": 0, "reader": "opencv",
                 "conversions": []}


def _to_grey(native: np.ndarray, colour: str, name: str) -> tuple[np.ndarray, list[ImageOp]]:
    if native.ndim == 2:
        return native.astype(np.float64), []
    c = native.shape[2]
    if native.ndim != 3 or c not in (2, 3, 4):
        raise UnsupportedImageError(f"{name}: {native.shape} samples are neither grey nor RGB(A)")
    ops = []
    if c == 2:
        grey = native[..., 0].astype(np.float64)
    else:
        rgb = native[..., :3].astype(np.float64)
        wr, wg, wb = COLOUR_WEIGHTS[colour]
        if colour == "equal":
            grey = (rgb[..., 0] + rgb[..., 1] + rgb[..., 2]) / 3.0
        else:
            grey = wr * rgb[..., 0] + wg * rgb[..., 1] + wb * rgb[..., 2]
        ops.append(ImageOp.reader_conversion(
            "colour_to_grey", f"{colour} weights R {wr!r}, G {wg!r}, B {wb!r} on {c}-channel input (KR-004)"))
    if c in (2, 4):
        ops.append(ImageOp.reader_conversion("alpha_dropped", f"alpha channel of {c}-channel input dropped"))
    return grey, ops


def read_image(path, *, colour: str = "luma", page: int = 0) -> LoadedImage:
    """One image at its native values (float64 grey plus the decoded samples) with its FrameInfo."""
    if colour not in COLOUR_WEIGHTS:
        raise ValueError(f"colour must be one of {tuple(COLOUR_WEIGHTS)}, got {colour!r}")
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"image not found: {p}")
    raw = p.read_bytes()
    sha = heldout.refuse_heldout(raw, p.name)        # D-64d: held-back test images refused before any decoder
    from kdic.io import raw_arw                      # D-64b; imported here because raw_arw imports this module
    if raw_arw.is_arw(raw, p.name):                  # an ARW is read as RAW, never as its embedded JPEG preview
        return raw_arw.read_arw_bytes(raw, p, sha256=sha)
    fmt = next((f for magic, f in _MAGIC if raw.startswith(magic)), "other")
    native, meta = _decode_tiff(raw, page, p.name) if fmt == "tiff" else _decode_other(raw, fmt, p.name)
    grey, ops = _to_grey(native, colour, p.name)
    integer = np.issubdtype(native.dtype, np.integer)
    bits = meta["bits_per_sample"]
    info = FrameInfo(
        path=str(p), name=p.name, sha256=sha256_file(p), format=meta["format"], reader=meta["reader"],
        compression=meta["compression"], photometric=meta["photometric"], shape=tuple(int(s) for s in grey.shape),
        samples_per_pixel=1 if native.ndim == 2 else int(native.shape[2]), dtype=native.dtype.name,
        bits_per_sample=bits, value_bits=int(native.max()).bit_length() if integer else 0,
        value_min=float(native.min()), value_max=float(native.max()),
        full_scale=float(2 ** bits - 1) if integer else None, n_pages=meta["n_pages"], page=meta["page"],
        colormap_sha256=meta.get("colormap_sha256"), colormap_identity_grey=meta.get("identity"),
        conversions=tuple(meta["conversions"]) + tuple(ops))
    return LoadedImage(_frozen(grey), _frozen(native), info)


def read_series(paths: Sequence, *, colour: str = "luma", allow_mixed_depth: bool = False) -> ImageSeries:
    """Frames in order (frame 0 = reference); a mix of bit depths is refused unless confirmed (KR-002)."""
    images = tuple(read_image(p, colour=colour) for p in paths)
    if not images:
        raise ValueError("a series needs at least one image")
    groups: dict[str, list[str]] = {}
    for i in images:
        groups.setdefault(i.info.depth, []).append(i.info.name)
    mixed = len(groups) > 1
    if mixed and not allow_mixed_depth:
        listing = "; ".join(f"{depth}: {', '.join(names)}" for depth, names in groups.items())
        raise MixedBitDepthError(f"the series mixes bit depths ({listing}); K-DIC never rescales intensities "
                                 "(KR-002); pass allow_mixed_depth=True to confirm the mix")
    from kdic.io.equal_samples import refuse_equal_samples   # imported here: equal_samples imports this module
    refuse_equal_samples(images)                              # FR-009: equal raw samples (lead ruling 32 (c))
    return ImageSeries(images, mixed_depth_confirmed=mixed)


DATA_BITS = (10, 12, 14)    # the sensor depths a 16-bit container commonly holds (T9-NOISE, TRAIN9 G13) [prop]


def data_full_scale(infos: Iterable[FrameInfo]) -> float | None:
    """The full scale the data show (unit T9-NOISE, TRAIN9 G13): for integer frames in a 16-bit container that are
    not RAW, the smallest 2^b - 1 (b in DATA_BITS) at or above the series' largest stored value; None otherwise (an
    8-bit or other container, a RAW's own white level, float data, a larger value, no frame), where the container's
    full scale stands. A pure rule: the reader's FrameInfo.full_scale is unchanged (KR-002), and only the robust
    preflight reads this."""
    infos = list(infos)
    if not infos or any(i.full_scale is None or i.format == "arw" or i.bits_per_sample != 16 for i in infos):
        return None
    top = max(i.value_max for i in infos)
    return next((float(2 ** b - 1) for b in DATA_BITS if top <= 2 ** b - 1), None)


def check_geometry(images: Sequence[LoadedImage], crop: tuple[int, int, int, int] | None = None) -> CheckedImages:
    """Equal sizes, or the explicit crop (x0, y0, width, height) applied to every image (KR-003)."""
    images = tuple(images)
    if not images:
        raise ValueError("no images to check")
    infos = tuple(i.info for i in images)
    if crop is None:
        ref = infos[0]
        for info in infos[1:]:
            if info.shape != ref.shape:
                raise ImageSizeError(
                    f"image size mismatch: {ref.name} is {ref.shape[0]} x {ref.shape[1]} (rows x columns), "
                    f"{info.name} is {info.shape[0]} x {info.shape[1]}; K-DIC never pads or resamples (KR-003); "
                    "pass an explicit crop=(x0, y0, width, height)")
        return CheckedImages(tuple(i.data for i in images), infos, None)
    op = ImageOp.crop(*crop)
    x0, y0, w, h = (dict(op.params)[k] for k in ("x0", "y0", "width", "height"))
    for info in infos:
        if x0 + w > info.shape[1] or y0 + h > info.shape[0]:
            raise ValueError(f"crop (x0, y0, width, height) = {tuple(crop)} lies outside {info.name} "
                             f"({info.shape[0]} x {info.shape[1]})")
    return CheckedImages(tuple(_frozen(i.data[y0:y0 + h, x0:x0 + w]) for i in images), infos, op)


def prepare_pair(reference: LoadedImage, current: LoadedImage,
                 crop: tuple[int, int, int, int] | None = None) -> CheckedImages:
    """`check_geometry` for one reference-current pair."""
    return check_geometry((reference, current), crop)


def with_image_filtering(settings: AnalysisSettings, ops: Iterable[ImageOp]) -> AnalysisSettings:
    """A new settings object whose image filtering also lists `ops` (reader conversions, crop) in processing
    order: before the Gaussian pre-filter ops, which run after reading. The input settings are unchanged."""
    existing = tuple(settings.image_filtering)
    new = tuple(op for op in _union(ops) if op not in existing)
    if not new:
        return settings
    head = tuple(op for op in existing if op.kind != "gaussian")
    tail = tuple(op for op in existing if op.kind == "gaussian")
    return dataclasses.replace(settings, image_filtering=head + new + tail)


# ------------------------------------------------------------------ writers (KR-001 round trips)
def write_tiff(path, array) -> None:
    """Uncompressed single-page TIFF of the array as is (tifffile; Python file API)."""
    tifffile.imwrite(Path(path), np.asarray(array))


def write_png(path, array) -> None:
    """PNG through OpenCV's in-memory encoder (colour arrays in OpenCV order, BGR or BGRA)."""
    ok, buf = cv2.imencode(".png", np.asarray(array))
    if not ok:
        raise ValueError(f"OpenCV could not encode {np.asarray(array).dtype} {np.shape(array)} as PNG")
    Path(path).write_bytes(buf.tobytes())
