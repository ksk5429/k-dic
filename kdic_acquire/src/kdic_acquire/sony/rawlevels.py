"""The colour-filter mosaic of an a7 II ARW and its levels, for the exposure check at capture (X2-GLARE).

The stored samples are read straight from the file's raster strip (uncompressed 16-bit samples, the form
``sony.arw.check`` requires); nothing is decoded and no RAW library is used (kdic_acquire depends on numpy only).

The file does not state its black and white levels in a tag this reader can read, so they are the body's, kept
here by model: the values LibRaw reports for the lab's files (black 512 and camera white 15360 on every channel,
visible width 6024 of the 6048 stored columns; read with rawpy 0.27.1 on the 11 Nov 2026 records, and compared
again by a data test). They are the levels the analysis reader works with, so the check flags what the analysis
will flag. A model that is not in the table is not checked; its levels are never guessed.
"""
from __future__ import annotations

import dataclasses
import struct
from dataclasses import dataclass

import numpy as np

from . import arw

RGGB = (0, 1, 1, 2)  # CFAPattern2 of the raster SubIFD: red, green / green, blue


@dataclass(frozen=True)
class RawLayout:
    model: str
    raster: tuple[int, int]   # stored columns, rows
    visible: tuple[int, int]  # the columns and rows that hold the image (from the raster's origin)
    black: int
    white: int
    basis: str


A7II = RawLayout("ILCE-7M2", arw.FULL_RASTER, (6024, 4024), 512, 15360,
                 "the body's levels as LibRaw reports them for the lab's files (black 512, camera white 15360)")
LAYOUTS = {A7II.model: A7II}


class NotReadable(ValueError):
    """The file cannot be read for the exposure check; the text says why in plain words."""


def _raster_ifd(data: bytes) -> tuple[dict, dict, str]:
    if data[:2] not in (b"II", b"MM"):
        raise NotReadable("the file is not a TIFF/ARW container")
    bo = "<" if data[:2] == b"II" else ">"
    try:
        ifd0 = arw._ifd(data, struct.unpack_from(bo + "I", data, 4)[0], bo)
        subs = ifd0.get(0x014A, [])
        rasters = [arw._ifd(data, s, bo) for s in ([subs] if isinstance(subs, int) else list(subs))]
    except (struct.error, ValueError) as exc:
        raise NotReadable(f"the TIFF structure could not be read ({exc})") from None
    if not rasters:
        raise NotReadable("the file has no raster SubIFD")
    return ifd0, max(rasters, key=lambda t: (t.get(0x0100) or 0) * (t.get(0x0101) or 0)), bo


def _cfa(data: bytes, bo: str) -> tuple[int, ...] | None:
    """CFAPattern2 (0x828E, four bytes kept inside the entry) of the largest raster SubIFD, or None."""
    ifd0_off = struct.unpack_from(bo + "I", data, 4)[0]
    for i in range(struct.unpack_from(bo + "H", data, ifd0_off)[0]):
        tag, _typ, cnt, val = struct.unpack_from(bo + "HHII", data, ifd0_off + 2 + 12 * i)
        if tag == 0x014A and cnt == 1:
            n = struct.unpack_from(bo + "H", data, val)[0]
            for k in range(n):
                entry = val + 2 + 12 * k
                t, typ, c = struct.unpack_from(bo + "HHI", data, entry)
                if t == 0x828E and typ == 1 and c == 4:
                    return tuple(data[entry + 8:entry + 12])
    return None


def read_mosaic(data: bytes, raster: tuple[int, int] | None = None) -> tuple[np.ndarray, RawLayout]:
    """The visible mosaic (uint16, rows x columns, a view of ``data``) and the body's layout. NotReadable when the
    file is not an uncompressed 14-bit RGGB raster of a known model in one strip. ``raster``: the raster the camera
    object states when it is not the body's full one (a small raster of a fake transport); it is then all visible."""
    ifd0, r, bo = _raster_ifd(data)
    model = ifd0.get(0x0110)
    layout = LAYOUTS.get(model)
    if layout is None:
        raise NotReadable(f"the black and white levels of the camera model {model!r} are not known to this check")
    if raster is not None and tuple(raster) != tuple(layout.raster):
        layout = dataclasses.replace(layout, raster=tuple(raster), visible=tuple(raster))
    width, height = r.get(0x0100), r.get(0x0101)
    if r.get(0x0103) != 1 or r.get(0x0102) != 14:
        raise NotReadable(f"the raster is not uncompressed 14-bit (Compression {r.get(0x0103)}, "
                          f"{r.get(0x0102)} bits)")
    if (width, height) != tuple(layout.raster):
        raise NotReadable(f"the raster is {width} x {height}, not the {layout.model}'s {layout.raster[0]} x "
                          f"{layout.raster[1]}")
    try:
        cfa = _cfa(data, bo)
    except struct.error:
        cfa = None
    if cfa != RGGB:
        raise NotReadable(f"the colour-filter pattern is {cfa}, not RGGB {RGGB}")
    off, cnt = r.get(0x0111), r.get(0x0117)
    if not isinstance(off, int) or cnt != width * height * 2 or off + cnt > len(data):
        raise NotReadable("the raster is not one whole strip of 16-bit samples inside the file")
    stored = np.frombuffer(data, dtype=bo + "u2", count=width * height, offset=off).reshape(height, width)
    return stored[:layout.visible[1], :layout.visible[0]], layout
