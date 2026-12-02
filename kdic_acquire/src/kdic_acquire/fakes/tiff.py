"""A minimal baseline TIFF writer and header reader: 16-bit grayscale, uncompressed, one strip, little-endian.

Enough for the fake camera's images (the analysis reader ``kdic.io.images.read_image`` takes TIFF) and for the
fake's per-file check. Not a general TIFF library.
"""
from __future__ import annotations

import struct

import numpy as np

_SHORT, _LONG = 3, 4
TAG_NAMES = {256: "width", 257: "height", 258: "bits_per_sample", 259: "compression", 262: "photometric",
             277: "samples_per_pixel"}


def encode_uint16(arr: np.ndarray, *, compression: int = 1) -> bytes:
    """Encode a 2-D uint16 array. ``compression`` other than 1 only labels the file (a fault for tests)."""
    a = np.ascontiguousarray(arr, dtype="<u2")
    if a.ndim != 2:
        raise ValueError("a 2-D grayscale array is required")
    h, w = a.shape
    data = a.tobytes()
    ifd_offset = 8 + len(data) + (len(data) % 2)
    entries = [(256, _LONG, w), (257, _LONG, h), (258, _SHORT, 16), (259, _SHORT, compression), (262, _SHORT, 1),
               (273, _LONG, 8), (277, _SHORT, 1), (278, _LONG, h), (279, _LONG, len(data)), (284, _SHORT, 1),
               (339, _SHORT, 1)]
    ifd = struct.pack("<H", len(entries))
    for tag, typ, value in entries:
        packed = struct.pack("<HI", value, 0)[:4] if typ == _SHORT else struct.pack("<I", value)
        ifd += struct.pack("<HHI", tag, typ, 1) + packed
    ifd += struct.pack("<I", 0)
    pad = b"\x00" * (len(data) % 2)
    return b"II" + struct.pack("<HI", 42, ifd_offset) + data + pad + ifd


def decode_uint16(data: bytes) -> np.ndarray | None:
    """The image of a 16-bit grayscale, uncompressed, one-strip, little-endian TIFF (what ``encode_uint16`` writes)
    as a (height, width) uint16 view of ``data``; None for anything else (the exposure check, X2-GLARE)."""
    if len(data) < 8 or data[:4] != b"II*\x00":
        return None
    try:
        (offset,) = struct.unpack_from("<I", data, 4)
        (n,) = struct.unpack_from("<H", data, offset)
        tags = {}
        for i in range(n):
            tag, typ, count = struct.unpack_from("<HHI", data, offset + 2 + 12 * i)
            if count == 1 and typ in (_SHORT, _LONG):
                (tags[tag],) = struct.unpack_from("<H" if typ == _SHORT else "<I", data, offset + 2 + 12 * i + 8)
    except struct.error:
        return None
    w, h, strip, size = (tags.get(t) for t in (256, 257, 273, 279))
    if (tags.get(258), tags.get(259), tags.get(262), tags.get(277)) != (16, 1, 1, 1) or not w or not h:
        return None
    if strip is None or size != w * h * 2 or strip + size > len(data):
        return None
    return np.frombuffer(data, dtype="<u2", count=w * h, offset=strip).reshape(h, w)


def read_header(data: bytes) -> dict:
    """The first IFD's basic tags of a little-endian TIFF (raises ValueError on anything else)."""
    if len(data) < 8 or data[:4] != b"II*\x00":
        raise ValueError("not a little-endian TIFF")
    (offset,) = struct.unpack_from("<I", data, 4)
    (n,) = struct.unpack_from("<H", data, offset)
    out: dict = {}
    for i in range(n):
        tag, typ, count = struct.unpack_from("<HHI", data, offset + 2 + 12 * i)
        if tag in TAG_NAMES and count == 1:
            fmt = "<H" if typ == _SHORT else "<I"
            (value,) = struct.unpack_from(fmt, data, offset + 2 + 12 * i + 8)
            out[TAG_NAMES[tag]] = int(value)
    return out
