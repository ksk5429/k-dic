"""The producer's per-file check of an a7 II ARW (FR-015; D-46b; SONY_A7II_STUDY section 3.2; A7II_PYTHON_USB).

A measurement image is uncompressed (SubIFD Compression 1; Sony's compressed ARW, 32767, is lossy), 14-bit
(BitsPerSample 14; continuous drive, bulb and long-exposure NR drop to 12 bits), the full raster (6048 x 4024 on the
lab's body), with the raster inside the file, and with low bits that carry data (on the lab's uncompressed files the
value mod 4 is uniform at about 25 %; values that are all multiples of 4 are 12-bit data). K-DIC repeats the check
with its own reader (S7r).
"""
from __future__ import annotations

import struct

import numpy as np

from ..devices import FileCheck

FULL_RASTER = (6048, 4024)
MAX_MOD4_SHARE = 0.5  # uncompressed 14-bit files show about 0.25; 12-bit data stored in 14 bits shows 1.0
_SAMPLE_PIXELS = 1 << 20
_UNIT = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8, 13: 4}


def _ifd(b: bytes, off: int, bo: str) -> dict:
    n = struct.unpack_from(bo + "H", b, off)[0]
    tags = {}
    for i in range(n):
        tag, typ, cnt, val = struct.unpack_from(bo + "HHII", b, off + 2 + 12 * i)
        unit = _UNIT.get(typ, 1)
        data_off = off + 2 + 12 * i + 8 if unit * cnt <= 4 else val
        raw = b[data_off:data_off + unit * cnt]
        if typ == 2:
            tags[tag] = raw.rstrip(b"\x00").decode("latin-1")
        elif typ in (3, 4, 13) and len(raw) == unit * cnt:
            vals = list(struct.unpack_from(bo + ("H" if typ == 3 else "I") * cnt, raw))
            tags[tag] = vals[0] if cnt == 1 else vals
    return tags


def _fail(cause: str, details: dict) -> FileCheck:
    return FileCheck(False, "R-QUAL", cause, details)


def check(data: bytes, full_raster: tuple[int, int] = FULL_RASTER) -> FileCheck:
    if data[:2] not in (b"II", b"MM"):
        kind = "JPEG" if data[:2] == b"\xff\xd8" else "not a TIFF/ARW container"
        return _fail(f"the file is {kind}, not a RAW: set Quality to RAW on the body", {})
    bo = "<" if data[:2] == b"II" else ">"
    try:
        ifd0 = _ifd(data, struct.unpack_from(bo + "I", data, 4)[0], bo)
        subs = ifd0.get(0x014A, [])
        subs = [subs] if isinstance(subs, int) else list(subs)
        rasters = [_ifd(data, s, bo) for s in subs]
    except (struct.error, ValueError) as exc:
        return _fail(f"the TIFF structure could not be read ({exc})", {})
    if not rasters:
        return _fail("the file has no raster SubIFD", {"make": ifd0.get(0x010F), "model": ifd0.get(0x0110)})
    r = max(rasters, key=lambda t: (t.get(0x0100) or 0) * (t.get(0x0101) or 0))
    offs, cnts = r.get(0x0111), r.get(0x0117)
    offs = [offs] if isinstance(offs, int) else list(offs or [])
    cnts = [cnts] if isinstance(cnts, int) else list(cnts or [])
    end = max((o + c for o, c in zip(offs, cnts)), default=None)
    d = {"make": ifd0.get(0x010F), "model": ifd0.get(0x0110), "software": ifd0.get(0x0131),
         "width": r.get(0x0100), "height": r.get(0x0101), "bits_per_sample": r.get(0x0102),
         "compression": r.get(0x0103), "strip_end": end, "file_size": len(data)}
    if d["compression"] != 1:
        return _fail(f"the RAW is compressed (Compression {d['compression']}; Sony's compressed ARW is lossy): set "
                     "RAW File Type to Uncompressed", d)
    if d["bits_per_sample"] != 14:
        return _fail(f"the RAW is {d['bits_per_sample']}-bit, not 14-bit: use Single Shooting, no Bulb, Long "
                     "Exposure NR Off", d)
    if (d["width"], d["height"]) != tuple(full_raster):
        return _fail(f"the raster is {d['width']} x {d['height']}, not the full sensor {full_raster[0]} x "
                     f"{full_raster[1]}: set Aspect Ratio 3:2 and APS-C Size Capture Off", d)
    if end is None or end > len(data) or not offs:
        return _fail("the raster runs past the end of the file (an incomplete transfer)", d)
    n = min(_SAMPLE_PIXELS, cnts[0] // 2)
    sample = np.frombuffer(data, dtype=bo + "u2", count=n, offset=offs[0])
    share = float(np.mean((sample & 3) == 0)) if n else 1.0
    d["mod4_zero_share"] = share
    if share > MAX_MOD4_SHARE:
        return _fail(f"the low bits carry no data ({share:.0%} of the sampled values are multiples of 4: "
                     "12-bit data)", d)
    return FileCheck(True, None, None, d)
