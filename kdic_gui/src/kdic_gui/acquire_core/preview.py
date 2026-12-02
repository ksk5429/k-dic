# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""A probe image as an 8-bit grey picture for the Live view (audit GA-09; spec 001 FR-016): display only, never a
measurement image or an analysis input. The simulated camera's uncompressed 16-bit grey TIFF, and the a7 II's
uncompressed ARW raster (its largest SubIFD) shown as its Bayer mosaic at full size, 1:1, each value scaled from the
file's bit depth to 8 bits with no stretch, so that the exposure reads as the file has it. Anything else (a JPEG, a
compressed RAW) is not drawn: None. Qt-free."""
from __future__ import annotations

import io

import numpy as np
import tifffile


def _raster(tif: tifffile.TiffFile) -> tifffile.TiffPage | None:
    """The largest uncompressed raster among the first page and its SubIFDs."""
    first = tif.pages[0]
    pages = [first] + list(getattr(first, "pages", None) or ())
    pages = [p for p in pages if len(p.shape) == 2 and p.compression == 1 and p.dataoffsets]
    return max(pages, key=lambda p: p.shape[0] * p.shape[1], default=None)


def picture(data: bytes) -> np.ndarray | None:
    """The image's raster as uint8 (height, width), or None when it cannot be drawn."""
    try:
        with tifffile.TiffFile(io.BytesIO(data)) as tif:
            page = _raster(tif)
            if page is None or page.bitspersample not in range(9, 17):
                return None
            h, w = page.shape
            raw = b"".join(data[o:o + n] for o, n in zip(page.dataoffsets, page.databytecounts))
            values = np.frombuffer(raw, dtype=tif.byteorder + "u2", count=h * w).reshape(h, w)
            return np.minimum(values >> (page.bitspersample - 8), 255).astype(np.uint8)
    except (tifffile.TiffFileError, ValueError, IndexError):
        return None
