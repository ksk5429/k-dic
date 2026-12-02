"""RAW-to-grey methods on the a7 II's colour-filter mosaic (spec 003 FR-006; D-73c, D-75b; contract §4, §4.1).

Provenance: written by lane PREP builder A from spec 003 and `kdic.io.raw_arw` (specification level); no
third-party code, no RAW-decoder source. No method demosaics: each grey value comes from the photosites of one
2 x 2 cell only.

- `mean4` is the reader's own rule, (R + G + G + B) / 4 after the black level (`raw_arw.superpixel_mean4`); the
  preprocessor never recomputes it for a frame the reader made, it keeps the reader's `data` and `saturated`.
- `green_channel` is (G1 + G2) / 2 after the black level of each green photosite: the mean of the cell's two green
  photosites (D-75b; one green photosite alone is not offered). It stands for the cell centre, photosite
  (x, y) = (2j + 0.5, 2i + 0.5), as the superpixel mean does, so the grid and every position are unchanged. Every
  step is exact in float64: integer differences, one sum and a division by 2.
- A green-channel value is saturated when either of its green photosites is flagged by the reader's own rule,
  `raw_arw.saturation_mask` with the thresholds of `ArwMetadata.saturation_threshold_dn` (by cell position).
"""
from __future__ import annotations

import numpy as np

from kdic.io import raw_arw
from kdic.settings import ImageOp

RGGB = ((0, 1), (3, 2))                 # the only layout the reader accepts (`raw_arw._RGGB_PATTERN`)
GREEN = (1, 3)                          # colour indices of the two green photosites (rawpy colour_desc b"RGBG")
CENTRE = "x = 2j + 0.5, y = 2i + 0.5 photosites"
RULES = {"mean4": "(R + G + G + B) / 4 per cell after the black level",
         "green_channel": "(G1 + G2) / 2 per cell after the black level"}
REPLACES = "bayer_superpixel_mean4"


def by_index(by_position, pattern=RGGB) -> tuple:
    """Per colour index, from values given by cell position (R, G, G, B order of `ArwMetadata`)."""
    p = np.asarray(pattern)
    out: list = [None] * 4
    for r in (0, 1):
        for k in (0, 1):
            out[p[r, k]] = by_position[2 * r + k]
    return tuple(out)


def _green_cells(pattern) -> tuple[tuple[int, int], tuple[int, int]]:
    p = np.asarray(pattern)
    cells = [(r, k) for r in (0, 1) for k in (0, 1) if int(p[r, k]) in GREEN]
    if len(cells) != 2:
        raise ValueError(f"the colour-filter pattern {p.tolist()} does not hold two green photosites per cell")
    return cells[0], cells[1]


def _check(mosaic) -> np.ndarray:
    m = np.asarray(mosaic)
    if m.ndim != 2 or m.shape[0] % 2 or m.shape[1] % 2 or not m.size:
        raise ValueError(f"the colour-filter mosaic {m.shape} is not made of whole 2 x 2 cells")
    return m


def green_channel(mosaic, pattern=RGGB, black=(0, 0, 0, 0)) -> np.ndarray:
    """(G1 + G2) / 2 per 2 x 2 cell after the black level of each green photosite's colour index (float64)."""
    m, p = _check(mosaic), np.asarray(pattern)
    (r1, k1), (r2, k2) = _green_cells(p)
    g1 = m[r1::2, k1::2].astype(np.float64) - float(black[p[r1, k1]])
    g2 = m[r2::2, k2::2].astype(np.float64) - float(black[p[r2, k2]])
    return (g1 + g2) / 2.0


def grey(mosaic, method: str, pattern=RGGB, black=(0, 0, 0, 0)) -> np.ndarray:
    """The grey image of a mosaic by the named method (the reader's own `superpixel_mean4` for mean4)."""
    if method == "mean4":
        return raw_arw.superpixel_mean4(mosaic, pattern, black)
    if method == "green_channel":
        return green_channel(mosaic, pattern, black)
    raise ValueError(f"unknown RAW-to-grey method {method!r}")


def green_saturated(native, thresholds_by_position, pattern=RGGB) -> np.ndarray:
    """Per cell: either green photosite at or above its colour's threshold (the reader's flag rule)."""
    flags = raw_arw.saturation_mask(native, pattern, by_index(thresholds_by_position, pattern))
    (r1, k1), (r2, k2) = _green_cells(pattern)
    return flags[r1::2, k1::2] | flags[r2::2, k2::2]


def photosite_saturated(native, thresholds_by_position, pattern=RGGB) -> np.ndarray:
    """Per photosite, the reader's flag (for dark and flat work on the mosaic)."""
    return raw_arw.saturation_mask(native, pattern, by_index(thresholds_by_position, pattern))


def frame_saturated(img, method: str) -> np.ndarray:
    """The saturation flags of an `ArwImage` for the named method, on the superpixel grid."""
    if method == "mean4":
        return np.asarray(img.saturated)
    return green_saturated(img.native, img.info.arw.saturation_threshold_dn)


def op(method: str = "green_channel") -> ImageOp:
    """The `raw_grey` op of the green channel (contract §4, row 4); mean4 is the reader's and gets no op."""
    return ImageOp.preprocess("raw_grey", method=method, rule=RULES[method], centre=CENTRE, replaces=REPLACES)
