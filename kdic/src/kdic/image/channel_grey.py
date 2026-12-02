"""The grey of a partly clipped a7 II superpixel rebuilt from its unclipped photosites (unit X1-CHAN of TRAIN8; the
author's direction D-166b, D-166e, D-167a: results on images with glare, every doubtful point kept with a mark).

Provenance: written by the X1-CHAN builder from the author's direction (53 DECISIONS.md D-166 to D-167), `kdic.io.
raw_arw` (specification level) and the unit's own measurements on the 11 Nov 2026 records (unit notes); no
third-party code, no RAW-decoder source. No demosaicing: each grey value comes from the photosites of its own
2 x 2 cell and four numbers per image.

Why. The reader's grey is (R + G1 + G2 + B) / 4 per cell (`raw_arw.superpixel_mean4`). Under glare one colour clips
first (green on the blue specimens of 11 Nov: green 6.8-8.5 % of the region, blue 0.8-2.1 %, red 0 %; no cell with
all four clipped), so the mean of a partly clipped cell stops following the pattern although its other photosites
still hold it. RQ2 (D-166e) keeps such a cell in the correlation with that clipped mean and flag SATURATED.

The rule (on by one `ImageOp` of kind "channel_rebuild" in `AnalysisSettings.image_filtering`; without it nothing
here runs and every result is the one it was):
1. Channel gains, per image: g_c = median of P_c / mean4 over the cells whose four photosites are all unclipped and
   whose brightest photosite is at or above GAIN_BAND of its clip level (the cells nearest in light and colour to
   the clipped ones; the band is halved, then dropped, until MIN_GAIN_CELLS cells remain), scaled to sum 4. One set
   of four numbers per image, by the same rule for the reference and the current image, from the cells of the
   analysis region when the caller gives one with enough cells (the specimen's own colour), else the whole image.
2. A cell with 1 to 3 photosites clipped: level = sum of its unclipped photosites / sum of their gains (the mean4
   they predict); each clipped photosite becomes max(its recorded value, g_c x level), because a clipped photosite's
   true value is at least what it recorded; the grey is the mean of the four values. Where the prediction is above
   the clip level this is the level itself; where it is below, the cell keeps its clipped mean, so the grey does not
   jump where a photosite just reaches the clip level.
3. A cell with all four photosites clipped holds nothing: its grey and its place in `clipped` stay (weight 0, RQ2's
   rule). The rebuilt image's `saturated` map is this lost set only, so flag SATURATED and the saturated share count
   what is lost; the rebuilt cells are `rebuilt`, which `core.rebuilt_marks` turns into flag REBUILT_CHANNELS.
An image is rebuilt only when it is the reader's own (`_reader_made`: its grey equals mean4 of its mosaic bit for
bit and its maps equal the reader's rule); a preprocessed or averaged frame is returned as it is.

The cost, measured on the 11 Nov records (unit notes): the rebuilt grey is noisier, 1.14x from three photosites,
1.44-1.58x from R + B, 2.5-2.9x from R alone (temporal sd against mean4's); its pattern contrast depends on the
colour (R + B: contrast transfer 0.975-1.04, residual 1.4-2.2 % of the level; R alone 0.72-1.03 and 3.4-6.1 %);
and the gains vary over the frame (R + B level -1.2 to +6.1 % against the per-image value), which biases a rebuilt
cell's grey by that much. Every number here is [prop].

What it does to the displacement, measured on the same records with a known answer (a virtual lamp fixed to the
sensor: the same smooth extra light in both real photos, analysed unclipped, then clamped at the camera's white
level; unit notes): on that paint the rebuild does NOT lower the error. At the points with more than 60 % of their
cells partly clipped the median error is 0.010-0.032 px rebuilt against 0.009-0.021 px with RQ2's clipped mean
(open-hole frames 4, 8, 12 and the dog-bone), 0.095 against 0.032 px when the lamp moves by 72 px between the images;
the rebuilt points state a sigma 2 to 5 times too small (0.002-0.008 px) where the clipped mean's sigma grows with
the clipping (0.009-0.022 px; its median error is 0.5 to 1.4 times that); and under the default acceptance up to
74 % of the affected points become REJECTED_NOISE (15 % with the clipped mean on that pair). Why: the paint's
pattern is not the same in every colour (R alone correlates 0.85-0.94 with mean4), and a rebuilt cell enters the
correlation at full contrast with 1.4-2.9x the noise, where a clipped mean enters at low contrast, so with little
weight. The rebuild is the better grey only on a pattern with the same contrast in every colour (the unit's
synthetic pairs: 0.100 -> 0.070 px under moved glare). So the op is a named option, off by default, and on this
evidence not one for the robust profile; that choice is the lead's and the author's (unit notes, question 1).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from kdic.io.raw_arw import ArwImage
from kdic.settings import AnalysisSettings, ImageOp

KIND = "channel_rebuild"
RULE = "unclipped_photosites"
GAIN_BAND = 0.5            # [prop] gains come from cells whose brightest photosite is at or above this share of clip
MIN_GAIN_CELLS = 1000      # [prop] fewer unclipped cells than this give no gains: the image is not rebuilt
CELLS = ((0, 0), (0, 1), (1, 0), (1, 1))     # cell positions R, G1, G2, B (the order of `ArwMetadata`'s tuples)
NAMES = ("R", "G1", "G2", "B")


@dataclass(frozen=True, eq=False)
class RebuiltArwImage(ArwImage):
    """An `ArwImage` after the rule: `data` holds the rebuilt grey at the cells of `rebuilt` (bool (H, W): 1 to 3
    photosites clipped), `saturated` and `clipped` are the lost cells (all four clipped), `record` what was done."""

    rebuilt: np.ndarray | None = None
    record: Mapping[str, Any] | None = None


def op() -> ImageOp:
    """The settings' op that turns the rule on (GPG row A2)."""
    return ImageOp(KIND, {"name": RULE})


def enabled(settings: AnalysisSettings) -> bool:
    return any(o.kind == KIND for o in settings.image_filtering)


def profile(settings: AnalysisSettings) -> AnalysisSettings:
    """`settings` with the rule on; the same object when it already is. The op goes where it runs (GPG row A2 lists
    the operations in processing order): after the reader's conversions, before a Gaussian pre-filter."""
    if enabled(settings):
        return settings
    ops = tuple(settings.image_filtering)
    late = tuple(o for o in ops if o.kind == "gaussian")
    return dataclasses.replace(settings, image_filtering=tuple(o for o in ops if o.kind != "gaussian") + (op(),) + late)


def photosite_planes(native, black) -> np.ndarray:
    """float64 (4, H, W): the photosites of each cell position after its black level (`black` by position)."""
    m = np.asarray(native)
    return np.stack([m[r::2, k::2].astype(np.float64) - float(b) for (r, k), b in zip(CELLS, black)])


def clipped_planes(native, thresholds) -> np.ndarray:
    """bool (4, H, W): photosites at or above their position's near-white threshold (the reader's flag rule)."""
    m = np.asarray(native)
    return np.stack([m[r::2, k::2] >= t for (r, k), t in zip(CELLS, thresholds)])


def channel_gains(planes: np.ndarray, clipped: np.ndarray, tops, region=None):
    """(gains (4,) summing to 4, cells used, band) by rule 1, or None when fewer than MIN_GAIN_CELLS cells have four
    unclipped photosites and a positive mean. tops: the clip level above black, by position; region: bool (H, W),
    the cells the gains may come from (None: all)."""
    whole = ~clipped.any(axis=0)
    mean = ((planes[0] + planes[1]) + (planes[2] + planes[3])) / 4.0
    whole &= mean > 0.0
    if region is not None:
        whole &= np.asarray(region, dtype=bool)
    level = (planes / np.asarray(tops, dtype=np.float64)[:, None, None]).max(axis=0)
    for band in (GAIN_BAND, GAIN_BAND / 2.0, 0.0):
        sel = whole & (level >= band)
        n = int(np.count_nonzero(sel))
        if n >= MIN_GAIN_CELLS:
            break
    else:
        return None
    g = np.array([np.median(planes[c][sel] / mean[sel]) for c in range(4)])
    if not (np.all(np.isfinite(g)) and np.all(g > 0.0)):
        return None
    return g * (4.0 / g.sum()), n, float(band)


def rebuilt_grey(planes: np.ndarray, clipped: np.ndarray, gains: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(grey (H, W), part (H, W) bool) by rules 2 and 3: mean4 everywhere, the rebuilt value at the cells of `part`
    (1 to 3 photosites clipped)."""
    grey = ((planes[0] + planes[1]) + (planes[2] + planes[3])) / 4.0
    n = clipped.sum(axis=0)
    part = (n > 0) & (n < 4)
    if not part.any():
        return grey, part
    p, c = planes[:, part], clipped[:, part]
    g = np.asarray(gains, dtype=np.float64)[:, None]
    level = np.where(c, 0.0, p).sum(axis=0) / np.where(c, 0.0, g).sum(axis=0)
    est = np.where(c, np.maximum(p, g * level), p)
    grey[part] = ((est[0] + est[1]) + (est[2] + est[3])) / 4.0
    return grey, part


def _reader_made(image: ArwImage, planes: np.ndarray, clipped: np.ndarray) -> bool:
    """The image is the reader's own: its grey is mean4 of its mosaic and its maps are the reader's (bit for bit)."""
    grey = ((planes[0] + planes[1]) + (planes[2] + planes[3])) / 4.0
    return (image.clipped is not None and np.array_equal(grey, image.data)
            and np.array_equal(clipped.any(axis=0), image.saturated)
            and np.array_equal(clipped.all(axis=0), image.clipped))


def _frozen(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    a.setflags(write=False)
    return a


def rebuild(image, region=None):
    """The image by the rule: a `RebuiltArwImage`, or `image` itself when it is not a reader-made `ArwImage` with a
    whole 2 x 2 mosaic, holds no partly clipped cell, or has too few unclipped cells for gains (it then stays under
    RQ2's rule: its partly clipped cells keep their clipped mean and flag SATURATED). region: bool (H, W) or None,
    the analysis region: the gains come from its cells when it holds enough of them (the specimen's own colour;
    on the 11 Nov dog-bone, 1 % of the frame, the whole image gives R +4.5 % and B -3.0 % against the region), else
    from the whole image; the record's "gain_region" says which ("roi" or "image")."""
    if not isinstance(image, ArwImage) or isinstance(image, RebuiltArwImage):
        return image
    native, meta = np.asarray(image.native), image.info.arw
    if native.ndim != 2 or native.shape != (2 * image.data.shape[0], 2 * image.data.shape[1]):
        return image
    planes = photosite_planes(native, meta.black_level)
    clipped = clipped_planes(native, meta.saturation_threshold_dn)
    n = clipped.sum(axis=0)
    if not ((n > 0) & (n < 4)).any() or not _reader_made(image, planes, clipped):
        return image
    tops = [t - b for t, b in zip(meta.saturation_threshold_dn, meta.black_level)]
    inside = region is not None and np.shape(region) == image.data.shape
    found = channel_gains(planes, clipped, tops, region) if inside else None
    where = "roi" if found is not None else "image"
    found = channel_gains(planes, clipped, tops) if found is None else found
    if found is None:
        return image
    gains, cells, band = found
    grey, part = rebuilt_grey(planes, clipped, gains)
    lost = np.asarray(image.clipped, dtype=bool)
    record = {"rule": RULE, "gains": {name: float(g) for name, g in zip(NAMES, gains)}, "gain_cells": cells,
              "gain_band": band, "gain_region": where, "rebuilt_superpixels": int(np.count_nonzero(part)),
              "by_clipped_photosites": {str(k): int(np.count_nonzero(n == k)) for k in (1, 2, 3)},
              "lost_superpixels": int(np.count_nonzero(lost))}
    return RebuiltArwImage(_frozen(grey), image.native, image.info, _frozen(lost), _frozen(lost), _frozen(part),
                           record)


def rebuilt_pair(reference, current, settings: AnalysisSettings, region=None) -> tuple:
    """(reference, current) for `core.pairsolve.build_pair`: the objects themselves unless the rule is on, else each
    by `rebuild` (its own gains, the same rule, the same region)."""
    if not enabled(settings):
        return reference, current
    return rebuild(reference, region), rebuild(current, region)
