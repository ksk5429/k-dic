"""Per-pair preparation after S6's B-spline prefilter: the exclusion margin and the saturation maps (plan S7b section
2, I0 item 4; C10, D-75c, D-81b).

Provenance: written by the S7b I0 agent from plans/S7B_TRACKS.md sections 1-2 (rule 7; "Contract with lane PREP";
W-R3-6) (specification level); no third-party code. Written at I0; X0 adds its one coefficient-precision line in
`prepare_pair` (track X); no track edits it afterwards; a signature change is the lead's.

`prepare_pair` runs right after `screen.ImagePair.build` on both paths that build a pair: `core.pairsolve.build_pair`
(the field engine) and, by track M's hook, `kdic.solve_points`, so both apply one margin rule (track M's `widen` with
its `exclusion_margin`). `saturation_maps` gives, per side, the union of three sources (D-81b): the mask the caller
passes (on the field path the series' mask of that image, PREP's `PreprocessedSeries.saturation`, through
`FrameContext.saturation`), an `ArwImage`'s own `saturated` map, and the pixels at the image's full scale (an integer
image's own, 2^bits - 1 or a LoadedImage's `info.full_scale`; a float image's is the pair's, which the run gives).
Saturated pixels keep their bytes: the maps only decide which points `core.frame_hooks.after_dense` flags SATURATED,
with their share of such pixels (track M, loosened by D-166e).

D-166e (unit RQ2): `clip_maps` gives, per side, the clipped pixels, decided on what reaches the correlation: the grey
at the image's full scale on a plateau (a single value shared with a neighbour; a value above a float image's
nominal full scale that still varies is not clipped), and an `ArwImage`'s `clipped` superpixels (all four
photosites near white). A superpixel with only some photosites near white, and a series mask, still enter the
correlation (their grey varies; on RAW a series mask is the any-photosite map) and only count for the flag. `prepare_pair` then (1) rebuilds the B-spline
tables and coefficients with the clipped pixels filled smoothly from their neighbours (`pixel_mask.fill_clipped`), so
the clipping step no longer rings through the prefilter into the kept pixels (the pair's grey arrays and the images
keep their values), and (2) puts the clipped pixels widened by the tap reach (`screen.tap_reach`: 4 px at degree 5,
3 px at degree 3; a sample within it reads a clipped pixel's coefficient) on the pair as `ImagePair.ref_clip` and
`cur_clip`, the pixels IC-GN and FA-GN give weight 0. Measured on a 9 x 9 block clipped at full scale and fixed to
the sensor (S 21, 49 points next to it): weight 0 alone left 0.21 px median and 0.49 px largest error, with the fill
0.011 and 0.035 px, with the fill and the reach 0.0007 and 0.0023 px (unit RQ2 notes).

Robust profile only, TRAIN9 unit T9-EDGE (lead ruling 282 (b)):
- Truncated subsets (gap G8; KR-027's explicit option, KR-091): `truncated` puts on a solver's pair the reference
  pixels outside its ROI, widened into the ROI by `support_band` (the tap reach plus the one mixed pixel on the edge,
  `screen.tap_reach(degree) + 1`; measured on K-DIC's own fixtures, unit design note: a rectangular ROI against a
  static textured background left 90 of 1811 truncated points beyond three stated sigmas with the reach alone, none
  with one pixel more), as `ImagePair.ref_out`; the kernels give them weight 0 (`ImagePair.clip_args`), so a subset
  beside a hole or an ROI edge uses only the pixels inside and states the sigma of their count, and
  `screen.prescreen` masks one that keeps fewer than `pixel_mask.MIN_USABLE_SHARE` (D-166e).
  `core.grid.truncated_points(..., support_band(...))` lists such centres, a lattice's only where the subset keeps
  `grid.TRUNCATED_LATTICE_SHARE` (2/3: the centre inside the middle half of the kept pixels; unit T9-EDGE-F, lead
  ruling 284 (b)).
- T9-NOISE's Q3: the saturation and clip maps of an integer frame other than RAW use the caller's full scale (the
  pair's, `ImagePair.saturation_scale`), so a 12-bit image in a 16-bit container clips at 4095, not at 65535; under
  the strict profile the frame's own full scale (its dtype's top or its reader's) as before.
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

from kdic.core import compat, pixel_mask, screen
from kdic.core.subset import edge_keep
from kdic.image import frame_cache
from kdic.image import channel_grey
from kdic.io.images import LoadedImage
from kdic.io.raw_arw import ArwImage
from kdic.robust import profile as robust_profile

if TYPE_CHECKING:
    from kdic.core.screen import ImagePair
    from kdic.settings import AnalysisSettings


def prepare_pair(pair: ImagePair, settings: AnalysisSettings, reference, current, *,
                 saturation=(None, None), profile=None) -> ImagePair:
    """The pair as the solvers use it: with clipped pixels (`clip_maps`, D-166e), the tables and coefficients rebuilt
    with them filled (`pixel_mask.fill_clipped`); track X's coefficient precision (`compat.float32_pair`, the same
    pair unless `Compat.float32_coefficients`); ref_bad and cur_bad (the non-finite pixels) widened by track M's
    exclusion margin (rule 7); the clipped pixels widened by the tap reach as `ref_clip` and `cur_clip` (uint8; None
    for a side without one). reference, current: the objects the pair was built from; saturation: the caller's masks
    for (reference, current), which do not change the pair (`saturation_maps` unites them with the other sources).
    profile: the run's (`kdic.robust.profile`; None: the one default): the clip maps, their fill and their reach
    are D-166e's and apply under the robust profile only; under the strict profile the pair is 998e21cb's (track
    X's precision, then the margin), with no clip map (FIX-GATE, ruling 240 D1)."""
    del saturation                        # a series mask only flags (D-166e); it never removes a pixel
    if clipping(profile):                 # T9-NOISE Q3: the caller's full scale for integer frames (robust only)
        pair = dataclasses.replace(pair, saturation_scale=pair.full_scale)
    clips = clip_maps(reference, current, pair) if clipping(profile) else (None, None)
    if any(m is not None for m in clips):
        filled = screen.ImagePair.build(_fill(pair.reference, clips[0]), _fill(pair.current, clips[1]),
                                        degree=pair.degree, tap_rule="compat" if pair.compat else "correct",
                                        full_scale=pair.full_scale)
        pair = dataclasses.replace(pair, tables=filled.tables, coeffs=filled.coeffs)
    return _finish(pair, settings, clips)


def build(ref, cur, settings: AnalysisSettings, reference, current, *, tap_rule: str, full_scale,
          saturation=(None, None), profile=None) -> ImagePair:
    """`prepare_pair(screen.ImagePair.build(ref, cur, degree=settings.interpolant.degree, tap_rule=tap_rule,
    full_scale=full_scale), settings, reference, current, profile=profile)`: the same pair, bit for bit, built once
    (X6-PERF). With clipped pixels `prepare_pair` gets a pair whose tables and coefficients were made of the unfilled
    images and makes them again of the filled ones; here the clip maps are found first, and `ImagePair.build`
    prefilters the filled images only (`fill=`). ref, cur: the grey arrays; reference, current: the objects they came
    from; profile: as in `prepare_pair` (no clip map unless `clipping(profile)`; MERGE3B)."""
    del saturation                        # as in `prepare_pair`
    try:
        scale = screen._full_scale((np.asarray(ref), np.asarray(cur)), full_scale) if clipping(profile) else None
    except ValueError:                    # `ImagePair.build` states the refusal, after its own size check
        scale = None
    clips = (None, None) if scale is None else clip_maps(reference, current, SimpleNamespace(
        full_scale=scale, saturation_scale=scale))                    # T9-NOISE Q3 (robust only)
    fill = None if all(m is None for m in clips) else (clips, _fill)
    pair = screen.ImagePair.build(ref, cur, degree=settings.interpolant.degree, tap_rule=tap_rule,
                                  full_scale=full_scale, fill=fill)
    if clipping(profile):
        pair = dataclasses.replace(pair, saturation_scale=pair.full_scale)
    return _finish(pair, settings, clips)


def _finish(pair: ImagePair, settings: AnalysisSettings, clips) -> ImagePair:
    """`prepare_pair`'s steps after the tables: track X's precision, rule 7's margin, the clip maps' reach."""
    pair = compat.float32_pair(pair, settings)                    # track X (plan S7b X0, W-2)
    margin = pixel_mask.exclusion_margin(settings.interpolant.degree, pixel_mask.load_w_max().w_max)
    pair = pixel_mask.widen(pair, margin)
    if all(m is None for m in clips):
        return pair
    reach = screen.tap_reach(pair.degree)
    ref_clip, cur_clip = (None if m is None else np.asarray(pixel_mask._dilated(m, reach)) for m in clips)
    return dataclasses.replace(pair, ref_clip=ref_clip, cur_clip=cur_clip)


def clipping(profile: str | None) -> bool:
    """Whether the pair of a run under `profile` (None: the one default) gets D-166e's clip maps: the robust profile
    only (FIX-GATE, ruling 240 D1)."""
    return robust_profile.is_robust(profile)


def support_band(settings: AnalysisSettings, profile: str | None) -> int | None:
    """The edge band (px) of truncated subsets under `profile` (module docstring; `core.grid.truncated_points`'s
    band): `screen.tap_reach(degree) + 1` under the robust profile, None (KR-027's full support) under the strict."""
    if not robust_profile.is_robust(profile):
        return None
    return screen.tap_reach(settings.interpolant.degree) + 1


def truncated(solver, profile: str | None):
    """`solver` with its pair's `ref_out` (module docstring): the reference pixels off `subset.edge_keep(roi_mask,
    band)`, band = `screen.tap_reach(pair.degree) + 1`, uint8 read-only, robust profile only; an
    `AdaptivePairSolver`'s rungs share the new pair. The same object under the strict profile, without an ROI
    (`roi_mask` None: pairs against a later frame), with an ROI that holds every pixel, or for a solver that carries
    no pair."""
    roi = getattr(solver, "roi_mask", None)
    pair = getattr(solver, "pair", None)
    if not robust_profile.is_robust(profile) or roi is None or pair is None or bool(np.all(roi)):
        return solver
    band = screen.tap_reach(pair.degree) + 1
    out = np.ascontiguousarray(~edge_keep(np.asarray(roi, dtype=bool), band), dtype=np.uint8)
    out.setflags(write=False)
    new = dataclasses.replace(pair, ref_out=out)
    rungs = getattr(solver, "_rungs", None)
    if rungs:
        return dataclasses.replace(solver, pair=new, _rungs=tuple(dataclasses.replace(r, pair=new) for r in rungs))
    return dataclasses.replace(solver, pair=new)


def _fill(image: np.ndarray, clip) -> np.ndarray:
    """`pixel_mask.fill_clipped(image, clip)`, once per image and clip map in a run (X6-PERF; `image.frame_cache`:
    the same bytes, read-only)."""
    if clip is None:
        return image
    return frame_cache.cached("fill_clipped", (np.asarray(image), np.asarray(clip)),
                              lambda: pixel_mask.fill_clipped(image, clip))


def rebuilt(reference, current, settings: AnalysisSettings, roi_mask=None) -> tuple:
    """(reference, current, grey) as `pairsolve.build_pair` reads them (unit X1-CHAN): the objects themselves and
    (None, None) unless the settings hold the "channel_rebuild" op; then each reader-made `ArwImage` with partly
    clipped superpixels as `kdic.image.channel_grey.rebuild` gives it (the grey of those superpixels rebuilt from
    their unclipped photosites, the channel gains taken inside `roi_mask` when it has enough cells; `saturated` and
    `clipped` the lost superpixels only, all four photosites clipped, so the maps below flag and count what is lost),
    and grey: per image the reader's own grey of a rebuilt image (None otherwise), for `plain`."""
    out = channel_grey.rebuilt_pair(reference, current, settings, roi_mask)
    return (*out, tuple(None if new is old else old.data for new, old in zip(out, (reference, current))))


def plain(pair: ImagePair, grey=(None, None)) -> tuple:
    """(reference, current) grey images for the pair's single-image noise estimate: the pair's own, or for a rebuilt
    image the reader's grey that `rebuilt` kept. The noise curve (variance against grey level) is that of the
    four-photosite grey; rebuilt cells, noisier and above the full scale, would bend it for every other pixel
    (measured on the 11 Nov dog-bone: sd at 10000 DN 31.6 -> 65.5 DN), so they stay out of its estimate."""
    return tuple(side if g is None else g for side, g in zip((pair.reference, pair.current), grey))


def filtered_grey(grey, settings: AnalysisSettings, full_scale, objects) -> tuple:
    """`grey` (from `rebuilt`) after the settings' match prefilters, as `kdic.image.match_prefilter.filtered` makes
    the pair's own images (clipped pixels filled first by `objects`' clip maps), so that `plain` gives the noise
    estimate the reader's grey on the scale and in the band the pair correlates (unit MERGE3B: with a match
    prefilter it read the unfiltered grey). `grey` itself without a prefilter or without a rebuilt image."""
    from kdic.image import match_prefilter  # noqa: PLC0415  (match_prefilter imports this module in its functions)
    if all(g is None for g in grey) or not match_prefilter.ops(settings):
        return grey
    return tuple(None if g is None else match_prefilter.filtered(g, g, settings, full_scale, (o, o))[0]
                 for g, o in zip(grey, objects))


def rebuilt_parts(reference, current) -> tuple:
    """Per image of the pair, None (not rebuilt) or (map, record) of `kdic.image.channel_grey.RebuiltArwImage`: the
    bool (H, W) map of the superpixels rebuilt from fewer photosites and the record of the rebuild; it rides on the
    solver as `PairSolver.rebuilt`, which `core.rebuilt_marks` turns into flag REBUILT_CHANNELS."""
    return tuple(None if getattr(o, "rebuilt", None) is None else (o.rebuilt, o.record)
                 for o in (reference, current))


def _own_full_scale(obj) -> float | None:
    if isinstance(obj, LoadedImage):
        return obj.info.full_scale
    a = np.asarray(obj)
    return float(np.iinfo(a.dtype).max) if np.issubdtype(a.dtype, np.integer) else None


def _integer_not_raw(obj) -> bool:
    """An integer frame other than a RAW file's (an `ArwImage` has its own white level and maps)."""
    if isinstance(obj, ArwImage):
        return False
    data = obj.data if isinstance(obj, LoadedImage) else obj
    return np.issubdtype(np.asarray(data).dtype, np.integer)


def _at_full_scale(obj, pair_full_scale, caller_scale=None) -> np.ndarray | None:
    if getattr(obj, "rebuilt", None) is not None:      # X1-CHAN: a rebuilt grey may pass the mean4 full scale
        return None                                    # without being clipped; its lost cells are `obj.clipped`
    own = _own_full_scale(obj)
    fs = pair_full_scale if own is None else own
    if caller_scale is not None and _integer_not_raw(obj):    # T9-NOISE Q3 (robust only): the caller's full scale
        fs = caller_scale
    if fs is None:
        return None
    data = obj.data if isinstance(obj, LoadedImage) else np.asarray(obj)
    with np.errstate(invalid="ignore"):
        return np.asarray(data) >= fs


def _side(obj, given, shape, pair_full_scale, caller_scale=None) -> np.ndarray | None:
    parts = []
    if given is not None:
        g = np.asarray(given)
        if g.dtype != np.bool_ or g.shape != tuple(shape):
            raise ValueError(f"a saturation mask must be a {tuple(shape)} bool image, got {g.dtype} {g.shape}")
        parts.append(g)
    if isinstance(obj, ArwImage):
        parts.append(np.asarray(obj.saturated, dtype=bool))
    full = _at_full_scale(obj, pair_full_scale, caller_scale)
    if full is not None:
        parts.append(full)
    if not parts:
        return None
    out = np.logical_or.reduce(parts) if len(parts) > 1 else np.array(parts[0], dtype=bool, copy=True)
    out.setflags(write=False)
    return out


def saturation_maps(reference, current, pair: ImagePair,
                    given=(None, None)) -> tuple[np.ndarray | None, np.ndarray | None]:
    """(reference map, current map), each a read-only bool (H, W) image or None: the union of the `given` mask, an
    `ArwImage`'s `saturated` map and the pixels at the full scale (D-81b). reference, current: the loaded images
    (LoadedImage, ArwImage or 2-D arrays; never paths) the pair was built from."""
    ref_given, cur_given = tuple(given)
    fs, caller = getattr(pair, "full_scale", None), getattr(pair, "saturation_scale", None)
    return _side(reference, ref_given, pair.shape, fs, caller), _side(current, cur_given, pair.shape, fs, caller)


def _plateau(obj, full: np.ndarray) -> np.ndarray:
    """The pixels of `full` (at or above the full scale) whose value equals that of an 8-neighbour also in `full`: a
    clipped plateau. A value above a float image's nominal full scale that still varies is not clipped (D-166e: decide
    on what reaches the correlation)."""
    data = np.asarray(obj.data if isinstance(obj, LoadedImage) else obj, dtype=np.float64)
    h, w = data.shape
    pad = np.pad(data, 1, constant_values=np.nan)
    pfull = np.pad(full, 1, constant_values=False)
    out = np.zeros(full.shape, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                win = (slice(1 + dy, 1 + dy + h), slice(1 + dx, 1 + dx + w))
                out |= pfull[win] & (pad[win] == data)
    return full & out


def _clip_side(obj, pair_full_scale, caller_scale=None) -> np.ndarray | None:
    if obj is None:                       # a caller that does not pass the images: no clipped pixel is known
        return None
    full = _at_full_scale(obj, pair_full_scale, caller_scale)
    parts = [m for m in (None if full is None or not full.any() else _plateau(obj, full),
                         getattr(obj, "clipped", None) if isinstance(obj, ArwImage) else None) if m is not None]
    out = np.logical_or.reduce([np.asarray(m, dtype=bool) for m in parts]) if parts else None
    if out is None or not out.any():
        return None
    out.setflags(write=False)
    return out


def clip_maps(reference, current, pair: ImagePair) -> tuple[np.ndarray | None, np.ndarray | None]:
    """(reference, current) read-only bool (H, W) maps of the clipped pixels (D-166e): the grey at the image's full
    scale (as `saturation_maps` finds it) on a plateau (`_plateau`: an equal neighbour also at full scale), and an
    `ArwImage`'s `clipped` superpixels; None for a side without such a pixel. reference, current: the loaded images or
    2-D arrays the pair was built from."""
    fs, caller = getattr(pair, "full_scale", None), getattr(pair, "saturation_scale", None)
    return _clip_side(reference, fs, caller), _clip_side(current, fs, caller)


def saturation_sources(reference, current, pair: ImagePair,
                       given=(None, None)) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The sources `saturation_maps` united per side, among "series mask" (the given mask), "RAW saturated map" (an
    ArwImage's) and "full scale" (the pixels at the image's full scale); () for a side without a map."""
    fs = getattr(pair, "full_scale", None)

    def names(obj, g) -> tuple[str, ...]:
        found = (("series mask", g is not None), ("RAW saturated map", isinstance(obj, ArwImage)),
                 ("full scale", (fs if _own_full_scale(obj) is None else _own_full_scale(obj)) is not None))
        return tuple(name for name, on in found if on)
    ref_given, cur_given = tuple(given)
    return names(reference, ref_given), names(current, cur_given)
