"""The numbers of the exposure check (X2-GLARE): for the whole frame or a region, per colour channel the share of
photosites at or near the white level, the clusters of clipped cells, the light gradient, the dark share and how
far the bright end of each channel lies from clipping, in stops of exposure. Numbers only; ``exposure`` judges
them. numpy only.

An image is a stack of channel planes on one grid: the four planes of a colour-filter mosaic (R, G1, G2, B; one
pixel per 2 x 2 cell, the analysis image's grid for an a7 II RAW) or one grey plane.

Stops to clipping of a channel, by the share f of its photosites that are flagged:
- f <= TAIL_SHARE: measured. Its brightest TAIL_SHARE lie that many stops under the flag threshold (>= 0).
- f > TAIL_SHARE and another channel of the region is not clipped: from that channel at the same rank. The bright
  cells of the colours are the same cells, so the unclipped channel's level at rank f is where this channel
  reaches its threshold, and its level at rank TAIL_SHARE is where this channel's bright end would be:
  stops = -log2(level at TAIL_SHARE / level at f). On the 11 Nov 2026 records, scaled by known gains, this was
  within 0.01 stop of the truth for 5 to 96 % flagged (unit X2-GLARE's notes). Above RANK_FIT_LIMIT the unclipped
  channel's level at rank f nears its darkest cells, so the answer is a lower bound: "or more" (``at_least``).
- f > TAIL_SHARE and every channel is clipped (or the image is grey): rough. The histogram's upper tail below the
  threshold is continued as a power law. On the same data that was within 0.3 stop up to 5 % flagged and far off
  above it, so above TAIL_FIT_LIMIT the answer is "AT_LEAST_STOPS or more" (``at_least``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import clipcheck, clusters

TAIL_SHARE = 0.001       # [prop] "the bright end" of a channel: its brightest 0.1 % of photosites
TAIL_FIT_LIMIT = 0.05    # [prop] the histogram-tail estimate is stated up to this flagged share
RANK_FIT_LIMIT = 0.96    # [prop] the rank method was checked up to this flagged share; beyond it: "or more"
AT_LEAST_STOPS = 1.0     # beyond it, and where the tail estimate exceeds it: "this much or more"
DARK_FRACTION = 1 / 64   # [prop] a cell is dark below this part of full scale (six stops under the white level)
BLOCK = 64               # [prop] block size of the light gradient, in grid pixels (R8-DATA's 64)
_LEVELS = 65536          # 16-bit samples
MEASURED, RANK, TAIL = "measured", "from an unclipped channel at the same rank", "rough: from the histogram's tail"


@dataclass(frozen=True)
class Channels:
    labels: tuple[str, ...]
    planes: np.ndarray               # (channels, rows, columns), unsigned 8- or 16-bit DN as stored
    black: tuple[float, ...]
    white: tuple[float, ...]
    levels: str                      # where the black and white levels come from
    grid: str                        # what one pixel of the planes is

    def __post_init__(self) -> None:
        p = self.planes
        if p.ndim != 3 or p.shape[0] != len(self.labels) or p.dtype.kind != "u" or p.dtype.itemsize > 2:
            raise ValueError(f"channel planes are (channels, rows, columns) of 8- or 16-bit unsigned samples, got "
                             f"{p.shape} {p.dtype} for {len(self.labels)} channels")
        if not len(self.black) == len(self.white) == len(self.labels):
            raise ValueError("one black and one white level per channel")
        if any(w <= b for b, w in zip(self.black, self.white)):
            raise ValueError(f"every white level must lie above its black level (black {self.black}, white "
                             f"{self.white})")

    @property
    def colours(self) -> dict[str, tuple[int, ...]]:
        if self.labels == clipcheck.CHANNELS:
            return clipcheck.COLOURS
        return {label: (i,) for i, label in enumerate(self.labels)}

    @property
    def thresholds(self) -> tuple[float, ...]:
        return clipcheck.thresholds(self.black, self.white)


def from_mosaic(mosaic, black, white, levels: str) -> Channels:
    """A colour-filter mosaic (RGGB cells) with one black and one white level per cell position."""
    return Channels(clipcheck.CHANNELS, clipcheck.planes(mosaic), tuple(map(float, black)), tuple(map(float, white)),
                    levels, "analysis pixel (one per 2 x 2 colour cell)")


def from_grey(image, white: float, levels: str, black: float = 0.0) -> Channels:
    a = np.asarray(image)
    if a.ndim != 2:
        raise ValueError(f"a grey image is two-dimensional, got {a.shape}")
    return Channels(("grey",), a[None], (float(black),), (float(white),), levels, "image pixel")


def level_at(hist: np.ndarray, share: float) -> int:
    """The highest DN that at least ``share`` of the samples reach or exceed."""
    reach = np.cumsum(hist[::-1])[::-1]
    need = max(1, math.ceil(share * int(reach[0]) - 1e-9))  # a share that is k / n exactly asks for k samples
    return int(np.nonzero(reach >= need)[0][-1])


def tail_stops(hist: np.ndarray, black: float, threshold: float, flagged: float) -> tuple[float, bool]:
    """The rough estimate for a clipped channel with no unclipped channel beside it: (stops < 0, at_least)."""
    wide = min(4.0 * flagged, 1.0)
    below, span = level_at(hist, wide) - black, threshold - black
    if flagged > TAIL_FIT_LIMIT or not (wide > flagged and 0 < below < span):
        return -AT_LEAST_STOPS, True
    slope = math.log(wide / flagged) / math.log(span / below)
    stops = -math.log2(flagged / TAIL_SHARE) / slope
    return (stops, False) if stops > -AT_LEAST_STOPS else (-AT_LEAST_STOPS, True)


def stops_to_clipping(hists, black, thresholds) -> list[dict]:
    """Per channel: the flagged share, the bright end's level above black, and the stops to clipping with their
    basis (see the module text). ``hists``: one 65536-bin histogram per channel of the same region."""
    n = [int(h.sum()) for h in hists]
    flagged = [float(h[min(_LEVELS, math.ceil(t)):].sum()) / k for h, t, k in zip(hists, thresholds, n)]
    top = [level_at(h, TAIL_SHARE) - b for h, b in zip(hists, black)]
    clean = [c for c, f in enumerate(flagged) if f <= TAIL_SHARE and top[c] > 0]
    ref = max(clean, key=lambda c: top[c] / (thresholds[c] - black[c])) if clean else None
    out = []
    for c, f in enumerate(flagged):
        row = {"flagged": f, "top": top[c], "reference": None, "at_least": False}
        if f <= TAIL_SHARE:
            row.update(stops=math.log2((thresholds[c] - black[c]) / max(top[c], 1.0)), basis=MEASURED)
        elif ref is not None and level_at(hists[ref], f) - black[ref] > 0:
            row.update(stops=-math.log2(top[ref] / (level_at(hists[ref], f) - black[ref])), basis=RANK,
                       reference=ref, at_least=f > RANK_FIT_LIMIT)
        else:
            stops, cut = tail_stops(hists[c], black[c], thresholds[c], f)
            row.update(stops=stops, basis=TAIL, at_least=cut)
        out.append(row)
    return out


def gradient(grey: np.ndarray, block: int = BLOCK, dark: float = 0.0) -> dict:
    """The light gradient across a grey region: p95 / p5 of the block means, and the direction in which the light
    falls (the outer thirds of the region compared: top against bottom, left against right). ``dark``: a block whose
    mean lies at or below it (above black) is dark; region_stats gives DARK_FRACTION of full scale, so sensor noise
    around the black level does not hide an unlit block (ACQ-FIX2 3)."""
    rows, cols = grey.shape
    b = min(block, rows, cols)
    nr, nc = rows // b, cols // b
    out = {"block": b, "blocks": nr * nc, "p95_over_p5": None, "direction": None, "top_over_bottom": None,
           "left_over_right": None}
    if nr * nc < 4:
        return dict(out, note="not measured: the region holds fewer than four blocks")
    means = grey[:nr * b, :nc * b].reshape(nr, b, nc, b).mean(axis=(1, 3))
    p95, p5 = (float(v) for v in np.percentile(means, [95, 5]))
    if p5 <= dark:  # X2-GLARER W1: no factor, but the share of blocks that no light reaches is judged
        return dict(out, note="not measured: the darkest blocks are at or near the black level",
                    dark_blocks=float(np.mean(means <= dark)))
    kr, kc = max(1, nr // 3), max(1, nc // 3)
    tb = float(means[:kr].mean() / means[-kr:].mean()) if nr >= 2 and means[-kr:].mean() > 0 else None
    lr = float(means[:, :kc].mean() / means[:, -kc:].mean()) if nc >= 2 and means[:, -kc:].mean() > 0 else None
    fall = {"top to bottom": tb, "bottom to top": 1 / tb if tb else None,
            "left to right": lr, "right to left": 1 / lr if lr else None}
    known = {k: v for k, v in fall.items() if v is not None}
    return dict(out, p95_over_p5=p95 / p5, top_over_bottom=tb, left_over_right=lr,
                direction=max(known, key=known.get) if known else None)


def region_stats(ch: Channels, region=None) -> dict:
    """Every number of one region (x, y, width, height on the planes' grid; the whole frame for None)."""
    rs, cs = clipcheck.window(region, ch.planes.shape)
    p = ch.planes[:, rs, cs]
    thr = ch.thresholds
    near = np.stack([p[c] >= thr[c] for c in range(len(thr))])
    per_colour = {name: float(np.mean(near[list(idx)].any(axis=0))) for name, idx in ch.colours.items()}
    any_flag = near.any(axis=0)
    hists = [np.bincount(p[c].ravel(), minlength=_LEVELS) for c in range(len(thr))]
    ends = stops_to_clipping(hists, ch.black, thr)
    channels = {}
    for c, label in enumerate(ch.labels):
        span, e = ch.white[c] - ch.black[c], ends[c]
        channels[label] = {
            "near_white": float(np.mean(near[c])), "at_white": float(np.mean(p[c] >= ch.white[c])),
            "median": (level_at(hists[c], 0.5) - ch.black[c]) / span, "bright_end": e["top"] / span,
            "stops_to_clipping": e["stops"], "stops_basis": e["basis"], "stops_at_least": e["at_least"],
            "stops_reference": None if e["reference"] is None else ch.labels[e["reference"]]}
    grey = p.astype(np.float32).mean(axis=0) - float(np.mean(ch.black))
    full_scale = float(np.mean(ch.white) - np.mean(ch.black))
    return {"x": cs.start, "y": rs.start, "width": cs.stop - cs.start, "height": rs.stop - rs.start,
            "cells": int(any_flag.size), "channels": channels, "colours": per_colour,
            "any": float(np.mean(any_flag)), "all": float(np.mean(near.all(axis=0))),
            "worst_colour": max(per_colour, key=per_colour.get),
            "clusters": clusters.describe(any_flag), "gradient": gradient(grey, dark=DARK_FRACTION * full_scale),
            "dark_share": float(np.mean(grey < DARK_FRACTION * full_scale)),
            "grey_median": float(np.median(grey)) / full_scale}
