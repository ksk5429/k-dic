"""Positions under a crop: the member gives every position in full-frame pixels (spec 003 FR-013, FR-033; contract
§4.4, §7; F9).

Provenance: written by lane PREP builder A from spec 003 and its contract (specification level); no third-party
code. `crop_refusals` names every ROI, point, line, band or seed position that leaves the crop and every lattice,
line or band whose spacing the crop offset is not a whole multiple of (the engine anchors a lattice at column and
row 0 of the analysed image, a line or band at column 0), with the nearest offsets that are. `shift_settings` moves
the positions by (dx, dy) and nothing else: by (-x0, -y0) for the analysis, by (x0, y0) back to the full frame.
`full_frame_settings` keeps every op (Table 6.2 lists them); `requested_settings` is the member's form that K-DIC
writes (fix round 2, T076): without the `preprocess` and `crop` ops, so it joins again to the analysed settings.

Settings that carry a crop op say which frame their positions are in (lead ruling, fix round 3): the crop op of the
settings holds `positions_frame`, "full" (full-frame pixels) or "analysed" (pixels of the cropped image). K-DIC
writes it whenever it writes such settings ("analysed" for the settings it joins, "full" for Table 6.2's), and a crop
op without it is refused (`preprocessing settings`), never read in one frame by inference. The frames and the record
list the crop op as the image operation, without `positions_frame` (`bare`). The analysis and the results writer
read positions in the cropped image, so they take only settings declared "analysed" (`analysed_refusals`; fix
round 4, T093, PREP-W10).
"""
from __future__ import annotations

import dataclasses

from kdic.image.preprocess_errors import R_CROP, R_SETTINGS, raise_refusals
from kdic.settings import ROI, AnalysisSettings, ImageOp, Mask, PointSet

FRAME_KEY = "positions_frame"
FRAMES = ("full", "analysed")              # full-frame pixels; pixels of the cropped (analysed) image
_FIX = "draw the crop around every position, or move the position inside the crop"
_FIX_DECLARE = ('declare positions_frame in the crop op: "full" when the positions are full-frame pixels, '
                '"analysed" when they are pixels of the cropped image')
_FIX_ANALYSED = ("pass the settings through preprocess_settings with the prepared series: it moves full-frame "
                 'positions into the crop and declares positions_frame = "analysed"')
_FIX_ONE_CROP = "keep one crop op, the prepared series' own, declaring the frame of the positions"


def _inside(x: float, y: float, crop) -> bool:
    x0, y0, w, h = crop
    return x0 <= x <= x0 + w - 1 and y0 <= y <= y0 + h - 1


def _nearest(offset: int, spacing: int) -> str:
    low = offset // spacing * spacing
    return f"{low} or {low + spacing}"


def crop_refusals(settings: AnalysisSettings, crop, *, frame: str = "full-frame px") -> list:
    x0, y0, w, h = crop
    bad = []
    roi = settings.roi
    if roi is not None and roi.kind == "rectangle":
        rx, ry, rw, rh = roi.rect
        if not (_inside(rx, ry, crop) and _inside(rx + rw - 1, ry + rh - 1, crop)):
            bad.append((R_CROP, f"the ROI rectangle {roi.rect} ({frame}) leaves the crop {tuple(crop)}", _FIX))
    if roi is not None and roi.kind == "polygon":
        out = [v for v in roi.vertices if not _inside(*v, crop)]
        if out:
            bad.append((R_CROP, f"ROI polygon vertices {out} leave the crop {tuple(crop)}", _FIX))
    p = settings.points
    if p.kind == "points":
        out = [c for c in p.coords if not _inside(*c, crop)]
        if out:
            bad.append((R_CROP, f"points {out} leave the crop {tuple(crop)}", _FIX))
    else:
        axes = (("x0", x0), ("y0", y0)) if p.kind == "lattice" else (("x0", x0),)
        for name, offset in axes:
            if offset % p.spacing:
                bad.append((R_CROP, f"the crop's {name} = {offset} is not a whole multiple of the {p.kind} spacing "
                            f"{p.spacing} px, so every point would move",
                            f"use {name} = {_nearest(offset, p.spacing)}"))
        if p.kind in ("line", "band"):
            half = p.m if p.kind == "band" else 0
            if p.row - half < y0 or p.row + half > y0 + h - 1:
                bad.append((R_CROP, f"the {p.kind} at row {p.row}" + (f" +- {half}" if half else "")
                            + f" leaves the crop rows {y0}..{y0 + h - 1}", _FIX))
    out = [s for s in settings.seeding.positions if not _inside(*s, crop)]
    if out:
        bad.append((R_CROP, f"seed positions {out} leave the crop {tuple(crop)}", _FIX))
    return bad


def _xy(pts, dx, dy) -> tuple:
    return tuple((x + dx, y + dy) for x, y in pts)


def shift_settings(settings: AnalysisSettings, dx: int, dy: int) -> AnalysisSettings:
    """The same settings with every position moved by (dx, dy) px; lattice spacings are unchanged."""
    if dx == 0 and dy == 0:
        return settings
    roi = settings.roi
    if roi is not None and roi.kind == "rectangle":
        roi = ROI.rectangle(roi.rect[0] + dx, roi.rect[1] + dy, roi.rect[2], roi.rect[3])
    elif roi is not None and roi.kind == "polygon":
        roi = ROI.polygon(_xy(roi.vertices, dx, dy))
    p = settings.points
    if p.kind == "points":
        p = PointSet("points", coords=_xy(p.coords, dx, dy))
    elif p.kind in ("line", "band"):
        p = dataclasses.replace(p, row=p.row + dy)
    masks = tuple(m if not m.vertices else Mask(m.kind, vertices=_xy(m.vertices, dx, dy)) for m in settings.masks)
    seeding = dataclasses.replace(settings.seeding, positions=_xy(settings.seeding.positions, dx, dy))
    return dataclasses.replace(settings, roi=roi, points=p, masks=masks, seeding=seeding)


def bare(op: ImageOp) -> ImageOp:
    """The op as an image operation: a crop op without the settings' `positions_frame` (as the frames and the
    record list it); any other op unchanged."""
    p = dict(op.params)
    if op.kind != "crop" or FRAME_KEY not in p:
        return op
    del p[FRAME_KEY]
    return ImageOp("crop", p)


def declare(settings: AnalysisSettings, frame: str) -> AnalysisSettings:
    """The settings with their crop op declaring `frame` ("full" or "analysed"); without a crop op, unchanged."""
    if frame not in FRAMES:
        raise ValueError(f"positions_frame must be one of {FRAMES}, got {frame!r}")
    ops = tuple(ImageOp("crop", {**dict(bare(op).params), FRAME_KEY: frame}) if op.kind == "crop" else op
                for op in settings.image_filtering)
    return dataclasses.replace(settings, image_filtering=ops)


def _crop_words(p: dict) -> str:
    frame = f"positions_frame = {p[FRAME_KEY]!r}" if FRAME_KEY in p else "no positions_frame"
    return f"x0 {p['x0']}, y0 {p['y0']}, width {p['width']}, height {p['height']}, {frame}"


def frame_refusals(settings: AnalysisSettings) -> list:
    """A crop op that declares no positions frame, or one other than "full" and "analysed": refused, because the
    positions would otherwise be read in one frame by inference (lead ruling, fix round 3). Settings with more than
    one crop op are refused too, whatever they declare: a preparation has one crop, and a reader would take the first
    declaration (lead ruling 30 (b))."""
    crops = [dict(op.params) for op in settings.image_filtering if op.kind == "crop"]
    if len(crops) > 1:
        times = "twice" if len(crops) == 2 else f"{len(crops)} times"
        return [(R_SETTINGS, f"the settings list {len(crops)} crop ops ({'; '.join(map(_crop_words, crops))}), so "
                 f"the crop and the frame of their positions are stated {times}", _FIX_ONE_CROP)]
    for op in settings.image_filtering:
        p = dict(op.params)
        if op.kind == "crop" and p.get(FRAME_KEY) not in FRAMES:
            how = ("declare no positions_frame" if FRAME_KEY not in p
                   else f"declare positions_frame = {p[FRAME_KEY]!r}")
            return [(R_SETTINGS, f"the settings list the crop (x0 {p['x0']}, y0 {p['y0']}, width {p['width']}, "
                     f"height {p['height']}) and {how}, so the frame of their positions (full-frame pixels or "
                     "pixels of the cropped image) is not stated", _FIX_DECLARE)]
    return []


def analysed_refusals(settings: AnalysisSettings) -> list:
    """Settings handed to the analysis (the engine's C4 check) or to the results writer: the engine reads positions
    in the analysed (cropped) image, so a crop op must declare "analysed". One declaring "full" is refused, because
    its positions would be read off by the crop offset; one declaring none or another value as `frame_refusals`
    refuses it (contract §1.2, §7; fix round 4, T093, PREP-W10)."""
    bad = frame_refusals(settings)
    for op in () if bad else settings.image_filtering:
        p = dict(op.params)
        if op.kind == "crop" and p[FRAME_KEY] != "analysed":
            return [(R_SETTINGS, f"the settings list the crop (x0 {p['x0']}, y0 {p['y0']}, width {p['width']}, "
                     f"height {p['height']}) and declare positions_frame = {p[FRAME_KEY]!r}, so their positions are "
                     "full-frame pixels, while the analysis and the results file read positions in the cropped "
                     f"image, where they would lie off by the crop offset ({p['x0']}, {p['y0']})", _FIX_ANALYSED)]
    return bad


def positions_frame(settings: AnalysisSettings) -> str | None:
    """"full" or "analysed" as the settings' crop op declares it; None without a crop op; refused otherwise."""
    raise_refusals(frame_refusals(settings))
    return next((dict(op.params)[FRAME_KEY] for op in settings.image_filtering if op.kind == "crop"), None)


def full_frame_settings(settings: AnalysisSettings) -> AnalysisSettings:
    """The settings with every position in full-frame pixels (analysed positions moved back by the crop op's
    (x0, y0)), every op kept and the crop op declaring "full": what every report's Table 6.2 renders (FR-013; T067)."""
    crop = crop_of(settings.image_filtering)
    if crop is None:
        return settings
    moved = settings if positions_frame(settings) == "full" else shift_settings(settings, crop[0], crop[1])
    return declare(moved, "full")


def requested_settings(settings: AnalysisSettings) -> AnalysisSettings:
    """The member's form of analysed settings, as a results file's `parameters.requested`, report.json
    `settings_requested` and the report's Settings block give them: every position in full-frame pixels and no
    `preprocess` or `crop` op (the reader's conversions and row C4 kept), so that `preprocess_settings` of it and
    the same series gives the analysed settings again (FR-013, FR-033; T076, PREP-W6). Without a crop, the
    settings themselves (contract §7)."""
    crop = crop_of(settings.image_filtering)
    if crop is None:
        return settings
    full = positions_frame(settings) == "full"
    keep = tuple(op for op in settings.image_filtering if op.kind not in ("preprocess", "crop"))
    member = dataclasses.replace(settings, image_filtering=keep)
    return member if full else shift_settings(member, crop[0], crop[1])


def crop_of(ops) -> tuple[int, int, int, int] | None:
    """The (x0, y0, width, height) of the crop op in an image-filtering list, if any."""
    for op in ops:
        if op.kind == "crop":
            p = dict(op.params)
            return p["x0"], p["y0"], p["width"], p["height"]
    return None
