"""Figures of several panels: the summary figure (Story 5: (a) u, (b) v, (c) strain or status, (d) the horizontal
cut) and the floor figure (Story 3: u and v of a static frame minus their means, and the strains when computed)
(spec 004 FR-028, FR-044).

Provenance: written by the lane FIG builder from spec 004; panel letters at 12 pt in reading order and the
multi-panel caption form follow the author's rules (STY2:407-414; `42:INSPECTION_GUIDE.md` panel-label row),
re-implemented; no third-party code.
"""
from __future__ import annotations

from kdic.figures import fit, style
from kdic.figures.draw_cut import CUT_BELOW, CUT_H, CUT_LEFT, CutPanel, cut_legend, cut_panel, limits
from kdic.figures.draw_map import (
    BOTTOM, GAP, TOP, Y_AXIS, Canvas, draw_footer, draw_legend, footer_height, legend_height, legend_items,
    legend_shift, map_panel, panel_box, wrap_footer,
)
from kdic.figures.facts import Facts
from kdic.figures.quantities import scales_differ

LETTERS = "abcde"


def _letter(cv: Canvas, x: float, y: float, i: int) -> None:
    cv.text(x + 1.0, y - 2.5, f"({LETTERS[i]})", size=style.PANEL_PT, va="bottom", ha="left")


def summary_boxes(run, maps: list) -> list:
    """The map panels' boxes of the summary figure (two per row, half the canvas wide); y is set when drawn."""
    half = style.CANVAS_W_MM / 2
    return [panel_box(half * (i % 2), 0.0, half, run.image_shape, 62.0, scales_differ(run.scale), md.kind != "status")
            for i, md in enumerate(maps)]


def floor_boxes(floor, maps: list) -> list[list]:
    """The map panels' boxes of the floor figure, row by row (two per row, half the canvas wide)."""
    w = style.CANVAS_W_MM / 2
    return [[panel_box(w * i, 0.0, w, floor.image_shape, 62.0, scales_differ(floor.scale), True)
             for i in range(len(maps[r:r + 2]))] for r in range(0, len(maps), 2)]


def summary_figure(run, maps: list, cut: CutPanel, facts: Facts, footer: list[str]):
    """(a), (b), (c) maps and (d) the horizontal cut, two per row."""
    rows, cols = run.image_shape
    half = style.CANVAS_W_MM / 2
    vbar = scales_differ(run.scale)
    boxes = summary_boxes(run, maps)
    row1 = max(b.h for b in boxes[:2])
    row2 = max(boxes[2].h, CUT_H + CUT_BELOW)
    prefixes = [f"{LETTERS[i]}." for i in range(len(maps))]
    legend = legend_items(maps, facts, prefixes)
    series = cut_legend([CutPanel(cut.letter, cut.distance, cut.series, {}, cut.unit, cut.ylabel,
                                  cut.drawn_distance)], facts)
    lines = wrap_footer(Canvas(20.0), footer)
    shift = legend_shift([legend[1], series[1]])
    y1, y2 = TOP + 5.0 + shift, TOP + 5.0 + shift + row1 + 6.0
    legends = 0.0 if shift else legend_height(legend[1]) + legend_height(series[1])
    cv = Canvas(y2 + row2 + GAP + legends + footer_height(len(lines)) + BOTTOM)
    cut_ticks = limits(cut.series)[2]
    nxt = [lambda ax, b=boxes[1]: fit.map_label_left(ax, b.x + Y_AXIS, rows, b.map_h), None,
           lambda ax: fit.label_left(ax, half + CUT_LEFT, cut_ticks, cut.ylabel)]          # W12a
    for i, (md, box) in enumerate(zip(maps, boxes)):
        y = y1 if i < 2 else y2
        map_panel(cv, run, md, panel_box(box.x, y, half, (rows, cols), 62.0, vbar, box.cbar), facts, prefixes[i],
                  nxt[i])
        _letter(cv, box.x, y, i)
    cut_panel(cv, half, y2, half, cut, facts, "d.")
    _letter(cv, half, y2, 3)
    top = TOP if shift else y2 + row2 + GAP
    draw_legend(cv, *legend, top)
    draw_legend(cv, *series, top + legend_height(legend[1]))
    draw_footer(cv, lines, y2 + row2 + GAP + legends)
    return cv.fig


def floor_figure(floor, maps: list, facts: Facts, footer: list[str]):
    """(a) u and (b) v minus their means; (c)-(e) the strains minus theirs, when computed (FR-028)."""
    rows, cols = floor.image_shape
    vbar = scales_differ(floor.scale)
    boxes = floor_boxes(floor, maps)
    widths = [style.CANVAS_W_MM / 2 for _ in boxes]
    prefixes = [f"{LETTERS[i]}." for i in range(len(maps))]
    handles = legend_items(maps, facts, prefixes)
    lines = wrap_footer(Canvas(20.0), footer)
    heights = [max(b.h for b in row) for row in boxes]
    shift = legend_shift([handles[1]])
    below = 0.0 if shift else legend_height(handles[1])
    cv = Canvas(TOP + 5.0 + shift + sum(h + 6.0 for h in heights) + below + footer_height(len(lines)) + BOTTOM)
    y, n = TOP + 5.0 + shift, 0
    for row, h, w in zip(boxes, heights, widths):
        for j, box in enumerate(row):
            nxt = None if j + 1 == len(row) else \
                lambda ax, b=row[j + 1]: fit.map_label_left(ax, b.x + Y_AXIS, rows, b.map_h)    # W12a
            map_panel(cv, floor, maps[n], panel_box(box.x, y, w, (rows, cols), 62.0, vbar, True), facts,
                      prefixes[n], nxt)
            _letter(cv, box.x, y, n)
            n += 1
        y += h + 6.0
    draw_legend(cv, *handles, TOP if shift else y)
    draw_footer(cv, lines, y + below)
    return cv.fig
