"""Text that fits a strip-shaped map (spec 004 FR-040: no text may overlap other text or leave the canvas; verify
round 4, W7). The map takes the image's shape (FR-008), so an image of 7.5 : 1 or wider gives a map a few mm high,
and one of 1 : 3 or narrower a map a few cm wide. On such a map the 1-2-5 ticks take a coarser 1-2-5 step until
neighbouring labels stand at least a space apart, the panel keeps room above and below the map for its y label, and
a colour bar whose label would leave the panel takes the label's width. An x tick label that would pass the canvas
edge is left out: on camera frame sizes such as 2012 x 3012 the last tick stands a few px inside the map's right end
(verify round 6, W10a). So is a y tick label whose width, with the y label beside it, would pass the canvas's left
edge: on an image 10000 px tall or more the five-digit labels pushed the y label out (verify round 7, W11a). A
left-hand panel's x room ends at the next panel's y label, not at the canvas edge: on a short map 10001 px wide its
end label reached into that label (verify round 8, W12a). A map
at least as high as its y label (27.8 mm), whose ticks and colour-bar label fit, keeps its layout to the byte.

Provenance: written by the lane FIG builder from spec 004 and the verifier's strip probe (plans/logs/FIG.md, "Review
round 4"); no third-party code.
"""
from __future__ import annotations

import functools
import math

from kdic.figures import style
from kdic.figures.facts import fmt
from kdic.figures.quantities import ticks

X_LABEL, Y_LABEL = "Position x (px)", "Position y (px)"
EXTEND_FRAC = 0.05            # a colour bar's extension triangle, as a fraction of its inner part (matplotlib's default)


@functools.cache
def text_mm(text: str, size: float = style.TEXT_PT) -> tuple[float, float]:
    """Width and height in mm of `text` drawn upright at `size` in the template's font."""
    fig = style.new_figure(20.0, 20.0)
    box = fig.text(0, 0, text, fontproperties=style.font(size)).get_window_extent(fig.canvas.get_renderer())
    return box.width / fig.dpi * 25.4, box.height / fig.dpi * 25.4


def fitted_ticks(lo: float, hi: float, length_mm: float, axis: str, room=(math.inf, math.inf)) -> list:
    """quantities.ticks over [lo, hi] (n = 6), or with a coarser 1-2-5 step (n = 5 to 1) while two neighbouring tick
    labels on an axis `length_mm` long would stand less than a space apart; if none fits, the first tick alone.
    Along x a label takes its width, along y its height, and an x label, centred on its tick, that would reach more
    than `room` mm (left, right) beyond the axis' ends, to the canvas edges or the next panel's y label, is left out
    (W10a, W12a); a y label wider than
    `room[0]` mm (canvas_room(ax, "y")) is left out (W11a)."""
    space, per_unit = text_mm(" ")[0], length_mm / (hi - lo)
    vals: list = []
    for n in range(6, 0, -1):
        vals = ticks(lo, hi, n)
        size = [text_mm(fmt(v))[0 if axis == "x" else 1] for v in vals]
        if all((b - a) * per_unit >= (sa + sb) / 2 + space for a, b, sa, sb in zip(vals, vals[1:], size, size[1:])):
            break
    else:
        vals = vals[:1]
    if axis == "y":
        return [v for v in vals if text_mm(fmt(v))[0] <= room[0]]
    return [v for v in vals
            if min((v - lo) * per_unit + room[0], (hi - v) * per_unit + room[1]) >= text_mm(fmt(v))[0] / 2]


def y_pad_mm(ax) -> float:
    """The mm from a y axis to its tick labels' right edges (the tick and its pad) plus the label pad."""
    tick = ax.yaxis.get_major_ticks()[0]
    return (tick.get_tick_padding() + tick.get_pad() + ax.yaxis.labelpad) * 25.4 / 72


def canvas_room(ax, axis: str = "x", right_end: float | None = None) -> tuple[float, float]:
    """The room in mm from an axes' left and right ends to the canvas edges, as placed; on the right, to `right_end`
    (mm from the canvas's left edge) when given: the next panel's y label (label_left; verify round 8, W12a). For "y",
    the first number is the room its tick labels have: the left room less the tick, its pad, the label pad and the y
    label (W11a)."""
    box, width = ax.get_position(original=True), ax.figure.get_figwidth() * 25.4
    left, right = box.x0 * width, (1 - box.x1) * width if right_end is None else right_end - box.x1 * width
    if axis == "x":
        return left, right
    return left - y_pad_mm(ax) - text_mm(Y_LABEL, style.LABEL_PT)[1], right


def label_left(ax, x0: float, values, label: str) -> float:
    """The mm from the canvas's left edge to the left edge of the y label `label` of a panel whose axes start `x0` mm
    from it, with y tick labels at `values`: matplotlib sets the label a label pad left of its widest tick label.
    A left-hand panel's x room ends there (verify round 8, W12a); `ax` gives the template's tick and label pads."""
    widest = max((text_mm(fmt(v))[0] for v in values), default=0.0)
    return x0 - y_pad_mm(ax) - widest - text_mm(label, style.LABEL_PT)[1]


def map_label_left(ax, x0: float, rows: int, map_h: float) -> float:
    """label_left of a map panel whose axes start `x0` mm from the canvas's left edge, `map_h` mm high over an image
    `rows` px tall: its y ticks as draw_map fits them (W11a)."""
    room = x0 - y_pad_mm(ax) - text_mm(Y_LABEL, style.LABEL_PT)[1]
    return label_left(ax, x0, fitted_ticks(-0.5, rows - 0.5, map_h, "y", (room, math.inf)), Y_LABEL)


def label_room(map_h: float) -> float:
    """The room above and below a map shorter than its y label, which is centred on the map (0 otherwise)."""
    return max(0.0, (text_mm(Y_LABEL, style.LABEL_PT)[0] - map_h) / 2)


def colour_bar(left: float, width: float, label: str, panel_x: float, panel_w: float, inset: float,
               right: float, extend: str = "neither") -> tuple[float, float]:
    """The colour bar's left edge and width as placed, unless its label, centred on the drawn bar, would leave the
    panel; then from the map's left edge (`panel_x + inset`), as wide as the label, inside the panel's right margin.
    A bar with extension triangles (`extend` "min", "max" or "both") is drawn on 1 / (1 + EXTEND_FRAC per triangle)
    of its axes, the lower triangle's share from the left (matplotlib's colorbar locator), and its label is centred
    there: with one triangle, left of the axes' centre (verify round 5, W9a)."""
    lab = text_mm(label, style.LABEL_PT)[0]
    lo, hi = (EXTEND_FRAC if extend in ("both", side) else 0.0 for side in ("min", "max"))
    centre = left + width * (lo + 0.5) / (1 + lo + hi)
    if panel_x <= centre - lab / 2 and centre + lab / 2 <= panel_x + panel_w:
        return left, width
    return panel_x + inset, min(max(width, lab), panel_w - inset - right)
