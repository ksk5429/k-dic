"""Map panels and map figures: the reference image outside the lattice, one flat cell per valid point, the no-value
fill under every failed, masked or hole cell, the dot hatch below the negative threshold, marks by failure class,
the colour bar below, the scale bar(s) and the footer (spec 004 FR-008-FR-012, FR-016, FR-019-FR-023, FR-036, FR-048).

Provenance: written by the lane FIG builder from spec 004; paper5's field-map rules (flat cells without antialiasing
or resampling, an explicit no-value fill, dots on one side of a diverging map, `F5:lib/fields.py:9`, `:25-30`,
`:305-334`) and figkit's layout rules are re-implemented on matplotlib's object API (no pyplot); no third-party code.
Every printed number is a fact registered in `facts` (FR-031); the drawing prints only the facts' texts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kdic.figures import colormaps, fit, style
from kdic.figures.facts import Facts, fmt
from kdic.figures.legend import (  # noqa: F401  (moved to legend.py; their readers import them here)
    draw_legend, legend_cols, legend_height, legend_items, legend_shift,
)
from kdic.figures.quantities import MapData, label, number, scalebar, scales_differ

TOP, BOTTOM, GAP = 4.0, 3.0, 2.0                 # mm
Y_AXIS, RIGHT, V_BAR = 18.0, 4.0, 11.0           # y ticks and label; right margin; a vertical scale bar
X_AXIS, S_BAR, C_BAR_TICKS = 13.0, 8.0, 13.0     # x ticks and label; scale bar; colour-bar ticks and label
FOOT_LINE = 4.6                                  # mm per footer line at 10 pt
PT_PER_MM = 72 / 25.4
# The map's layers, rasterized and below the axis (zorder 1.5) and the spines (2.5), so that a PDF holds them as one
# raster with the PNG's pixels: as vector cells, a PDF viewer antialiases every cell edge and the reference image
# shows through the seams (FR-008, FR-010; seen on the T044 variants' PDFs). The marks (4) stay vector.
Z_REFERENCE, Z_CELLS, Z_NO_VALUE, Z_DOTS, Z_MARKS = 0.0, 0.25, 0.5, 0.75, 4.0


@dataclass(frozen=True)
class PanelBox:
    x: float                 # mm from the left
    y: float                 # mm from the top
    w: float
    map_w: float
    map_h: float
    vbar: bool
    cbar: bool
    pad: float = 0.0         # room above and below a map shorter than its y label (fit.label_room)

    @property
    def top(self) -> float:
        return self.y + self.pad

    @property
    def h(self) -> float:
        return self.map_h + 2 * self.pad + X_AXIS + S_BAR + (C_BAR_TICKS + style.COLOUR_BAR_H_MM if self.cbar else 0.0)


def panel_box(x: float, y: float, w: float, shape: tuple[int, int], cap_h: float, vbar: bool, cbar: bool) -> PanelBox:
    rows, cols = shape
    map_w = w - Y_AXIS - RIGHT - (V_BAR if vbar else 0.0)
    map_h = map_w * rows / cols
    if map_h > cap_h:
        map_h, map_w = cap_h, cap_h * cols / rows
    return PanelBox(x, y, w, map_w, map_h, vbar, cbar, fit.label_room(map_h))


class Canvas:
    """A figure of the template's width and a given height, placed in mm from the top-left corner."""

    def __init__(self, height_mm: float) -> None:
        self.w, self.h = style.CANVAS_W_MM, height_mm
        self.fig = style.new_figure(self.w, self.h)

    def axes(self, x: float, y: float, w: float, h: float, gid: str):
        ax = self.fig.add_axes((x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h))
        ax.set_gid(gid)
        for s in ax.spines.values():
            s.set_linewidth(style.LINE_PT)
        return ax

    def text(self, x: float, y: float, s: str, size: float = style.TEXT_PT, **kw):
        return self.fig.text(x / self.w, 1 - y / self.h, s, fontproperties=style.font(size), **kw)

    def width_mm(self, s: str, size: float = style.TEXT_PT) -> float:
        t = self.text(0, 0, s, size)
        w = t.get_window_extent(self.fig.canvas.get_renderer()).width / self.fig.dpi * 25.4
        t.remove()
        return w


def _ticks(ax, facts: Facts, p: str, axis: str, lo: float, hi: float, unit: str, length_mm: float, room) -> None:
    vals = fit.fitted_ticks(min(lo, hi), max(lo, hi), length_mm, axis, room)                # W10a, W11a, W12a
    texts = [facts.add(f"{p}{axis}_tick_{i}", v, unit, f"1-2-5 ticks over the {axis} extent") for i, v in
             enumerate(vals)]
    getattr(ax, f"set_{axis}ticks")(vals, labels=texts, fontproperties=style.font())


def _reference(ax, run, rows: int, cols: int) -> None:
    ref = run.reference
    if ref is None:
        return
    data = np.asarray(ref.data)
    top = ref.info.full_scale if ref.info.full_scale else float(np.nanmax(data)) or 1.0
    h, w = data.shape
    ax.imshow(data, cmap="gray", vmin=0.0, vmax=top, extent=(-0.5, w - 0.5, h - 0.5, -0.5), interpolation="nearest",
              resample=False, zorder=Z_REFERENCE, rasterized=True, gid="reference",
              alpha=None if style.REFERENCE_ALPHA == 1.0 else style.REFERENCE_ALPHA)


def _rects(md: MapData, mask: np.ndarray) -> list:
    """One rectangle per run of neighbouring marked cells in a row: the same area as one square per cell (hatches
    are aligned to the canvas, so the drawing is the same), with far fewer paths on a dense lattice."""
    xe, ye = md.grid.x_edges, md.grid.y_edges
    out = []
    for r in range(mask.shape[0]):
        m = np.concatenate(([False], mask[r], [False]))
        edges = np.flatnonzero(m[1:] != m[:-1])
        for c0, c1 in zip(edges[::2], edges[1::2]):
            out.append([(xe[c0], ye[r]), (xe[c1], ye[r]), (xe[c1], ye[r + 1]), (xe[c0], ye[r + 1])])
    return out


def _cells(ax, md: MapData, table) -> None:
    from matplotlib.collections import PolyCollection  # noqa: PLC0415
    from matplotlib.colors import ListedColormap, Normalize  # noqa: PLC0415
    xe, ye = md.grid.x_edges, md.grid.y_edges
    if md.kind == "status":
        conv = np.ma.masked_where(md.no_value, np.zeros(md.grid.shape))
        ax.pcolormesh(xe, ye, conv, cmap=ListedColormap([style.CONVERGED_GREY]), shading="flat", antialiased=False,
                      edgecolors="none", linewidth=0, zorder=Z_CELLS, rasterized=True, gid="cells")
    else:
        lo = -md.limit if md.kind == "diverging" else 0.0
        ax.pcolormesh(xe, ye, np.ma.masked_invalid(md.values), cmap=colormaps.mpl_colormap(table),
                      norm=Normalize(lo, md.limit, clip=False), shading="flat", antialiased=False, edgecolors="none",
                      linewidth=0, zorder=Z_CELLS, rasterized=True, gid="cells")
    fill = _rects(md, md.no_value)
    if fill:
        ax.add_collection(PolyCollection(fill, facecolors=style.NO_VALUE_GROUND, edgecolors="none", linewidths=0,
                                         hatch=style.NO_VALUE_PATTERN, hatchcolor=style.NO_VALUE_HATCH,
                                         antialiaseds=False, zorder=Z_NO_VALUE, rasterized=True, gid="no-value"))
    if md.threshold is not None:
        hatched = md.grid.put(md.hatched_points.astype(float)) == 1.0
        colours = colormaps.colour_of(table, md.values, -md.limit, md.limit)
        dark = colormaps.lightness(colours.reshape(-1, 3)).reshape(md.grid.shape) < 50
        for ink, mask, gid in ((style.DOT_INK_DARK, hatched & dark, "dots-dark"),
                               (style.DOT_INK_LIGHT, hatched & ~dark, "dots-light")):
            rects = _rects(md, mask)
            if rects:
                ax.add_collection(PolyCollection(rects, facecolors="none", edgecolors="none", linewidths=0,
                                                 hatch=style.DOT_PATTERN, hatchcolor=ink, antialiaseds=False,
                                                 zorder=Z_DOTS, rasterized=True, gid=gid))


def fmt_value(v: float) -> str:
    return fmt(number(v))


def mark_size(box: PanelBox, md: MapData, cols: int) -> float:
    cell_pt = box.map_w / cols * md.grid.step * PT_PER_MM
    return float(min(max(cell_pt * style.MARK_SCALE, style.MARK_MIN_PT), style.MARK_MAX_PT))


def _marks(ax, run, md: MapData, size: float) -> list[str]:
    drawn = []
    for cls, idx in md.marks.items():
        m = style.MARKS[cls]
        ax.plot(run.view.x[idx], run.view.y[idx], linestyle="none", marker=m.marker, markersize=size,
                markeredgecolor=m.ink, markerfacecolor="none", markeredgewidth=style.MARK_EDGE_PT, antialiased=False,
                zorder=Z_MARKS, gid=f"marks:{cls}")
        drawn.append(cls)
    if md.warned.size:                         # T8-FLAGS item 4: a value with a warning mark (D-167e)
        m = style.WARNING_MARK
        ax.plot(run.view.x[md.warned], run.view.y[md.warned], linestyle="none", marker=m.marker, markersize=size,
                markeredgecolor=m.ink, markerfacecolor="none", markeredgewidth=style.MARK_EDGE_PT, antialiased=False,
                zorder=Z_MARKS, gid="marks:warning")
        drawn.append("warning")
    return drawn


def _colourbar(cv: Canvas, ax_map, md: MapData, table, box: PanelBox, top: float, facts: Facts, p: str) -> None:
    from matplotlib.cm import ScalarMappable  # noqa: PLC0415
    from matplotlib.colors import Normalize  # noqa: PLC0415
    from matplotlib.patches import Rectangle  # noqa: PLC0415
    lo = -md.limit if md.kind == "diverging" else 0.0
    bar_w = box.map_w * style.COLOUR_BAR_W_FRAC
    left = box.x + Y_AXIS + ((box.map_w - bar_w) / 2 if style.COLOUR_BAR_CENTRED else 0.0)
    extend = "both" if md.kind == "diverging" else "max"
    left, bar_w = fit.colour_bar(left, bar_w, label(md.quantity, md.unit), box.x, box.w, Y_AXIS, RIGHT, extend)
    cax = cv.axes(left, top, bar_w, style.COLOUR_BAR_H_MM, f"{p}colour-bar")
    sm = ScalarMappable(norm=Normalize(lo, md.limit), cmap=colormaps.mpl_colormap(table))
    cb = cv.fig.colorbar(sm, cax=cax, orientation="horizontal", extend=extend, extendfrac=fit.EXTEND_FRAC)
    cb.outline.set_linewidth(style.LINE_PT)
    lim = facts.add(f"{p}colour_limit", number(md.limit), md.unit, md.limit_rule)
    vals = [-md.limit, -md.limit / 2, 0.0, md.limit / 2, md.limit] if md.kind == "diverging" else \
        [0.0, md.limit / 2, md.limit]
    widest = max(cv.width_mm(fmt_value(v)) for v in vals)
    if len(vals) * (widest + 3.0) > bar_w:                         # the half ticks would touch: limits and 0
        vals = vals[::2]
    texts = [lim if v == md.limit else facts.add(f"{p}cbar_tick_{i}", number(v), md.unit, "the colour limit times "
                                                 "-1, -1/2, 0, 1/2 or 1") for i, v in enumerate(vals)]
    cax.set_xticks(vals, labels=texts, fontproperties=style.font())
    cax.set_xlabel(label(md.quantity, md.unit), fontproperties=style.font(style.LABEL_PT))
    if md.threshold is not None:
        split = np.linspace(lo, md.limit, 257)
        centres = (split[:-1] + split[1:]) / 2
        dark = colormaps.lightness(np.asarray(table.rgb)) < 50
        for ink, sel in ((style.DOT_INK_DARK, dark), (style.DOT_INK_LIGHT, ~dark)):
            pick = np.flatnonzero(sel & (centres < md.threshold))
            if pick.size:
                x0, x1 = split[pick[0]], min(split[pick[-1] + 1], md.threshold)
                cax.add_patch(Rectangle((x0, 0), x1 - x0, 1, transform=cax.get_xaxis_transform(), facecolor="none",
                                        edgecolor="none", linewidth=0, hatch=style.DOT_PATTERN, hatchcolor=ink,
                                        antialiased=False, zorder=3))


def _scalebars(cv: Canvas, run, box: PanelBox, top: float, facts: Facts, p: str, rows: int, cols: int) -> None:
    from matplotlib.lines import Line2D  # noqa: PLC0415
    s = run.scale
    sx = None if s is None else s.px_per_mm_x
    px, mm = scalebar(cols, sx)
    sax = cv.axes(box.x + Y_AXIS, top, box.map_w, S_BAR - GAP, f"{p}scale-bar")
    sax.set_xlim(-0.5, cols - 0.5)
    sax.set_ylim(0, 1)
    sax.set_axis_off()
    px_t = facts.add(f"{p}scalebar_px", number(px), "px", "mm length times px_per_mm_x" if mm else "1-2-5 length")
    text = f"{px_t} px"
    if mm is not None:
        text = f"{facts.add(f'{p}scalebar_mm', mm, 'mm', 'largest 1-2-5 not above 0.2 of the width')} mm ({text})"
    sax.add_line(Line2D([-0.5, -0.5 + px], [0.5, 0.5], color=style.INK, linewidth=1.5, solid_capstyle="butt"))
    sax.text(-0.5 + px + cols * 0.02, 0.5, text, va="center", ha="left", fontproperties=style.font())
    if not scales_differ(s):
        return
    pyy, mmy = scalebar(rows, s.px_per_mm_y)
    vax = cv.axes(box.x + Y_AXIS + box.map_w + GAP, box.top, V_BAR - GAP, box.map_h, f"{p}scale-bar-y")
    vax.set_ylim(rows - 0.5, -0.5)
    vax.set_xlim(0, 1)
    vax.set_axis_off()
    ty = (f"{facts.add(f'{p}scalebar_y_mm', mmy, 'mm', 'largest 1-2-5 not above 0.2 of the height')} mm "
          f"({facts.add(f'{p}scalebar_y_px', number(pyy), 'px', 'mm length times px_per_mm_y')} px)")
    vax.add_line(Line2D([0.1, 0.1], [-0.5, -0.5 + pyy], color=style.INK, linewidth=1.5, solid_capstyle="butt"))
    vax.text(0.3, -0.5, ty, rotation=90, va="top", ha="left", fontproperties=style.font())



def map_panel(cv: Canvas, run, md: MapData, box: PanelBox, facts: Facts, p: str = "", nxt=None) -> object:
    """One map, its axes, colour bar and scale bar(s) in `box`, x room to `nxt(ax)` (W12a); returns the map axes."""
    rows, cols = run.image_shape
    table = colormaps.table_for(md.kind) if md.kind != "status" else None
    ax = cv.axes(box.x + Y_AXIS, box.top, box.map_w, box.map_h, f"{p}map")
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)
    for k, v in (("x_min", -0.5), ("x_max", cols - 0.5), ("y_min", -0.5), ("y_max", rows - 0.5)):
        facts.add(f"{p}{k}", v, "px", "the image extent (staging.original_shape)")
    _reference(ax, run, rows, cols)
    _cells(ax, md, table)
    _marks(ax, run, md, mark_size(box, md, cols))
    _ticks(ax, facts, p, "x", -0.5, cols - 0.5, "px", box.map_w, fit.canvas_room(ax, "x", nxt and nxt(ax)))
    _ticks(ax, facts, p, "y", -0.5, rows - 0.5, "px", box.map_h, fit.canvas_room(ax, "y"))
    ax.set_xlabel(fit.X_LABEL, fontproperties=style.font(style.LABEL_PT))
    ax.set_ylabel(fit.Y_LABEL, fontproperties=style.font(style.LABEL_PT))
    below = box.top + box.map_h + X_AXIS
    first = style.COLOUR_BAR_FIRST and box.cbar                      # the colour bar right under the x axis
    _scalebars(cv, run, box, below + (style.COLOUR_BAR_H_MM + C_BAR_TICKS if first else 0.0), facts, p, rows, cols)
    if box.cbar:
        _colourbar(cv, ax, md, table, box, below if first else below + S_BAR, facts, p)
    return ax


def wrap_footer(cv: Canvas, segments: list[str]) -> list[str]:
    width = cv.w - 2 * 5.0
    if style.FOOTER_COMPACT:
        return compact_footer(cv, segments, width)
    lines: list[str] = []
    for seg in segments:
        if style.FOOTER_PACKED and lines and cv.width_mm(lines[-1] + " | " + seg) <= width:
            lines[-1] = lines[-1] + " | " + seg
        else:
            lines.append(seg)
    return lines


def compact_footer(cv: Canvas, segments: list[str], width: float) -> list[str]:
    """The footer's layout (FR-036, at most seven lines; D-95a, D-97a): the name and label line, joined with the
    verification line only when both fit whole (FR-036: read from the run's record, never retyped); the run line with
    "drawn by K-DIC <version>"; the record line; the condition statements on one line. A line wider than `width`
    wraps at a space (FR-040: the type floor kept, nothing leaves the canvas). Every item stays, verbatim, in this
    order."""
    label, verification, run_line, record, *rest = segments          # style.footer_segments, then the extras
    drawn = rest[:1] if rest and rest[0].startswith("drawn by K-DIC ") else []
    conditions = rest[len(drawn):]

    def pair(a: str, b: str) -> list[str]:
        return [f"{a} | {b}"] if cv.width_mm(f"{a} | {b}") <= width else [a, b]

    lines = pair(label, verification) + (pair(run_line, drawn[0]) if drawn else [run_line]) + [record]
    lines += [" | ".join(conditions)] if conditions else []
    return [part for line in lines for part in _wrap_at_spaces(cv, line, width)]


def _wrap_at_spaces(cv: Canvas, text: str, width: float) -> list[str]:
    if cv.width_mm(text) <= width:
        return [text]
    words: list[str] = []
    for w in text.split(" "):                                        # a separator stays at the end of its line
        if w == "|" and words:
            words[-1] += " |"
        else:
            words.append(w)
    lines: list[str] = []
    for w in words:
        if lines and cv.width_mm(f"{lines[-1]} {w}") <= width:
            lines[-1] = f"{lines[-1]} {w}"
        else:
            lines.append(w)
    return lines


def draw_footer(cv: Canvas, lines: list[str], top: float) -> None:
    if style.FOOTER_RULE_PT > 0:
        from matplotlib.lines import Line2D  # noqa: PLC0415
        y = 1 - (top - 1.0) / cv.h
        cv.fig.add_artist(Line2D([5.0 / cv.w, 1 - 5.0 / cv.w], [y, y], transform=cv.fig.transFigure, color=style.INK,
                                 linewidth=style.FOOTER_RULE_PT, solid_capstyle="butt", gid="footer-rule"))
    for i, line in enumerate(lines):
        cv.text(5.0, top + i * FOOT_LINE, line, va="top", ha="left")


def footer_height(n_lines: int) -> float:
    return n_lines * FOOT_LINE + GAP


def map_figure(run, md: MapData, facts: Facts, footer: list[str]):
    """A single map: the panel, the legend of what it draws, and the footer (FR-036)."""
    rows, cols = run.image_shape
    handles, labels = legend_items([md], facts, [""])
    shift = legend_shift([labels])
    box = panel_box(0.0, TOP + shift, style.CANVAS_W_MM, (rows, cols), 120.0, scales_differ(run.scale),
                    md.kind != "status")
    lines = wrap_footer(Canvas(20.0), footer)
    below = 0.0 if shift else legend_height(labels)
    cv = Canvas(TOP + shift + box.h + below + footer_height(len(lines)) + BOTTOM)
    map_panel(cv, run, md, box, facts)
    draw_legend(cv, handles, labels, TOP if shift else TOP + box.h)
    draw_footer(cv, lines, TOP + shift + box.h + below)
    return cv.fig
