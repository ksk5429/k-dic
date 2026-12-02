"""Line-cut and profile panels: the run's own values against the distance along a line, a gap and a mark at every
failed point, and, with a floor, a band of +-3 sigma of each component's own floor (spec 004 FR-024-FR-026).

Provenance: written by the lane FIG builder from spec 004; the "no interpolation, gaps as gaps" rule is the Analyse
screen's and the harness's (`kdic_gui/.../model/fields.py:141-156`; `validation/harness/.../figures.py:4-8`),
re-implemented; no third-party code. Every printed number is a fact (FR-031). `path.simplify` is off (style.rc), so
no vertex of a cut is dropped. The curve and the band are drawn at `drawn_distance`, which adds a NaN at every lattice
node without a point on the line, so neither bridges a hole (review round 1, B1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from kdic.figures import fit, style
from kdic.figures.draw_map import BOTTOM, GAP, TOP, Canvas, draw_footer, footer_height, wrap_footer
from kdic.figures.facts import Facts
from kdic.figures.quantities import nice_ceil, number, ticks

CUT_H, CUT_BELOW, RIGHT, CUT_LEFT = 52.0, 14.0, 6.0, 26.0
BAND_K = 3                         # SFIG.floor_band_k (D-24)


@dataclass(frozen=True)
class Series:
    key: str                       # "u", "v", "exx", ...
    label: str                     # "u (px)"
    values: np.ndarray             # at the cut's points (the plotted data); NaN at a failed point
    drawn: np.ndarray              # at CutPanel.drawn_distance: also NaN at a lattice node without a point (B1)
    sigma: float | None = None     # the band's sigma in the series' unit, or None


@dataclass(frozen=True)
class CutPanel:
    letter: str                    # "(a)" or "" for a single panel
    distance: np.ndarray           # of the cut's points
    series: tuple[Series, ...]
    marks: dict                    # failure class -> distances of the failed points on the line
    unit: str                      # the values' unit
    ylabel: str                    # words, symbols and unit, e.g. "Displacement u, v (px)"
    drawn_distance: np.ndarray     # the cut's points and the nodes without a point (cuts.with_missing_nodes)


def _limits(series, facts: Facts, p: str, unit: str) -> tuple[float, float, list]:
    lo2, hi2, yt = limits(series)
    facts.add(f"{p}value_min", lo2, unit, "the 1-2-5 tick at or below the smallest value (band included)")
    facts.add(f"{p}value_max", hi2, unit, "the 1-2-5 tick at or above the largest value (band included)")
    return lo2, hi2, yt


def limits(series) -> tuple[float, float, list]:
    """The value axis' ends and ticks of a cut panel over `series` (band included)."""
    lo, hi = math.inf, -math.inf
    for s in series:
        v = s.values[np.isfinite(s.values)]
        if v.size:
            w = BAND_K * s.sigma if s.sigma is not None else 0.0
            lo, hi = min(lo, float(v.min()) - w), max(hi, float(v.max()) + w)
    if not math.isfinite(lo):
        lo, hi = -1.0, 1.0
    if hi - lo == 0:
        lo, hi = lo - 1.0, hi + 1.0
    step = nice_ceil((hi - lo) / 5)
    lo2, hi2 = number(round(math.floor(lo / step) * step, 12)), number(round(math.ceil(hi / step) * step, 12))
    return lo2, hi2, ticks(lo2, hi2, 5)


def cut_panel(cv: Canvas, x: float, y: float, w: float, panel: CutPanel, facts: Facts, p: str) -> object:
    from matplotlib.transforms import blended_transform_factory  # noqa: PLC0415
    ax_w = w - CUT_LEFT - RIGHT
    ax = cv.axes(x + CUT_LEFT, y, ax_w, CUT_H, f"{p}cut")
    length = float(panel.distance.max()) if panel.distance.size else 1.0
    end = number(length) if length > 0 else 1
    facts.add(f"{p}distance_max", end, "px", "the largest distance along the line of a point it takes")
    ax.set_xlim(0, end)
    vals = fit.fitted_ticks(0, end, ax_w, "x")                 # a space apart, as a map's (W9b, FR-040)
    ax.set_xticks(vals, labels=[facts.add(f"{p}x_tick_{i}", v, "px", "1-2-5 ticks over the distance")
                                for i, v in enumerate(vals)], fontproperties=style.font())
    lo, hi, yt = _limits(panel.series, facts, p, panel.unit)
    ax.set_ylim(lo, hi)
    ax.set_yticks(yt, labels=[facts.add(f"{p}y_tick_{i}", v, panel.unit, "1-2-5 ticks over the values")
                              for i, v in enumerate(yt)], fontproperties=style.font())
    for s, (colour, dash, marker) in zip(panel.series, style.SERIES):         # a NaN breaks the curve and the band
        if s.sigma is not None:
            ax.fill_between(panel.drawn_distance, s.drawn - BAND_K * s.sigma, s.drawn + BAND_K * s.sigma,
                            facecolor=style.BAND_FILL, edgecolor="none", linewidth=0, zorder=1, gid=f"band:{s.key}")
        ax.plot(panel.drawn_distance, s.drawn, color=colour, linestyle=dash, linewidth=style.CUT_LINE_PT, marker=marker,
                markersize=style.CUT_MARKER_PT, markerfacecolor=colour, markeredgewidth=0.6, zorder=3,
                gid=f"series:{s.key}",
                clip_on=False)                                       # end points sit on the frame: show them whole
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for cls, d in panel.marks.items():
        m = style.MARKS.get(cls, style.WARNING_MARK)          # T8-FLAGS
        ax.plot(d, np.full(len(d), 0.06), transform=trans, linestyle="none", marker=m.marker, markersize=5,
                markeredgecolor=m.ink, markerfacecolor="none", markeredgewidth=style.MARK_EDGE_PT, antialiased=False,
                zorder=4, gid=f"marks:{cls}")
    ax.set_xlabel("Distance along the line d (px)", fontproperties=style.font(style.LABEL_PT))
    ax.set_ylabel(panel.ylabel, fontproperties=style.font(style.LABEL_PT))
    if panel.letter:
        cv.text(x + 1.0, y - 2.5, panel.letter, size=style.PANEL_PT, va="bottom", ha="left")
    return ax


def cut_legend(panels, facts: Facts) -> tuple[list, list[str]]:
    from matplotlib.lines import Line2D  # noqa: PLC0415
    from matplotlib.patches import Patch  # noqa: PLC0415
    handles, labels = [], []
    for s, (colour, dash, marker) in zip(panels[0].series, style.SERIES):
        handles.append(Line2D([], [], color=colour, linestyle=dash, linewidth=style.CUT_LINE_PT, marker=marker,
                              markersize=style.CUT_MARKER_PT, markerfacecolor=colour))
        labels.append(s.label)
    if any(s.sigma is not None for pn in panels for s in pn.series):
        k = facts.add("band_k", BAND_K, "1", "SFIG.floor_band_k (D-24)")
        handles.append(Patch(facecolor=style.BAND_FILL, edgecolor="none"))
        labels.append(f"±{k}{style.SIGMA} {style.BAND_LABEL}")
    marks = [(cls, Line2D([], [], linestyle="none", marker=m.marker, markersize=5, markeredgecolor=m.ink,
                          markerfacecolor="none", markeredgewidth=style.MARK_EDGE_PT))
             for cls, m in style.MARKS.items() if any(cls in pn.marks for pn in panels)]
    keep = len(marks) if len(labels) + len(marks) <= style.LEGEND_MAX else style.LEGEND_MAX - len(labels) - 1
    handles += [h for _, h in marks[:keep]]
    labels += [style.MARKS[cls].label for cls, _ in marks[:keep]]
    if marks[keep:]:                                   # FIG-A1: the classes beyond the limit share one entry
        handles.append(tuple(h for _, h in marks[keep:]))
        labels.append("; ".join(cls for cls, _ in marks[keep:]))
    if any(style.WARNING in pn.marks for pn in panels):   # T8-FLAGS item 4: one grouped entry, as on the maps
        from kdic.figures.legend import add_warning  # noqa: PLC0415
        add_warning(handles, labels)
    style.check_legend(labels)
    return handles, labels


def cut_figure(panels: list[CutPanel], facts: Facts, footer: list[str]):
    """One or two cut panels (one above the other, or side by side: style.CUT_SIDE_BY_SIDE), the legend below them
    (or above: style.LEGEND_ABOVE), and the footer."""
    from kdic.figures.draw_map import draw_legend, legend_height, legend_shift  # noqa: PLC0415
    handles, labels = cut_legend(panels, facts)
    lines = wrap_footer(Canvas(20.0), footer)
    side = style.CUT_SIDE_BY_SIDE and len(panels) > 1
    body = (1 if side else len(panels)) * (CUT_H + CUT_BELOW + GAP)
    shift = legend_shift([labels])
    below = 0.0 if shift else legend_height(labels)
    cv = Canvas(TOP + 4.0 + shift + body + below + footer_height(len(lines)) + BOTTOM)
    y = TOP + 4.0 + shift
    w = cv.w / len(panels) if side else cv.w
    for i, pn in enumerate(panels):
        cut_panel(cv, w * i if side else 0.0, y, w, pn, facts, f"{'ab'[i]}." if len(panels) > 1 else "")
        if not side:
            y += CUT_H + CUT_BELOW + GAP
    if side:
        y += CUT_H + CUT_BELOW + GAP
    draw_legend(cv, handles, labels, TOP if shift else y)
    draw_footer(cv, lines, y + below)
    return cv.fig
