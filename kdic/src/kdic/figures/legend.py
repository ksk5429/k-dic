"""The legend of a map figure: its entries (the marks, fills and dots the panels draw), columns, height and place
(spec 004 FR-012, FR-019; moved unchanged out of `figures.draw_map`, which was at the 400-line cap, by unit T8-FLAGS).

Provenance: written by the lane FIG builder from spec 004 (in draw_map.py); moved here by the T8-FLAGS builder; no
third-party code. The layout's lengths (Y_AXIS, GAP) and its Canvas stay draw_map's, read at call time.
"""
from __future__ import annotations

from kdic.figures import style
from kdic.figures.facts import Facts
from kdic.figures.quantities import NEG_FRACTION


def _dm():
    from kdic.figures import draw_map  # noqa: PLC0415  (draw_map imports this module's names)
    return draw_map


def legend_items(md_list, facts: Facts, p_list) -> tuple[list, list[str]]:
    """Handles and labels of the marks, fills and dots the panels draw (only those; at most 8)."""
    from matplotlib.lines import Line2D  # noqa: PLC0415
    from matplotlib.patches import Patch  # noqa: PLC0415
    handles, labels = [], []
    if any(md.kind == "status" for md in md_list):
        handles.append(Patch(facecolor=style.CONVERGED_GREY, edgecolor="none"))
        labels.append(style.CONVERGED_LABEL)
    if any(md.no_value.any() for md in md_list):
        handles.append(Patch(facecolor=style.NO_VALUE_GROUND, edgecolor="none", hatch=style.NO_VALUE_PATTERN,
                             hatchcolor=style.NO_VALUE_HATCH, linewidth=0))
        labels.append(style.NO_VALUE_LABEL)
    for cls, m in style.MARKS.items():
        if any(cls in md.marks for md in md_list):
            handles.append(Line2D([], [], linestyle="none", marker=m.marker, markersize=6, markeredgecolor=m.ink,
                                  markerfacecolor="none", markeredgewidth=style.MARK_EDGE_PT))
            labels.append(m.label)
    hatched = [(md, p) for md, p in zip(md_list, p_list) if md.threshold is not None and md.counts.get("n_hatched")]
    if hatched:
        handles.append(Patch(facecolor="white", edgecolor="none", hatch=style.DOT_PATTERN,
                             hatchcolor=style.DOT_INK_LIGHT, linewidth=0))
        if len(md_list) == 1:
            md, p = hatched[0]
            t = facts.add(f"{p}negative_hatch_threshold", md.threshold, md.unit, "-0.1 x the colour limit")
            labels.append(f"dots: values below {t} {md.unit} (sign in greyscale)")
        else:
            f = facts.add("negative_hatch_fraction", NEG_FRACTION, "1", "SFIG.negative_hatch_fraction")
            labels.append(f"dots: values below −{f} x the panel's colour limit (sign in greyscale)")
    if any(md.warned.size for md in md_list):  # T8-FLAGS item 4: one grouped entry (the notes count each mark)
        add_warning(handles, labels)
    style.check_legend(labels)
    return handles, labels


def add_warning(handles: list, labels: list[str]) -> None:
    """The one entry of style.WARNING_MARK (T8-FLAGS item 4): appended while the legend has room, else it shares
    the last entry's place (FIG-A1: the marks side by side, the labels joined with '; ')."""
    from matplotlib.lines import Line2D  # noqa: PLC0415
    m = style.WARNING_MARK
    mark = Line2D([], [], linestyle="none", marker=m.marker, markersize=6, markeredgecolor=m.ink,
                  markerfacecolor="none", markeredgewidth=style.MARK_EDGE_PT)
    if len(labels) < style.LEGEND_MAX:
        handles.append(mark)
        labels.append(m.label)
        return
    last = handles[-1]
    handles[-1] = (*last, mark) if isinstance(last, tuple) else (last, mark)
    labels[-1] = f"{labels[-1]}; {m.label}"


def legend_cols(labels) -> int:
    """Two columns when the longest entry fits half the legend's width, else one; a balanced grid
    (style.LEGEND_BALANCED) takes one row when every entry fits it, two columns for an even count, else one."""
    if not labels:
        return 1
    probe = _dm().Canvas(20.0)
    widest = max(probe.width_mm(lab) for lab in labels) + 12.0          # the handle and its gap
    room = style.CANVAS_W_MM - _dm().Y_AXIS - 4.0
    if not style.LEGEND_BALANCED:
        return 2 if 2 * widest <= room else 1
    if len(labels) * widest <= room:
        return len(labels)
    return 2 if len(labels) % 2 == 0 and 2 * widest <= room else 1


def legend_shift(labels_lists) -> float:
    """How far the panels move down when the legend sits above them (style.LEGEND_ABOVE), else 0."""
    if not style.LEGEND_ABOVE:
        return 0.0
    total = sum(legend_height(labels) for labels in labels_lists)
    return total + _dm().GAP if total else 0.0


def legend_height(labels) -> float:
    n = len(labels)
    return 0.0 if n == 0 else 5.2 * -(-n // legend_cols(labels)) + _dm().GAP


def draw_legend(cv, handles, labels, top: float) -> None:
    if not handles:
        return
    cv.fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(_dm().Y_AXIS / cv.w, 1 - top / cv.h),
                  ncol=legend_cols(labels), prop=style.font(), frameon=False, handlelength=1.6, borderaxespad=0.0,
                  columnspacing=1.5, handler_map=style.legend_handlers())
