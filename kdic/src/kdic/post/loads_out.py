"""The outputs of a loads table: loads.csv, the loads.json document and the figure (X3-LOADS (c); D-167f X3).

Provenance: written by the X3-LOADS builder (TRAIN8 extras, 11 Nov 2026); the figure reuses K-DIC's own figure
template (`kdic.figures.style`: canvas width, type sizes, pyplot-free Agg figure) and its date-free PNG and PDF
writer (`kdic.figures.save.render`); no third-party code. matplotlib is the optional `figures` extra: without it
the table and the document are still written and the document says that no figure was drawn.

- loads.csv: one row per photo; the column names end in their unit (_s, _mm, _n, _mpa); a number is written with
  all its digits (it reads back as the same number); an absent value is an empty cell, and the row's *_source
  column says why.
- loads.json (schema kdic-loads/1): every column's unit and source, every input (the record and its start mark,
  the machine file's name, sha256 and column map, the time link, the stated speed, the cross-section, the K-DIC
  run and gauge), the rows, and the notes. It holds file names, never folder paths.
- the figure: (a) force and stroke against machine time, the machine's curve with a mark and an uncertainty bar at
  every photo; (b) nominal stress against the gauge's axial strain, when both exist.
"""
from __future__ import annotations

import csv
import functools
import io
import math
import textwrap
from typing import Any, Mapping

SCHEMA = "kdic-loads/1"
BASE_FONT = "DejaVu Sans"         # the figures' own font (kdic.figures.style.font_file)
# fonts with Hangul (and the Japanese of a Japanese export) tried in this order for what DejaVu Sans cannot draw;
# a font is taken only when it holds every such glyph (LOADS-FIX2 4); never a catch-all box font
HANGUL_FONTS = ("Malgun Gothic", "Noto Sans KR", "Noto Sans CJK KR", "NanumGothic", "Apple SD Gothic Neo",
                "AppleGothic", "Gulim", "Dotum", "Noto Sans CJK JP", "Yu Gothic", "Meiryo", "MS Gothic")
RECORD_LINE = "post-processing of an acquisition record; not part of the verification record"
NO_FIGURE = "not drawn: matplotlib is not installed (it comes with the 'figures' extra, pykdic[figures])"
FIGURE_FILES = ("loads.png", "loads.pdf")
FOOTER_CHARS = 78                 # a footer line of 10 pt type stays inside the 160 mm canvas


def _plain(value: Any) -> Any:
    """A JSON value: a number that is not finite becomes None (strict JSON)."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def csv_text(table) -> str:
    """loads.csv: the header of column names, then one row per photo (LF line ends)."""
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([c.name for c in table.columns])
    for row in table.rows:
        cells = (_plain(row[c.name]) for c in table.columns)
        writer.writerow(["" if v is None else repr(v) if isinstance(v, float) else v for v in cells])
    return out.getvalue()


def document(table, release: Mapping, figure: Any) -> dict:
    return {"schema": SCHEMA, "release": dict(release), "labels": [str(release.get("label")), RECORD_LINE],
            "columns": [{"name": c.name, "unit": c.unit, "source": c.source} for c in table.columns],
            "inputs": table.inputs, "rows": [{k: _plain(v) for k, v in row.items()} for row in table.rows],
            "notes": list(table.notes), "figure": figure}


# ------------------------------------------------------------------ the figure
def _series(table, x: str, y: str, u: str):
    rows = [r for r in table.rows if r[x] is not None and r[y] is not None]
    return [r[x] for r in rows], [r[y] for r in rows], [0.0 if r[u] is None else r[u] for r in rows]


def build_line(release: Mapping) -> str:
    """The build as the engine's own version text states it; a .devN version is a development build, and the
    release's name ('K-DIC Lab Release 1.0') is not printed for it (LOADS-FIX2 4, LOAD-SYNC F4)."""
    version = str(release.get("version") or "")
    if not version:
        return "K-DIC development build"
    return f"K-DIC {version}, development build" if ".dev" in version else f"K-DIC {version}"


@functools.cache
def _charmap(path: str) -> frozenset:
    from matplotlib.ft2font import FT2Font  # noqa: PLC0415
    return frozenset(FT2Font(path).get_charmap())


def _uncovered(text: str, path) -> set[str]:
    return {c for c in text if not c.isspace() and ord(c) not in _charmap(str(path))}


def _fallback_font(text: str) -> str | None:
    """The first font of HANGUL_FONTS that is installed and holds every glyph of `text`, or None."""
    from matplotlib import font_manager  # noqa: PLC0415
    for name in HANGUL_FONTS:
        for entry in sorted((f for f in font_manager.fontManager.ttflist if f.name == name), key=lambda f: f.fname):
            if not _uncovered(text, entry.fname):
                return name
    return None


def footer_text(table, release: Mapping) -> tuple[list[str], list[str] | None]:
    """(the footer's lines, the font family to draw them with or None for the figure's own): DejaVu Sans with an
    installed font that has Hangul (or the export's other script) for what DejaVu Sans cannot draw; without one,
    a header name it cannot draw is left out and the column is given by its position and unit; any other such
    character is drawn as '?', never as an empty box (LOADS-FIX2 4, LOAD-SYNC F4)."""
    from kdic.figures import style  # noqa: PLC0415
    lines = _footer(table, release)
    missing = _uncovered("".join(lines), style.font_file())
    if not missing:
        return lines, None
    other = _fallback_font("".join(sorted(missing)))
    if other is not None:
        return lines, [BASE_FONT, other]
    lines = _footer(table, release, drawable=lambda text: not _uncovered(text, style.font_file()))
    missing = _uncovered("".join(lines), style.font_file())
    return ["".join("?" if c in missing else c for c in line) for line in lines], None


def _footer(table, release: Mapping, drawable=None) -> list[str]:
    inputs = table.inputs
    source = {c.name: c.source for c in table.columns}
    columns = (inputs["machine_record"] or {}).get("columns", {})
    for q, name in (("force", "force_n"), ("stroke", "stroke_mm")):
        header = (columns.get(q) or {}).get("header")
        if drawable is not None and header and not drawable(header):
            source[name] = source[name].replace(f" '{header}'", "", 1)
    lines = [f"{build_line(release)} | {release.get('label')}",
             f"Record {inputs['record']['record_id']}", RECORD_LINE]
    if inputs["machine_record"] is not None:
        lines.append(f"force: {source['force_n']}")
    lines += [f"stroke: {source['stroke_mm']}",
              f"bars: standard uncertainty from the time link (offset {inputs['time_link']['offset_s']:g} s, "
              f"u {inputs['time_link']['u_offset_s']:g} s, and each photo's time bracket)"]
    return [part for text in lines for part in textwrap.wrap(text, FOOTER_CHARS)]


def figure_bytes(table, release: Mapping) -> dict[str, bytes] | None:
    """{'loads.png': ..., 'loads.pdf': ...}, or None when matplotlib is not installed."""
    try:
        import matplotlib  # noqa: PLC0415
    except ImportError:
        return None
    from kdic.figures import save, style  # noqa: PLC0415
    t_f, f, u_f = _series(table, "machine_time_s", "force_n", "u_force_n")
    t_s, s, u_s = _series(table, "machine_time_s", "stroke_mm", "u_stroke_mm")
    e, sig, u_sig = _series(table, "strain_axial", "stress_mpa", "u_stress_mpa")
    u_e = _series(table, "strain_axial", "stress_mpa", "u_strain_axial")[2]
    footer, family = footer_text(table, release)
    font = {} if family is None else {"fontfamily": family}
    width, panel, gap, top, line = style.CANVAS_W_MM, 62.0, 16.0, 9.0, 4.6
    height = top + (2 if e else 1) * (panel + gap) + line * len(footer) + 4.0
    ink, grey = style.MARK_INK, style.SERIES[1][0]
    bars = {"markersize": style.CUT_MARKER_PT, "capsize": 2.0, "linewidth": style.LINE_PT}
    box = lambda k: [22.0 / width, 1 - (top + (k + 1) * panel + k * gap) / height,   # noqa: E731
                     (width - 44.0) / width, panel / height]
    with matplotlib.rc_context(style.rc()):
        fig = style.new_figure(width, height)
        ax = fig.add_axes(box(0))
        ax.set_xlabel("machine time (s)", fontsize=style.LABEL_PT)
        derived = any(str(r["stroke_source"]).startswith("derived") for r in table.rows)
        stroke_label = "stroke (mm)\n(derived, not a machine reading)" if derived else "stroke (mm)"
        if f:
            if table.curve is not None:
                ax.plot(table.curve[0], table.curve[1], color=grey, linewidth=style.CUT_LINE_PT, zorder=1)
            ax.errorbar(t_f, f, yerr=u_f, fmt="o", color=ink, zorder=2, **bars)
            ax.set_ylabel("force (N)", fontsize=style.LABEL_PT)
        if s:
            right = ax.twinx() if f else ax
            right.errorbar(t_s, s, yerr=u_s, fmt="s", color=grey if f else ink, mfc="white", **bars)
            right.set_ylabel(stroke_label, fontsize=style.LABEL_PT)
        fig.text(4.0 / width, 1 - 1.5 / height, "(a)", fontsize=style.PANEL_PT, va="top")
        if e:
            ax2 = fig.add_axes(box(1))
            ax2.errorbar(e, sig, xerr=u_e, yerr=u_sig, fmt="o-", color=ink, **bars)
            strain = table.inputs["strain"]
            ax2.set_xlabel(f"axial strain {strain['axial']} ({strain['measure']}), mean over gauge "
                           f"{strain['gauge']} (1)", fontsize=style.LABEL_PT)
            ax2.set_ylabel("nominal stress (MPa)", fontsize=style.LABEL_PT)
            fig.text(4.0 / width, 1 - (panel + gap + 1.5) / height, "(b)", fontsize=style.PANEL_PT, va="top")
        for k, text in enumerate(footer):
            fig.text(4.0 / width, (line * (len(footer) - k) - 1.0) / height, text, fontsize=style.TEXT_PT,
                     va="bottom", **font)
        save.check_type_floor(fig, style.TEXT_PT - 0.5)
        creator = f"{build_line(release)} (k-dic loads)"
        return {name: save.render(fig, name.rsplit(".", 1)[1], creator) for name in FIGURE_FILES}
