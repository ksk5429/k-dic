"""Maps of the robust fields, with every flag visible (RQ6 (b), (c); D-166: "nothing doubtful is presented as
good"; D-166c: displacement in mm).

Provenance: written by the TRAIN8 RQ6 builder from D-166 to D-166e; the colour tables, inks, fonts and canvas are
lane FIG's (`kdic.figures.colormaps`, `kdic.figures.style`; spec 004), the lattice is `metrology.strain`'s; no
third-party code. matplotlib is imported inside the drawing call only.

One PNG per frame, six panels on K-DIC's lattice cells:
  u, v           the MEASURED displacement in the run's unit (mm with an image scale, else px); a cell without a
                 measured value shows the no-value ground; an OUTLIER keeps its colour and carries a cross; with a
                 display fill the filled cells are coloured too and each carries a dot (INTERPOLATED, not measured);
  marks          where every point stands: measured, doubtful (ring), OUTLIER (cross), no verdict (triangle),
                 no value (ground), filled (dot);
  exx, eyy, exy  the robust strain in percent; a cell whose strain carries any strain flag (its window lacked a node,
                 it has no own point, it is one-sided, it used a doubtful or unverified point, or its enlargement
                 factor is high) carries a dot; a cell without strain shows the ground (TRAIN8 fix unit FIX-STRAIN,
                 review RQ6R W1: an incomplete window and a doubtful input had no dot).
`map_layers` returns exactly what is drawn (values per cell and the marked points), so a test or a viewer reads the
same numbers the picture shows. One symmetric colour limit per quantity for all frames (the smallest 1-2-5 value
at or above the 99th percentile of the absolute values, lane FIG's rule), so frames compare by eye.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np

from kdic.post.quality import PostFlag
from kdic.post.units import factors

PERCENT = 100.0
STRAIN_MARKED = int(PostFlag.STRAIN_INCOMPLETE | PostFlag.STRAIN_NO_CENTRE | PostFlag.STRAIN_ONE_SIDED
                    | PostFlag.STRAIN_DOUBTFUL_INPUT | PostFlag.STRAIN_HIGH_UNCERTAINTY)
PANELS = ("u", "v", "marks", "exx", "eyy", "exy")
WRAP, LINE_MM = 84, 3.6           # characters per text line on the 160 mm canvas; line pitch in mm
LEGEND = {"outlier": "OUTLIER (value kept, not in strain fits)", "filled": "filled for display, not measured",
          "doubtful": "doubtful (kept, down-weighted)", "untested": "no outlier verdict (few neighbours)",
          "strain": "strain flagged: incomplete window, no own point, one-sided, doubtful input or high uncertainty"}


def _lengths(result, settings, fields) -> tuple[dict, str]:
    """{"u", "v"}: measured (F, P) values in the run's unit, {"u_fill", "v_fill"} when a fill exists; the unit."""
    f = factors(settings.scale)
    sx, sy, unit = (1.0, 1.0, "px") if f is None else (f[0], f[1], "mm")
    out = {"u": np.asarray(result.u, float) / sx, "v": np.asarray(result.v, float) / sy}
    if fields.fill is not None:
        out.update(u_fill=np.asarray(fields.fill["u_fill"], float) / sx,
                   v_fill=np.asarray(fields.fill["v_fill"], float) / sy)
    return out, unit


def limits(result, settings, fields) -> dict:
    """One symmetric colour limit per quantity for every frame (1-2-5 at or above the 99th percentile of |value|)."""
    from kdic.figures.quantities import PERCENTILE, nice_ceil  # noqa: PLC0415
    values, _ = _lengths(result, settings, fields)
    series = {"u": values["u"], "v": values["v"]}
    if fields.strain is not None:
        series.update({q: np.asarray(fields.strain[q], float) * PERCENT for q in ("exx", "eyy", "exy")})
    out = {}
    for q, a in series.items():
        good = np.abs(a[np.isfinite(a)])
        top = float(np.percentile(good, PERCENTILE)) if good.size else 0.0
        top = top if top > 0 else (float(good.max()) if good.size else 0.0)
        out[q] = nice_ceil(top) if top > 0 else 1.0
    return out


def _warned(result, k: int) -> np.ndarray:
    """The points of frame k with a value (status CONVERGED, finite u and v) and a warning mark of the register
    (`kdic.flag_words`): a JUMP point among them, which is no 'measured' point of the fields (T8-FLAGS item 5)."""
    import kdic.flag_words as flag_words  # noqa: PLC0415  (by full name: kdic.__getattr__ would load kdic.api)
    if result.flags is None:
        return np.zeros(0, np.int64)
    valued = (np.asarray(result.status[k]) == 0) & np.isfinite(result.u[k]) & np.isfinite(result.v[k])
    return np.flatnonzero(flag_words.marked(result.flags[k], valued))


def legend_lines() -> tuple[str, ...]:
    """The map's legend lines; the warning mark's line names every warning mark of the register."""
    import kdic.flag_words as flag_words  # noqa: PLC0415
    return ("x " + LEGEND["outlier"], ". " + LEGEND["filled"] + " (u, v)", ". " + LEGEND["strain"] + " (strain)",
            "o " + LEGEND["doubtful"] + ";  ^ " + LEGEND["untested"],
            "hexagon (u, v): a value kept with a warning mark: " + ", ".join(flag_words.warning_names()),
            "grey ground: no value")


def marks_header(doc: dict, k: int) -> str:
    """'; marked M (NAME n, ...)' of frame k from fields.json's "marks" ('; no warning mark' when none)."""
    per = (doc.get("marks") or [{}])[k] if k < len(doc.get("marks") or []) else {}
    if not per.get("marked"):
        return "; no warning mark"
    return f"; marked {per['marked']} (" + ", ".join(f"{n} {c}" for n, c in per["by_mark"].items()) + ")"


def map_layers(result, settings, fields, k: int) -> dict:
    """What the map of result frame k draws: per quantity the (P,) values (NaN: the no-value ground), the unit,
    and the point indices of every mark."""
    values, unit = _lengths(result, settings, fields)
    flags = np.asarray(fields.post_flags[k]).astype(int)
    has = lambda bit: np.flatnonzero((flags & int(bit)) != 0)  # noqa: E731
    filled = has(PostFlag.INTERPOLATED)
    layers = {"unit": unit, "outlier": has(PostFlag.OUTLIER), "untested": has(PostFlag.OUTLIER_UNTESTED),
              "doubtful": has(PostFlag.DOUBTFUL), "filled": filled,
              "measured": np.flatnonzero(np.asarray(fields.quality.measured[k])), "warned": _warned(result, k)}
    for q in ("u", "v"):
        shown = np.array(values[q][k], float)
        if fields.fill is not None:
            shown[filled] = values[q + "_fill"][k][filled]              # display only: marked with a dot
        layers[q] = shown
    if fields.strain is not None:
        ok = np.asarray(fields.strain["status"][k]) == 0
        for q in ("exx", "eyy", "exy"):
            layers[q] = np.where(ok, np.asarray(fields.strain[q][k], float) * PERCENT, np.nan)
        layers["strain_marked"] = np.flatnonzero(ok & ((flags & STRAIN_MARKED) != 0))
    return layers


def _grid(result, settings):
    from kdic.metrology.strain import lattice_indices  # noqa: PLC0415
    step = int(settings.points.spacing)
    ix, iy, shape = lattice_indices(result.x, result.y, step)
    x0, y0 = float(np.min(result.x)), float(np.min(result.y))
    return ix, iy, shape, x0 - step / 2 + step * np.arange(shape[1] + 1), y0 - step / 2 + step * np.arange(shape[0] + 1)


def draw_frame(result, settings, fields, k: int, lims: dict, header: str, footer: list[str]):
    """The six-panel figure of result frame k (a matplotlib Figure with an Agg canvas)."""
    import matplotlib  # noqa: PLC0415
    from kdic.figures import colormaps, style  # noqa: PLC0415
    layers = map_layers(result, settings, fields, k)
    ix, iy, shape, xe, ye = _grid(result, settings)
    width = style.CANVAS_W_MM
    ratio = (ye[-1] - ye[0]) / (xe[-1] - xe[0])
    pw = (width - 22.0) / 3
    ph = min(pw * ratio, 95.0)
    pw_used = ph / ratio
    head = textwrap.wrap(header, WRAP)
    legend = legend_lines()
    lines = [part for line in legend + tuple(footer) for part in textwrap.wrap(line, WRAP)]
    row_h, top = ph + 21.0, 4.0 + LINE_MM * len(head) + 5.0
    height = top + 2 * row_h + 3.0 + LINE_MM * len(lines) + 3.0
    with matplotlib.rc_context(style.rc()):
        fig = style.new_figure(width, height)
        small = style.font(style.TEXT_PT - 1.0)
        for i, line in enumerate(head):
            fig.text(4.0 / width, 1 - (4.0 + LINE_MM * i) / height, line, fontproperties=small, va="center")
        cmap = colormaps.mpl_colormap(colormaps.diverging())
        x, y = np.asarray(result.x, float), np.asarray(result.y, float)
        size = max(1.5, 0.55 * (pw_used / shape[1]) * style.MM * 72)              # about half a cell, in points
        for n, q in enumerate(PANELS):
            r, c = divmod(n, 3)
            left = (7.0 + c * (pw + 4.0)) / width
            ax = fig.add_axes([left, 1 - (top + r * row_h + ph) / height, pw_used / width, ph / height])
            ax.set_gid(f"panel:{q}")
            ax.set_facecolor(style.NO_VALUE_GROUND)
            ax.set_xlim(xe[0], xe[-1])
            ax.set_ylim(ye[-1], ye[0])                                        # y downward, as in the image
            ax.set_xticks([])
            ax.set_yticks([])
            dots = lambda idx, marker, **kw: ax.plot(x[idx], y[idx], linestyle="none", marker=marker,  # noqa: E731
                                                     markersize=size, color=style.MARK_INK, **kw)
            if q == "marks":
                cell = np.full(shape, np.nan)
                cell[iy[layers["measured"]], ix[layers["measured"]]] = 0.0
                ax.pcolormesh(xe, ye, np.ma.masked_invalid(cell), cmap="Greys", vmin=-1.0, vmax=3.0)
                dots(layers["doubtful"], "o", markerfacecolor="none", markeredgewidth=0.5)
                dots(layers["untested"], "^", markerfacecolor="none", markeredgewidth=0.5)
                dots(layers["outlier"], "x", markeredgewidth=0.8)
                dots(layers["filled"], ".")
                title = "marks"
            elif q not in layers:
                title = f"{q}: no strain"
            else:
                cell = np.full(shape, np.nan)
                cell[iy, ix] = layers[q]
                mesh = ax.pcolormesh(xe, ye, np.ma.masked_invalid(cell), cmap=cmap, vmin=-lims[q], vmax=lims[q])
                if q in ("u", "v"):
                    dots(layers["outlier"], "x", markeredgewidth=0.8)
                    dots(layers["filled"], ".")
                    if layers["warned"].size:            # T8-FLAGS item 5: a JUMP point too, never unmarked
                        dots(layers["warned"], style.WARNING_MARK.marker, markerfacecolor="none",
                             markeredgewidth=0.5, gid="warned")
                    title = f"{q} ({layers['unit']}), {'along x' if q == 'u' else 'along y, down +'}"
                else:
                    dots(layers["strain_marked"], ".")
                    title = f"{q} (%)"
                cax = fig.add_axes([left, 1 - (top + r * row_h + ph + 6.5) / height, pw_used / width, 2.5 / height])
                bar = fig.colorbar(mesh, cax=cax, orientation="horizontal")
                bar.set_ticks([-lims[q], 0.0, lims[q]] if pw_used >= 30.0 else [-lims[q], lims[q]])  # narrow: ends
                cax.tick_params(labelsize=style.TEXT_PT - 1.0, length=2.0, pad=1.0)
            fig.text(left, 1 - (top + r * row_h - 2.0) / height, title, fontproperties=small, va="center")
        base = top + 2 * row_h
        for i, line in enumerate(lines):
            fig.text(4.0 / width, 1 - (base + 3.0 + LINE_MM * i) / height, line, fontproperties=small, va="center")
    return fig


def write_maps(folder, result, settings, fields, *, frames=None, footer=()) -> list[Path]:
    """Write `fields_f<image index>.png` for the result frames `frames` (0-based; default: the last one) into
    `folder`; returns the paths. A run without a lattice has no map: an empty list."""
    try:
        if settings.points.kind not in ("lattice", "band"):
            return []
        _grid(result, settings)
    except ValueError:                                     # the points are not on one lattice (a band off pitch)
        return []
    from kdic.figures import style  # noqa: PLC0415
    lims = limits(result, settings, fields)
    folder = Path(folder)
    out = []
    for k in ([result.n_frames - 1] if frames is None else frames):
        index = int(result.frame_index[k])
        counts, oc = fields.document["counts"][k], fields.document["outliers"]["counts"][k]
        header = (f"{Path(result.images[index]).name} (image {index}): robust fields; {counts['measured']} of "
                  f"{counts['points']} points measured, {counts['doubtful']} doubtful, {oc['outlier']} OUTLIER"
                  + marks_header(fields.document, k))
        fig = draw_frame(result, settings, fields, k, lims, header, list(footer))
        path = folder / f"fields_f{index:03d}.png"
        with open(path, "xb") as fh:
            fig.savefig(fh, format="png", dpi=style.DPI, metadata={"Software": None})
        out.append(path)
    return out
