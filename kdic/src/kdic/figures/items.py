"""One figure of a request, drawn with its caption document and plotted data: a map, a profile, a cut figure, the
floor figure or the summary figure (spec 004 FR-006-FR-013, FR-024-FR-030, FR-035, FR-044).

Provenance: written by the lane FIG builder from spec 004 and contract §5, §7; no third-party code. `Context` holds
what every figure of one request shares (the run, the floor, the strain field, the lattice, the provenance); each
`draw_*` returns a `Drawn` with a pyplot-free Figure, its caption document (without the file checksums, which
`build` adds after writing) and its arrays for figure_data.npz.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from kdic.figures import captions, colormaps, notes, quantities as Q, style
from kdic.figures.cuts import drawn_values, half_step, line_cut, with_missing_nodes
from kdic.figures.draw_cut import BAND_K, CutPanel, Series, cut_figure
from kdic.figures.draw_map import map_figure
from kdic.figures.draw_summary import floor_boxes, floor_figure, summary_boxes, summary_figure
from kdic.figures.facts import Facts
from kdic.status import Status


@dataclass(frozen=True)
class Item:
    name: str
    kind: str                       # map | profile | cut | floor | summary
    quantity: str | None
    k: int | None                   # result frame
    lines: tuple = ()               # cut lines ((x0, y0), (x1, y1)), ...
    group: str = "displacement"     # cut group: displacement | strain


@dataclass(eq=False)
class Context:
    run: object
    floor: object
    request: object
    report: object = None
    binding: object = None
    sf: object = None
    floor_sf: object = None
    grid: object = None
    drawn: dict = field(default_factory=dict)


@dataclass(eq=False)
class Drawn:
    name: str
    kind: str
    fig: object
    doc: dict
    arrays: dict


def _floor_state(ctx: Context) -> str:
    return "none" if ctx.floor is None else "attached"


def _notes(ctx: Context, run, facts: Facts, quantity, md_list=(), prefixes=("",), sampled=(),
           strain_note: bool = False) -> dict:
    n = notes.empty()
    flags = tuple(sampled) or (False,) * len(md_list)                 # one per panel (FR-012)
    for md, p, s in zip(md_list, prefixes, flags):
        n["counts"] += notes.counts(md, facts, p)
        n["display"] += notes.display(run, md, facts, s, p)
    n["conventions"] = notes.conventions(run, quantity)
    if md_list:
        n["scale"] = notes.scale(run, facts, prefixes[0])
    n["floor"] = notes.floor_lines(_floor_state(ctx), ctx.report, ctx.binding, facts)
    if strain_note or quantity in Q.STRAINS:
        sf = ctx.sf if run is ctx.run else ctx.floor_sf
        n["display"].append(f"strain: {sf.label}; measure {sf.strain.measure}; GPG method {sf.strain.gpg_method}")
    elif not run.effective.qoi.has_strain:
        n["labels"].append(style.NO_STRAIN)
    n["labels"] = notes.labels(run, quantity) + n["labels"]
    n["gpg_6_2"] = [f"{r['row']}: {r['value']}" for r in notes.gpg_rows(run, ctx.binding)]
    n["source"] = notes.source(ctx.run, ctx.floor, ctx.drawn)
    return n


def _doc(ctx: Context, item: Item, run, facts: Facts, n: dict, caption: str, alt: str, display: dict, frame,
         unit: str) -> dict:
    own = run is ctx.run
    prov = captions.provenance(ctx.run, ctx.floor, ctx.request.to_dict(), frame if own else None, ctx.drawn,
                               None if own else frame)
    return captions.caption_doc(item.name, item.kind, item.quantity, frame, unit, caption, alt, n, display, facts,
                                notes.gpg_rows(run, ctx.binding), n["labels"], prov, {})


def _display(md, sampled: bool, ops: list[str]) -> dict:
    lo = None if md.limit is None else (-md.limit if md.kind == "diverging" else 0.0)
    return {"colour_map": None if md.kind == "status" else colormaps.table_for(md.kind).name,
            "limits": [] if md.limit is None else [Q.number(lo), Q.number(md.limit)], "limit_rule": md.limit_rule,
            "saturated": md.counts.get("n_saturated_colour"), "sampled_for_display": sampled,
            "no_value_fill": {"ground": style.NO_VALUE_GROUND, "hatch": style.NO_VALUE_HATCH,
                              "min_de00_to_table": round(notes.no_value_distance(), 4)},
            "negative_hatch_below": md.threshold, "operations": ops}


def _ops(kind: str, floor: bool = False) -> list[str]:
    ops = ["colour mapping", "saturation beyond the limits"]
    if kind == "diverging":
        ops.append("dot hatch below the negative threshold")
    if floor:
        ops.append("the frame's mean subtracted")
    return ops


def _sampled(run, maps, boxes) -> list[bool]:
    """FR-012 per panel: True where a panel draws one lattice cell on one output pixel or less."""
    return [notes.is_sampled(b.map_w, run.image_shape[1], md.grid.step) for md, b in zip(maps, boxes)]


def _extra(run, quantity) -> tuple[str, ...]:
    out = []
    if quantity in ("sigma_u", "sigma_v"):
        from kdic.report.run_report import PREDICTED_LABEL  # noqa: PLC0415
        out.append(PREDICTED_LABEL)
    if style.LENS_STATEMENT in notes.conventions(run, quantity):
        out.append(style.LENS_STATEMENT)
    return tuple(out)


def _map_arrays(name: str, run, md) -> dict:
    lims = np.array([] if md.limit is None else ([-md.limit, md.limit] if md.kind == "diverging" else
                                                  [0.0, md.limit]), float)
    return {f"{name}__x": np.asarray(run.view.x, float), f"{name}__y": np.asarray(run.view.y, float),
            f"{name}__values": np.asarray(md.point_values, float), f"{name}__status": md.status.astype(np.int16),
            f"{name}__limits": lims}


def draw_map_item(ctx: Context, item: Item) -> Drawn:
    run, facts = ctx.run, Facts()
    md = Q.map_data(run, item.quantity, item.k, ctx.request.units, ctx.request.limits, ctx.grid, ctx.sf)
    rows, cols = run.image_shape
    from kdic.figures.draw_map import panel_box  # noqa: PLC0415
    box = panel_box(0.0, 0.0, style.CANVAS_W_MM, (rows, cols), 120.0, Q.scales_differ(run.scale), True)
    sampled = notes.is_sampled(box.map_w, cols, md.grid.step)
    extra = _extra(run, item.quantity) + ((style.SAMPLED,) if sampled else ())
    if md.counts["n_valid"] == 0:
        extra += (style.NO_CONVERGED,)
    fig = map_figure(run, md, facts, captions.footer(run, ctx.drawn, extra))
    img = facts.add("frame", md.image, "image index", "frame_index of the result frame")
    n = _notes(ctx, run, facts, item.quantity, [md], [""], [sampled])
    words = Q.WORDS[item.quantity]
    caption = f"{words} of image {img} against image 0, over the reference image"
    if item.quantity in ("sigma_u", "sigma_v"):
        caption += f" ({extra[0]})"
    alt = (f"A map of {words.lower()} on the lattice of the run over the reference image; failed, masked and "
           "hole cells carry a grey hatched fill, failed points a mark of their class.")
    ops = _ops(md.kind) if md.kind != "status" else []
    doc = _doc(ctx, item, run, facts, n, caption, alt, _display(md, sampled, ops), md.image, md.unit)
    return Drawn(item.name, item.kind, fig, doc, _map_arrays(item.name, run, md))


def _cut_series(ctx: Context, run, k: int, line, group: str, sf, only: str | None = None):
    x, y = run.view.x, run.view.y
    half, half_source = half_step(run.effective.points, line)
    status = np.asarray(run.arrays["status"][k]).astype(int)
    comps = (only,) if only else ("u", "v") if group == "displacement" else Q.STRAINS
    unit = ctx.request.units if group == "displacement" else style.STRAIN_UNIT
    sig = Q.band_sigmas(ctx.report) if ctx.report is not None else {}
    scale = run.scale
    series, cut0, pos = [], None, None
    for c in comps:
        vals = Q.all_frames(run, c, ctx.request.units, sf)[k]
        cut = line_cut(x, y, vals, line[0], line[1], half)
        if pos is None:                                       # the same points for every component of the line
            drawn_d, pos = with_missing_nodes(cut, *ctx.grid.missing)
        cut0 = cut
        s = sig.get(c)
        if s is not None and c in Q.STRAINS:
            s = s * Q.MICRO
        elif s is not None and ctx.request.units == "mm":
            s = s / (scale.px_per_mm_x if c == "u" else scale.px_per_mm_y)
        series.append(Series(c, f"{c.replace('e', style.GREEK_EPS, 1) if c in Q.STRAINS else c} ({unit})",
                             cut.values, drawn_values(cut.values, pos), s))
    marks = {}
    on = status[cut0.index]
    for cls, names in style.FAILURE_CLASSES.items():
        sel = np.isin(on, [int(Status[n]) for n in names])
        if sel.any():
            marks[cls] = cut0.distance[sel]
    warned = np.isin(cut0.index, Q.warned_points(run, k))       # T8-FLAGS item 4: values with a warning mark
    if group == "strain":                                       # T9-PLSREAD: and the strain value's own mark
        warned |= Q.strain_warned(sf, k)[cut0.index]
    if warned.any():
        marks[style.WARNING] = cut0.distance[warned]
    if group == "strain":
        sel = (on == 0) & (np.asarray(sf.status[k])[cut0.index] == Q.NO_WINDOW)
        if sel.any():
            marks[style.STRAIN_FAILURE] = cut0.distance[sel]
    return cut0, series, marks, unit, (half, half_source), drawn_d


def cut_panels(ctx: Context, run, item: Item, sf, facts: Facts, prefixes) -> tuple[list, dict, list[str]]:
    panels, arrays, desc = [], {}, []
    for i, (line, p) in enumerate(zip(item.lines, prefixes)):
        only = item.quantity if item.kind == "profile" else None
        cut, series, marks, unit, half, drawn_d = _cut_series(ctx, run, item.k, line, item.group, sf, only)
        (x0, y0), (x1, y1) = line
        t = [facts.add(f"{p}{n}", Q.number(v), "px", "the line's end points") for n, v in
             (("x0", x0), ("y0", y0), ("x1", x1), ("y1", y1))]
        facts.add(f"{p}half_width_px", Q.number(half[0]), "px", half[1])
        facts.add(f"{p}n_on_line", int(cut.index.size), "points", "points within half a step of the line")
        facts.add(f"{p}n_gaps", int(np.count_nonzero(~np.isfinite(series[0].values))), "points", "no value on the line")
        desc.append(f"from ({t[0]}, {t[1]}) to ({t[2]}, {t[3]}) px")
        words = Q.WORDS[only] if only else "Displacement u, v" if item.group == "displacement" else \
            f"Strain {style.GREEK_EPS}xx, {style.GREEK_EPS}yy, {style.GREEK_EPS}xy"
        panels.append(CutPanel(f"({'ab'[i]})" if len(item.lines) > 1 else "", cut.distance, tuple(series), marks,
                               unit, f"{words} ({unit})", drawn_d))
        arrays[f"{item.name}__line{i + 1}__index"] = cut.index.astype(np.int64)
        arrays[f"{item.name}__line{i + 1}__distance"] = cut.distance
        for s in series:
            arrays[f"{item.name}__line{i + 1}__values_{s.key}"] = s.values
    return panels, arrays, desc


def _within(facts: Facts, prefixes) -> str:
    """The cut's half-width in words; per line when the lines' differ (a band's steep and flat lines, ruling 84 (b))."""
    hw = [facts.get(p + "half_width_px") for p in prefixes]
    words = [f.source.split(" (row A7")[0] for f in hw]
    if len({(f.text, w) for f, w in zip(hw, words)}) == 1:
        return f"{hw[0].text} px of each line ({words[0]})"
    return " and ".join(f"{f.text} px of line ({p[0]}) ({w})" for p, f, w in zip(prefixes, hw, words))


def draw_cut_item(ctx: Context, item: Item) -> Drawn:
    run, facts = ctx.run, Facts()
    prefixes = ["a.", "b."] if len(item.lines) > 1 else [""]
    panels, arrays, desc = cut_panels(ctx, run, item, ctx.sf, facts, prefixes)
    fig = cut_figure(panels, facts, captions.footer(run, ctx.drawn))
    img = facts.add("frame", int(run.view.frame_index[item.k]), "image index", "frame_index of the result frame")
    n = _notes(ctx, run, facts, None, strain_note=item.group == "strain")
    n["display"].insert(0, f"points within {_within(facts, prefixes)}, in order along it, with their own values; a "
                        "failed point is a gap with its mark, and a lattice node without a point is a gap; no value "
                        "is interpolated")
    if ctx.report is not None:
        n["floor"] += band_lines(ctx, item, facts)
    letters = ["(a) ", "(b) "] if len(desc) > 1 else [""]
    lines = "; and ".join(f"{a}{d}" for a, d in zip(letters, desc))
    caption = f"Values along lines of image {img}: {lines}"
    alt = ("Curves of the run's own values against the distance along each line, with gaps at failed points and at "
           "lattice nodes without a point.")
    doc = _doc(ctx, item, run, facts, n, caption, alt, {"operations": []}, int(run.view.frame_index[item.k]),
               panels[0].unit)
    return Drawn(item.name, item.kind, fig, doc, arrays)


def draw_floor_item(ctx: Context, item: Item) -> Drawn:
    floor, facts = ctx.floor, Facts()
    sub = Q.floor_frames(floor, ctx.request.units, ctx.floor_sf)
    grid = Q.Grid.of_run(floor)
    maps, arrays = [], {}
    for c, (values, means) in sub.items():
        counts = Q.frame_counts(floor, item.k)
        counts["n_holes"] = grid.n_holes
        md = Q.value_map(floor, c, item.k, Q.unit_of(c, ctx.request.units), grid, values, counts, None, ctx.floor_sf)
        maps.append(md)
        facts.add(f"mean_{c}", float(means[item.k]), md.unit, "mean over the frame's valid points")
        arrays.update(_map_arrays(f"{item.name}__{c}", floor, md))
    prefixes = [f"{'abcde'[i]}." for i in range(len(maps))]
    flags = _sampled(floor, maps, [b for row in floor_boxes(floor, maps) for b in row])
    extra = (style.FLOOR_LABEL,) + ((style.SAMPLED,) if any(flags) else ())
    fig = floor_figure(floor, maps, facts, captions.footer(floor, ctx.drawn, extra))
    img = facts.add("frame", int(floor.view.frame_index[item.k]), "image index", "frame_index of the floor frame")
    n = _notes(ctx, floor, facts, None, maps, prefixes, flags, strain_note=ctx.floor_sf is not None)
    n["display"].insert(0, f"{style.FLOOR_LABEL}: " + "; ".join(
        f"mean {c} {facts.get('mean_' + c).text} {m.unit}" for c, m in zip(sub, maps)))
    caption = f"Static images, image {img} of the floor run against its image 0, each component minus its mean"
    alt = "Maps of the static images' displacement minus its mean, where heat waves and noise patterns show."
    disp = {"operations": _ops("diverging", floor=True), "limits": [[-m.limit, m.limit] for m in maps],
            "sampled_for_display": any(flags)}
    doc = _doc(ctx, item, floor, facts, n, caption, alt, disp, int(floor.view.frame_index[item.k]),
               maps[0].unit)
    return Drawn(item.name, item.kind, fig, doc, arrays)


def draw_summary_item(ctx: Context, item: Item) -> Drawn:
    run, facts = ctx.run, Facts()
    third = "exx" if run.effective.qoi.has_strain else "status"
    maps = [Q.map_data(run, q, item.k, ctx.request.units, ctx.request.limits, ctx.grid, ctx.sf)
            for q in ("u", "v", third)]
    cut_item = Item(item.name, "cut", None, item.k, item.lines[:1])
    panels, arrays, desc = cut_panels(ctx, run, cut_item, ctx.sf, facts, ["d."])
    flags = _sampled(run, maps, summary_boxes(run, maps))
    extra = (style.SAMPLED,) if any(flags) else ()
    fig = summary_figure(run, maps, panels[0], facts, captions.footer(run, ctx.drawn, extra))
    img = facts.add("frame", maps[0].image, "image index", "frame_index of the result frame")
    n = _notes(ctx, run, facts, None, maps, ["a.", "b.", "c."], flags, strain_note=third == "exx")
    c_words = Q.WORDS[third].lower()
    (x0, y0), (x1, y1) = item.lines[0]
    way = "horizontal " if y0 == y1 else "vertical " if x0 == x1 else ""          # the line drawn (FIG-A4)
    caption = (f"Results of image {img} against image 0: (a) horizontal displacement u; (b) vertical displacement "
               f"v; (c) {c_words}; and (d) u and v along the {way}line {desc[0]}")
    alt = f"Four panels: maps of u, v and a third quantity over the reference image, and a {way}line cut."
    for md in maps:
        arrays.update(_map_arrays(f"{item.name}__{md.quantity}", run, md))
    disp = {"operations": _ops("diverging"), "sampled_for_display": any(flags)}
    doc = _doc(ctx, item, run, facts, n, caption, alt, disp, maps[0].image, maps[0].unit)
    return Drawn(item.name, item.kind, fig, doc, arrays)


def band_lines(ctx: Context, item: Item, facts: Facts) -> list[str]:
    """FR-026: each band's sigma (that component's own floor) with its unit, and the strain band in microstrain."""
    k = facts.add("band_k", BAND_K, "1", "SFIG.floor_band_k (D-24)")
    out = []
    for c, sig in Q.band_sigmas(ctx.report).items():
        if (c in ("u", "v")) != (item.group == "displacement"):
            continue
        t = facts.add(f"band_sigma_{c}", sig, Q.floors_unit(c), "ComponentFloor.summary_sigma")
        unit = " px" if c in ("u", "v") else ""                       # strain floors are dimensionless
        line = f"band of {c}: \u00b1{k} \u03c3, \u03c3 = {t}{unit} ({style.BAND_LABEL})"
        if c in Q.STRAINS:
            m = facts.add(f"band_sigma_microstrain_{c}", sig * Q.MICRO, style.STRAIN_UNIT, "band_sigma x 10^6")
            line += f" = {m} {style.STRAIN_UNIT}"
        out.append(line)
    return out


DRAW = {"map": draw_map_item, "profile": draw_cut_item, "cut": draw_cut_item, "floor": draw_floor_item,
        "summary": draw_summary_item}
