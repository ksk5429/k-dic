"""The figure notes, by section (counts, conventions, scale, display, floor, labels, GPG rows, source), each number
a fact (spec 004 FR-010-FR-013, FR-019, FR-022, FR-026-FR-033; contract §7).

Provenance: written by the lane FIG builder from spec 004; the texts are K-DIC's own where K-DIC has one (the
predicted label, `report/run_report.py:33`; the floor texts, `metrology/floors.py:29`, `:35-38`; the GPG rows,
`report/gpg_tables.py:171-191`), never retyped; no third-party code.
"""
from __future__ import annotations

import math

import kdic.flag_words as flag_words  # by full name (kdic.__getattr__ would load kdic.api)
from kdic.figures import colormaps, cvd, style
from kdic.figures.facts import Facts
from kdic.figures.quantities import PERCENTILE, STRAINS, MapData, kr103_flag, number
from kdic.metrology import floors
from kdic.report.run_report import PREDICTED_LABEL

SECTIONS = ("counts", "conventions", "scale", "display", "floor", "labels", "gpg_6_2", "source")
NO_SCALE_U = "no scale uncertainty was given"


def empty() -> dict[str, list[str]]:
    return {k: [] for k in SECTIONS}


def no_value_distance() -> float:
    """The smallest CIEDE2000 of the fill's colours and the mark ink to every entry of both tables (FR-010; its
    10 dE00 floor is an engine convention, not a standard)."""
    import numpy as np  # noqa: PLC0415
    tables = np.vstack([colormaps.diverging().rgb, colormaps.sequential().rgb])
    colours = cvd.hex_to_rgb([style.NO_VALUE_GROUND, style.NO_VALUE_HATCH, style.MARK_INK])
    lab_c, lab_t = cvd.rgb_to_lab(colours), cvd.rgb_to_lab(tables)
    d = cvd.ciede2000(np.repeat(lab_c, len(lab_t), 0), np.tile(lab_t, (len(lab_c), 1)))
    return float(d.min())


def counts(md: MapData, facts: Facts, p: str = "") -> list[str]:
    c = md.counts
    src = f"the results file's status and valid arrays of frame {md.k}"
    marks_src = f"the results file's valid and flags arrays of frame {md.k} (kdic.flag_words' warning marks)"
    out = [f"points: {facts.add(p + 'n_points', c['n_points'], 'points', src)}; valid: "
           f"{facts.add(p + 'n_valid', c['n_valid'], 'points', src)}, of them unmarked "
           f"{facts.add(p + 'n_unmarked', c['n_unmarked'], 'points', marks_src)} and with a warning mark "
           f"{facts.add(p + 'n_marked', c['n_marked'], 'points', marks_src)}; failed: "
           f"{facts.add(p + 'n_failed', c['n_failed'], 'points', src)}; masked: "
           f"{facts.add(p + 'n_masked', c['n_masked'], 'points', src)}; lattice nodes without a point: "
           f"{facts.add(p + 'n_holes', c['n_holes'], 'points', 'lattice nodes minus points')}"]
    count = lambda name, value, source: facts.add(p + name, value, "points", source)  # noqa: E731
    for name, n in c["per_reason"].items():
        out.append(f"failed, {name}: {count('n_failed_' + name, n, src)}")
    for cls, n in c["per_class"].items():
        out.append(f"failure class {cls}: {count('n_class_' + cls.replace(' ', '_'), n, src)}")
    for name, n in c["per_mark"].items():    # T8-FLAGS item 4: each warning mark with its count (D-167e)
        out.append(f"warning mark {name} ({flag_words.SENTENCES[name]}): "
                   f"{count('n_mark_' + name, n, f'valid points with flags & {name}')}")
    for name, n in c["per_information"].items():                     # counted, not drawn
        out.append(f"information {name} (not a mark, not drawn): "
                   f"{count('n_info_' + name, n, f'valid points with flags & {name}')}")
    sat = count("n_saturated_flag", c["n_saturated_flag"], "flags & SATURATED")
    out.append(f"flagged saturated in the images: {sat}")
    if "n_strain_failed" in c:
        nw = count("n_strain_failed", c["n_strain_failed"], "strain status NO_WINDOW at converged points")
        out.append(f"{style.STRAIN_FAILURE}: {nw}")
        rw = count("n_reduced_window", c["n_reduced_window"], "strain flags REDUCED_WINDOW")
        out.append(f"strain with a reduced window: {rw}")
        sm = count("n_strain_marked", c["n_strain_marked"], "strain values drawn whose strain flags carry a warning "
                   "mark")                                       # T9-PLSREAD: the strain's own mark (D-167e)
        out.append(f"strain with a warning mark of its own (an off-centre window, OFF_CENTRE_WINDOW): {sm}")
    if "n_coloured" in c:
        out.append(f"cells coloured: {count('n_coloured', c['n_coloured'], 'cells drawn with a scale colour')}")
    return panel(out, p)


def panel(lines: list[str], p: str) -> list[str]:
    """In a figure of several panels, each line names its panel: "(a) ..."."""
    return [f"({p[0]}) {line}" for line in lines] if p else lines


def conventions(run, quantity: str | None) -> list[str]:
    out = [style.AXES]
    if quantity in STRAINS:
        out.append(style.TENSOR_SHEAR)
    if any(e.name.lower().endswith(".arw") for e in run.entries[:1]):
        out.append(style.SUPERPIXEL)
    cal = run.effective.calibration
    if (cal is not None and cal.lens_model_sha256) or run.meta["inputs"]["staging"].get("lens"):    # ruling 79 (c)
        out.append(style.LENS_STATEMENT)
    return out


def scale(run, facts: Facts, p: str = "") -> list[str]:
    s = run.scale
    if s is None:
        return ["no image scale in this run", f"scale bar: {facts.get(p + 'scalebar_px').text} px"]
    src = "the run's effective settings (scale)"
    out = [f"image scale: {facts.add('px_per_mm_x', number(s.px_per_mm_x), 'px/mm', src)} px/mm (x), "
           f"{facts.add('px_per_mm_y', number(s.px_per_mm_y), 'px/mm', src)} px/mm (y); source {s.source}; "
           f"{_scale_u(s, facts, src)}",
           f"scale bar: {facts.get(p + 'scalebar_mm').text} mm = {facts.get(p + 'scalebar_px').text} px (x scale)"]
    if p + "scalebar_y_px" in facts:
        out.append(f"vertical scale bar: {facts.get(p + 'scalebar_y_mm').text} mm = "
                   f"{facts.get(p + 'scalebar_y_px').text} px (y scale)")
    if kr103_flag(s):
        out.append("KR-103: the x and y scales differ by more than twice their combined uncertainty")
    return out


def _scale_u(s, facts: Facts, src: str) -> str:
    """The scale's uncertainty; one not given (None) is said to be so, never printed as 0 (ruling 104 (b), F-66 (8))."""
    if s.u_x is None and s.u_y is None:
        return NO_SCALE_U
    parts = ["not given" if u is None else f"{facts.add('scale_u_' + a, number(u), 'px/mm', src)} px/mm"
             for a, u in (("x", s.u_x), ("y", s.u_y))]
    return f"uncertainty {parts[0]} (x), {parts[1]} (y)"


def display(run, md: MapData, facts: Facts, sampled: bool, p: str = "") -> list[str]:
    s = run.effective
    out = [f"subset {facts.add('subset_px', s.subset.size, 'px', 'row A6')} px; step "
           f"{facts.add('step_px', s.points.spacing, 'px', 'row A7')} px; {style.CELL_NOTE}"]
    if md.kind != "status":
        table = colormaps.table_for(md.kind)
        lim = facts.get(p + "colour_limit").text
        lo = f"−{lim}" if md.kind == "diverging" else facts.add(p + "colour_low", 0, md.unit, "0 (sequential)")
        pct = facts.add("percentile", PERCENTILE, "percent", "SFIG.colour_limit_percentile")
        rule = md.limit_rule.replace(f"{PERCENTILE}th", f"{pct}th")
        out.append(f"colour map {table.name} ({table.source_version}); limits {lo} to {lim} {md.unit}, the same in "
                   f"every frame's figure; rule: {rule}")
        sat = facts.add(p + "n_saturated_colour", md.counts["n_saturated_colour"], "points",
                        "valid points beyond the limits")
        out.append(f"saturated beyond the limits (end triangles): {sat}")
        if md.threshold is not None:
            t = facts.add(p + "negative_hatch_threshold", md.threshold, md.unit, "-0.1 x the colour limit")
            n = facts.add(p + "n_hatched", md.counts["n_hatched"], "points", "valid points below the threshold")
            out.append(f"dots: values below {t} {md.unit} (sign in greyscale): {n} cells")
        if md.counts.get("all_zero"):
            out.append("every valid value is 0")
    out.append(f"no-value fill: ground {style.NO_VALUE_GROUND} with a diagonal hatch {style.NO_VALUE_HATCH} on every "
               "failed, masked or hole cell; failed points carry the mark of their class in one ink")
    out.append(f"reference image {run.entries[0].name} at its native grey values (black at 0, white at its full "
               "scale), nearest-pixel display, outside the lattice's cells only" if run.reference is not None
               else run.reference_note)
    out.append(style.DECIMATION)
    if sampled:
        out.append(style.SAMPLED)
    return panel(out, p)


def floor_lines(state: str, report=None, binding=None, facts: Facts | None = None) -> list[str]:
    """FR-026, FR-029: the floor values and binding, or the statement of why there is none."""
    if state == "none":
        return [floors.NOT_MEASURED]
    if state == "not attached":
        return [style.NOT_ATTACHED]
    out = [f"noise floor: {binding.compliance} ({binding.text})", f"A10 summary: {binding.summary}"]
    for r in report.rows():
        v = facts.add(f"floor_{r.component}_{r.statistic.split()[0]}_k{r.k}", r.value, r.unit,
                      "FloorReport.rows() of the floor run")
        unit = "" if r.unit == "1" else f" {r.unit}"                 # strain floors are dimensionless
        out.append(f"floor {r.component}, {r.statistic}, k = {r.k}: {v}{unit}" + (f" ({r.label})" if r.label else ""))
    out += [f"floor label: {lab}" for lab in report.labels]
    out += [floors.CAPTION, style.LENS_FLOOR]
    return out


def labels(run, quantity: str | None) -> list[str]:
    from kdic.analysis_profile import analysis_profile, sentence  # noqa: PLC0415  (T8-FLAGS item 7)
    out = [run.release["label"], sentence(analysis_profile(run.root))]
    if quantity in ("sigma_u", "sigma_v"):
        out.append(PREDICTED_LABEL)
    if run.run_info:
        out += [str(x) for x in run.run_info.get("labels", []) if str(x) not in out]
    return out


def run_a1(run) -> str:
    """Row A1 of the build that made the run (FR-032, FR-036): the name, version and code identity its results file
    records (`meta.code`) and the verification state it recorded (`meta.release`), never the drawing build's,
    which the source section names (review round 1, W1)."""
    code = run.meta["code"]
    return f"{code['name']} {code['version']}, code identity {code['code_identity']}; {run.release['verification']}"


def gpg_rows(run, binding) -> list[dict]:
    """Rows A1-A10 of Table 6.2 from K-DIC's own emitter for the run's effective settings; A1 from `run_a1`."""
    from kdic.report.gpg_tables import table62  # noqa: PLC0415
    keep = [r for r in table62(run.effective, floor_binding=binding) if r.row.startswith("A")]
    return [{"row": r.row, "item": r.item, "value": run_a1(run) if r.row == "A1" else r.value} for r in keep]


def source(run, floor, drawn: dict) -> list[str]:
    out = [f"run folder: {run.name}", f"run id: {run.run_id}", f"result digest: {run.result_digest}",
           f"settings_id (requested; it names the run id): {run.requested.settings_id}",
           f"settings_id (effective, as run): {run.effective.settings_id}",
           f"results file result_refresults2.npz sha256 {run.results_sha256} (depends on the PC that made the run)",
           f"manifest.json sha256 {run.manifest_sha256} (depends on the PC that made the run)",
           f"run made by K-DIC {run.meta['code']['version']}, code identity {run.meta['code']['code_identity']}",
           f"drawn by K-DIC {drawn['version']}, code identity {drawn['code_identity']}; scope guard: "
           f"{drawn['scope_guard']}"]
    if floor is not None:
        out += [f"floor run folder: {floor.name}; run id {floor.run_id}; result digest {floor.result_digest}",
                f"floor settings_id (effective, as run): {floor.effective.settings_id}"]
    return out


def is_sampled(map_w_mm: float, cols: int, step: int) -> bool:
    px = map_w_mm / 25.4 * style.DPI / cols * step
    return px < 1.0 or math.isclose(px, 1.0)
