"""GPG Tables 6.1 and 6.2 emitted from the data model (ARCH 4.1, 4.3; KR-111, KR-200; contracts table61/62).

Provenance: written from KDIC_ARCHITECTURE.md 4.1 and 4.3, validation/GPG_NOTES.md section 6 and the
table contracts (specification level); no third-party code.

The Table 6.2 emitter iterates over the settings fields (each names its row in `metadata["gpg"]`), so a report
cannot omit a setting. No cell is empty; N/A always carries its reason; a field left at its default prints
"default (not justified)" (GPG App. A).
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import Any

from kdic.hardware import NA_NO_CALIBRATION, NOT_PROVIDED, CameraCalibration, HardwareRecord
from kdic.metrology.vsg import vsg
from kdic.settings import AnalysisSettings
from kdic.settings_solve import SEED_WINDOW_MIN

NA_DISP = "N/A (QOI: displacement)"
DEFAULT_MARK = "default (not justified)"
_A_ITEMS = {
    "A1": "DIC software manufacturer, package and version", "A2": "Image filtering", "A3": "Reference image",
    "A4": "Interpolant", "A5": "Matching criterion", "A6": "Subset size", "A7": "Step size",
    "A8": "Subset shape function", "A9": "Data processing and filtering for QOIs",
    "A9a": "Pre-filtering of displacements", "A9b": "Strain tensor", "A9c": "Strain window",
    "A9d": "Virtual strain gauge (VSG) size", "A9e": "Post-filtering of strains", "A9f": "Temporal derivative method",
    "A10": "Noise floor and bias of QOIs (2D: bias caused by out-of-plane motion)",
}
_K_ITEMS = {
    "kdic.optical_lowpass": "Optical low-pass filter (part of image filtering)",
    "kdic.acceptance": "Acceptance rule (a row separate from the criterion)", "kdic.solver": "Convergence (KR-023)",
    "kdic.seeding": "Seeding (KR-042, KR-216)", "kdic.propagation": "Guide and propagation (ARCH 6.2)",
    "kdic.roi": "Region of interest", "kdic.masks": "Masks", "kdic.scale": "Image scale (KR-103)",
    "kdic.calibration": "Camera calibration applied", "kdic.compat": "OpteCAL compatibility switches (KR-140)",
    "kdic.discontinuity": "Discontinuity detection (KR-090; levels 2-4, KR-091)",
    "kdic.provenance_of_choice": "Stated provenance of the settings",
}


@dataclass(frozen=True)
class Row:
    row: str
    item: str
    value: str
    provenance: str = "n/a"
    field: str = ""
    px: float | None = None
    mm: str | None = None
    note: str | None = None
    compliance: str | None = None
    floor_id: str | None = None
    bias_ledger_id: str | None = None
    method: str | None = None


def _mm(s: AnalysisSettings, px: float) -> str | None:
    if s.scale is None:
        return None
    mx, my = px / s.scale.px_per_mm_x, px / s.scale.px_per_mm_y
    return f"{mx:g}" if mx == my else f"{mx:g} x {my:g}"


def _px_text(s: AnalysisSettings, px: int) -> str:
    mm = _mm(s, px)
    return f"{px} px ({mm} mm)" if mm is not None else f"{px} px (px only: no image scale)"


def _points(s: AnalysisSettings) -> tuple[str, int | None]:
    p = s.points
    if p.kind == "points":
        return f"explicit point list ({len(p.coords)} points)", None
    where = {"lattice": "lattice", "line": f"line cut along row {p.row}",
             "band": f"band of rows {p.row} +- {p.m}"}[p.kind]
    return f"{_px_text(s, p.spacing)}; {where}; overlap {s.overlap_percent:.1f} % (GPG2 Eqn 7.2)", p.spacing


def _pm(u: float | None) -> str:
    """A scale uncertainty; one not given (None) is said to be so, never printed as 0 (ruling 104 (b))."""
    return "(uncertainty not given)" if u is None else f"+- {u}"


def _seed_window_text(s: AnalysisSettings) -> str:
    """The seed search window beside the measurement subset (route A, D-150a; KR-042, KR-216)."""
    if s.compat.tm_sqdiff_seed:
        return f"seed search window {s.seed_window} px (compat: OpteCAL's template match at the subset)"
    return (f"seed search window {s.seed_window} px (at least {SEED_WINDOW_MIN} px whatever the subset; D-150a) for "
            f"the {s.subset.size} px measurement subset")


def _render(s: AnalysisSettings, name: str) -> tuple[str, float | None]:
    v: Any = getattr(s, name)
    if name == "image_filtering":
        return ("; ".join(op.describe() for op in v) or "none"), None
    if name == "reference":
        gpg, native = v.gpg_names()
        averaged = f", averaged over the first {v.average_n} images (KR-052)" if v.average_n > 1 else ""
        return f"{gpg} [{native}]{averaged}", None
    if name == "interpolant":
        return f"B-spline degree {v.degree} ({v.boundary} boundary, float64 coefficients, tap rule {v.tap_rule})", None
    if name == "criterion":
        return v.name, None
    if name == "subset":
        adaptive = "" if v.adaptive is None else f"; {v.adaptive.describe()}"      # unit RQ5
        return f"{_px_text(s, v.size)}; {v.shape}; {v.weighting} weighting{adaptive}", v.size
    if name == "points":
        return _points(s)
    if name == "shape_function":
        return f"{v.family} ({v.n_params} parameters; Taylor 1/2 convention), solver {v.solver}", None
    if name == "qoi":
        if not v.has_strain:
            return "QOI: displacement", None
        method = v.strain_method
        order = f" order {method.order}" if method.order else ""
        return f"QOI: {v.quantities} ({method.kind}{order}, {method.gpg_method})", None
    if name == "acceptance":
        return v.describe(), None
    if name == "solver":
        return f"tolerance {v.tol_px} px on the scaled increment, at most {v.max_iter} iterations, " \
               f"fallback {v.fallback}", None
    if name == "seeding":
        return (f"FFT-ZNCC full search, trial rotations +-{v.rotation_range_deg} deg in {v.rotation_step_deg} deg "
                f"steps, feature fallback {v.feature_fallback}, {len(v.positions)} given seed positions, "
                f"uniqueness ratio {v.uniqueness_ratio if v.uniqueness_ratio is not None else 'not applied'}, "
                f"{_seed_window_text(s)}" + ("" if v.rescue is None else f"; {v.rescue.describe()}")), None
    if name == "propagation":
        auto = " (auto = ceil(S/2))" if v.guide_step == "auto" else ""
        return (f"guide step {s.guide_step} px{auto}, guide family {v.guide_family}, batch K = {v.batch}, "
                f"neighbourhood {v.neighbourhood}, retry ladder {v.retry_ladder}, breadth-first {v.breadth_first}"), None
    if name == "roi":
        return ("whole image" if v is None else f"{v.kind} {v.rect or v.sha256 or len(v.vertices)}"), None
    if name == "masks":
        return ("none" if not v else "; ".join(f"{m.kind} ({m.sha256 or f'{len(m.vertices)} vertices'})"
                                               for m in v)), None
    if name == "scale":
        return ("none (px only)" if v is None else
                f"{v.px_per_mm_x} px/mm (x) {_pm(v.u_x)}, {v.px_per_mm_y} px/mm (y) {_pm(v.u_y)}; "
                f"source {v.source}" + ("" if v.note is None else f" ({v.note})")), None
    if name == "calibration":
        return (NA_NO_CALIBRATION if v is None else "applied; rows C1-C6 in Table 6.1"), None
    if name == "compat":
        on = v.switches_on() + (("tap rule",) if s.interpolant.tap_rule == "compat" else ()) + \
            (("breadth-first",) if s.propagation.breadth_first else ())
        return ("all off" if not on else "on: " + ", ".join(on)), None
    if name == "discontinuity":
        alpha = "PROVISIONAL (plan S7b track D)" if v.alpha_field is None else f"{v.alpha_field:g}"
        robust = ("; test (a) against the sensor noise and the neighbours' budget (T8-DISC)" if v.budget else "") + (
            "; a flagged point keeps its value with Flag.JUMP, out of strain (D-167c)" if v.keep else "")
        return f"level {v.level}, the subset tests (KR-090); alpha_field per frame {alpha}{robust}", None
    if name == "optical_lowpass":
        return v, None
    if name == "provenance_of_choice":
        return ("; ".join(f"{k}: {o}" for k, o in v) or "none stated"), None
    raise KeyError(f"no renderer for settings field {name!r}")


def _origin(s: AnalysisSettings, name: str) -> str:
    o = s.origin(name)
    return DEFAULT_MARK if o == "default" else o


def _vsg_row(s: AnalysisSettings) -> Row:
    """Row A9d from S5's VSG calculator (KR-071): px, mm with a scale, and the estimate's label."""
    kind, size = s.qoi.strain_method.kind, s.subset.size
    step = None if s.points.kind == "points" else s.points.spacing
    if kind == "FE_triangle":
        value = "not estimated (FE triangle, GPG App. C.2: plan S8)"
    elif kind != "WG" and step is None:
        value = "N/A (explicit point list: Eqn. 7.3 needs a step)"
    else:
        est = (vsg("WG", size, step) if kind == "WG" else vsg("CD", size, step) if kind == "CD"
               else vsg("PLS", size, step, window_points=s.qoi.window_points))
        return Row("A9d", _A_ITEMS["A9d"], f"{_px_text(s, est.px)}; {est.label}", "computed", "qoi", est.px,
                   _mm(s, est.px))
    return Row("A9d", _A_ITEMS["A9d"], value, "computed", "qoi")


_NO_WINDOW = {"WG": "N/A (C.1: no strain window)", "FE_triangle": "N/A (C.2: no strain window)"}     # RT-3


def _qoi_origin(s: AnalysisSettings, name: str) -> str:
    """The provenance of a row of A9a-A9f: the qoi block's stated origin (provenance_of_choice), else that of the
    QOIProcessing field `name` the row's value is drawn from, "default (not justified)" while it holds its default
    (lead ruling 176 (e)); before, every sub-row took the whole qoi block's."""
    stated = dict(s.provenance_of_choice).get("qoi")
    if stated is not None:
        return DEFAULT_MARK if stated == "default" else stated
    field = next(f for f in dataclasses.fields(s.qoi) if f.name == name)
    return DEFAULT_MARK if getattr(s.qoi, name) == field.default else "user"


def _strain_rows(s: AnalysisSettings) -> list[Row]:
    q = s.qoi
    ids = ("A9a", "A9b", "A9c", "A9d", "A9e", "A9f")
    if not q.has_strain:
        return [Row(r, _A_ITEMS[r], NA_DISP, "n/a", "qoi") for r in ids]
    w = q.effective_window
    pls = q.strain_method.kind == "PLS"                 # A9a: the PLS fit is its own pre-filter (App. C.3)
    pre = "the strain-window fit itself (App. C.3)" if pls else q.prefilter
    a9c = "window_points" if q.window_points is not None else "strain_method"     # CD's 3 points, or no window
    return [Row("A9a", _A_ITEMS["A9a"], pre, _qoi_origin(s, "strain_method" if pls else "prefilter"), "qoi"),
            Row("A9b", _A_ITEMS["A9b"], q.measure, _qoi_origin(s, "measure"), "qoi"),
            Row("A9c", _A_ITEMS["A9c"], f"{w} data points" if w else _NO_WINDOW[q.strain_method.kind],
                _qoi_origin(s, a9c), "qoi"),
            _vsg_row(s),
            Row("A9e", _A_ITEMS["A9e"], q.postfilter, _qoi_origin(s, "postfilter"), "qoi"),
            Row("A9f", _A_ITEMS["A9f"], q.temporal_derivative, _qoi_origin(s, "temporal_derivative"), "qoi")]


def table62(s: AnalysisSettings, *, floor_binding=None, bias_ledger=None, record: dict | None = None) -> tuple[Row, ...]:
    from kdic.verification import a1_text  # noqa: PLC0415
    by_row: dict[str, Row] = {}
    for f in dataclasses.fields(AnalysisSettings):
        rid = f.metadata["gpg"]
        value, px = _render(s, f.name)
        item = _A_ITEMS.get(rid) or _K_ITEMS[rid]
        by_row[rid] = Row(rid, item, value, _origin(s, f.name), f.name, px, None if px is None else _mm(s, px))
    a1 = Row("A1", _A_ITEMS["A1"], a1_text(record), "record" if record else "computed")
    ledger_id = None if bias_ledger is None else bias_ledger.ledger_id
    bias_note = "bias ledger: not attached" if bias_ledger is None else f"bias ledger {ledger_id[:12]}"
    if floor_binding is None:
        a10 = Row("A10", _A_ITEMS["A10"], "NO-FLOOR: no noise floor attached (GPG2 5.4.3 requires one computed with "
                  "the same settings)", "computed", compliance="NO-FLOOR", note=bias_note, bias_ledger_id=ledger_id)
    else:
        a10 = Row("A10", _A_ITEMS["A10"], f"{floor_binding.text}; {floor_binding.summary}", "computed",
                  compliance=floor_binding.compliance, floor_id=floor_binding.floor_id, note=bias_note,
                  bias_ledger_id=ledger_id)
    cal = s.calibration
    if cal is not None and cal.lens_model_sha256:      # spec 003 FR-016 (F7): row A9; the mark, ruling 79 (c)
        a9 = by_row["A9"]
        by_row["A9"] = dataclasses.replace(a9, value=f"{a9.value}; lens distortion: {cal.lens_distortion}")
    order = ["A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9"]
    rows = [a1] + [by_row[r] for r in order] + _strain_rows(s) + [a10]
    return tuple(rows + [r for rid, r in by_row.items() if rid not in order])


def _windowed(image_filtering, original_shape) -> str | None:
    """Row H2's windowing note for a crop op (spec 003 FR-003; R4:887-890; F13)."""
    crop = next((dict(op.params) for op in image_filtering if op.kind == "crop"), None)
    if crop is None:
        return None
    size, where = f"windowed to {crop['width']} x {crop['height']} px", f"crop x0 {crop['x0']}, y0 {crop['y0']}"
    if original_shape is None:
        return f"{size} ({where}; full-frame size not recorded in this run folder)"
    return f"{size} from {original_shape[1]} x {original_shape[0]} ({where})"


def table61(hardware: HardwareRecord | None = None, calibration: CameraCalibration | None = None,
            scale=None, *, image_filtering=(), original_shape=None) -> tuple[Row, ...]:
    """H1-H12 from the sidecar, C1-C6 from the applied calibration; H5 falls back to the settings' scale; H2 notes
    a crop as windowing (spec 003). The provenance column holds the GPG status (required, recommended) of each row."""
    hw = hardware if hardware is not None else HardwareRecord()
    cal = calibration if calibration is not None else CameraCalibration.none()
    window = _windowed(image_filtering, original_shape)
    rows = []
    for r, item, value, status in hw.rows():
        if r == "H2" and window is not None:
            value = f"{value}; {window}"
        if r == "H5" and value == NOT_PROVIDED and scale is not None:
            value = (f"{scale.px_per_mm_x} px/mm (x), {scale.px_per_mm_y} px/mm (y) (ROI average; from the "
                     "analysis settings)")
        rows.append(Row(r, item, value, status, note=status, method=hw.method(r)))
    return tuple(rows + [Row(r, item, value, status, note=status) for r, item, value, status in cal.rows()])


def _row_json(r: Row, keys: tuple[str, ...]) -> dict:
    return {k: getattr(r, k) for k in ("item", "value") + keys}


def table62_document(s: AnalysisSettings, *, rows62: tuple[Row, ...] | None = None, **kw) -> dict:
    """The kdic-table62/1 document; `rows62` reuses rows already emitted by `table62(s, **kw)`."""
    rows = {}
    for r in (rows62 if rows62 is not None else table62(s, **kw)):
        keys = ("compliance", "floor_id", "bias_ledger_id", "provenance", "note") if r.row == "A10" else \
            ("px", "mm", "provenance", "note")
        rows[r.row] = _row_json(r, keys)
    return {"schema": "kdic-table62/1", "qoi": s.qoi.quantities, "settings_id": s.settings_id, "rows": rows}


def table61_document(hardware: HardwareRecord | None = None, calibration: CameraCalibration | None = None,
                     source: str | None = None, scale=None, **window) -> dict:
    rows = table61(hardware, calibration, scale, **window)
    doc: dict = {"schema": "kdic-table61/1", "rows": {r.row: _row_json(r, ("method", "note")) for r in rows}}
    if source is not None:
        doc["source"] = source
    return doc


def to_markdown(rows: tuple[Row, ...], title: str, basis_header: str = "Provenance") -> str:
    esc = lambda t: str(t).replace("|", "\\|")  # noqa: E731
    lines = [f"## {title}", "", f"| Row | Item | Value | {basis_header} |", "|---|---|---|---|"]
    lines += [f"| {r.row} | {esc(r.item)} | {esc(r.value)} | {esc(r.provenance)} |" for r in rows]
    return "\n".join(lines) + "\n"


def gpg_6_2_block(s: AnalysisSettings) -> dict:
    """The `meta.gpg_6_2` block of kdic-refresults/2 (RESULTS_SCHEMA_v2.md section 3)."""
    from kdic.verification import a1_text, load_record  # noqa: PLC0415
    if s.points.kind == "points":
        raise ValueError("kdic-refresults/2 needs a lattice, line or band (step_px); an explicit point list has none")
    gpg, native = s.reference.gpg_names()
    return {
        "software": a1_text(load_record()), "image_filtering": [op.describe() for op in s.image_filtering],
        "reference_image": {"gpg_name": gpg, "native": native}, "interpolant": _render(s, "interpolant")[0],
        "matching_criterion": s.criterion.name, "acceptance": s.acceptance.describe(),
        "subset": {"size_px": s.subset.size, "shape": s.subset.shape, "weighting": s.subset.weighting,
                   **({} if s.subset.adaptive is None else {"adaptive": s.subset.adaptive.describe()})},   # unit RQ5
        "step_px": s.points.spacing,
        "shape_function": {"family": s.shape_function.family, "n_params": s.shape_function.n_params,
                           "details": {"solver": s.shape_function.solver, "quadratic": "Taylor 1/2 convention"}},
        "convergence": {"criterion": "scaled increment at the subset edge (KR-023)", "tol": s.solver.tol_px,
                        "max_iter": s.solver.max_iter},
        "initial_guess": _render(s, "seeding")[0], "propagation": _render(s, "propagation")[0],
        "noise_floor": "-> scores", "bias": "-> scores", "out_of_plane_bias": "-> scores",
    }


def to_json(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True)
