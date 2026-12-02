"""The automated VSG study of GPG2 section 5.4.6 with its figure data (KR-204; D-81k; plan S8 track B, B8).

Provenance: I0 stub written by the S8 I0 agent from plans/S8_S9_TRACKS.md sections 1 and 2; the body written by
the S8 track B builder from KR-204 (the six steps and the verdict rules), ARCH 6.5, GPG2 5.4.6 as KR quotes it
(Tip 5.9, Rec. 5.4, Cautions 5.4-5.6) and the kdic-vsg-study/1 contract; no oracle or third-party code. Lane
VSG-CONTRACT (lead rulings 105 (g), 112 (d)): the document is kdic-vsg-study/2, which adds to /1 the strain measure
(G-1), the record class of the study's analyses (G-2), each cut's start_px on the line (G-3), and the two factors
the rules applied, NOISE_FACTOR and UNDERSAMPLING_STEPS, named constants owned here (G-5).

Steps (KR-204): 1. the series is analysed with the given settings (`kdic.analyse`); 2. the frame is the user's or the
one with the highest 99th percentile of |grad strain| over the ROI; 3. the VSG list is either a window sweep at
fixed subset and step (Tip 5.9: the strain is recomputed only, PLS windows) or a user grid of (subset, step,
method, window), each re-analysed; 4. strain along the user's polyline (default: a horizontal line through the node
of highest |grad strain|), sampled every 1 px by bilinear interpolation of the strain lattice, for exx, eyy and exy
(Rec. 5.4); a cut that crosses a mask or DISCONTINUITY points is refused (Caution 5.4; a cut that stops at one is
trimmed there); 5. the floor at each VSG: the spatial sigma (KR-202) of the same strain settings on the static
images (the first is the floor's reference), step included; 6. the table and the four plots' series.
Inputs (lead ruling 58 1.29 (a), 1.28 (e)): `noise` (an S5 NoiseModel or sigma_I in GL) and `roi_mask_image` (the
mask of a mask ROI) go to every analysis, of the series and of the static images; without a given noise the static
images are analysed with their own noise model, as `k-dic noise-floor` builds it (`floors.floor_noise`; lead ruling
129 (b)), and the series with none (S5's estimate, as `kdic.analyse`). A stated noise-free model (sigma_I =
0, the ruled way to say "no noise") without static images gives a floor of 0 at every VSG; any other model without
static images leaves the rows "not evaluated" (the floor is measured, KR-202).
Rules [prop]: a peak (largest |value| on the cut) not above NOISE_FACTOR (3) x the floor is "noise-inflated"
(Caution 5.5); a peak whose run of samples at or above half its magnitude is narrower than UNDERSAMPLING_STEPS (3)
steps is "undersampled" (Caution 5.6); a component is "converged" when the relative change ||p1| - |p2|| / |p1| of
the peak magnitude (GPG2:3617) between the two smallest significant VSGs is below max(2 SE, 2 %), else "lower
bound" (KR:1704; ARCH 6.5).
SE (lead ruling 51 1.9 (a)): sigma(s1 w1 - s2 w2) / |p1|. Both peaks are strains of one run, so |p1| - |p2| is, to
first order, one linear form of its displacements: w1, w2 are the peaks' forms (the strain-operator rows of the
lattice nodes the cut sample reads, times its bilinear weights), s1, s2 the peaks' signs; its sigma is track A's
`propagate.linear_operator_sigma` (KR-080's sigma through the linear strain operator, KR:784). Where that sigma is
not computed (no form for WG, peaks of different analyses in a user grid, A's reason), a change
below 2 % still converges (the threshold is at least 2 %), and any larger change is the conservative "lower bound",
with the reason in the labels.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from kdic.metrology.vsg_cut import cut_profile, cut_samples  # noqa: F401  (G-3; moved, re-exported)

COMPONENTS = ("exx", "eyy", "exy")
SCHEMA = "kdic-vsg-study/2"     # lane VSG-CONTRACT (lead rulings 105 (g), 112 (d)); /1 before it
# The study's two factors, named and owned here and recorded in the document (lead ruling 105 (g) G-5, 112 (d)) [prop]:
NOISE_FACTOR = 3                # Caution 5.5: a peak not above NOISE_FACTOR x the floor is noise-inflated
UNDERSAMPLING_STEPS = 3         # Caution 5.6: a peak narrower than UNDERSAMPLING_STEPS steps is undersampled
NOT_EVALUATED = "not evaluated (no static images)"
FRAME_RULE = "99th percentile of |grad strain|"


def rule_label(noise_factor, steps) -> str:
    """The rules' label, built from the factors the study applies (one owner of the numbers; G-5)."""
    return (f"noise-inflated: |peak| <= {noise_factor} x floor (Caution 5.5) [prop]; undersampled: narrower than "
            f"{steps} steps (Caution 5.6) [prop]; converged: relative change below max(2 SE, 2 %) (KR-204; ARCH 6.5) "
            "[prop]")


_METHODS = {"WG": ("WG", None), "CD": ("CD", None), "PLS1": ("PLS", 1), "PLS3": ("PLS", 3),
            "FE_triangle": ("FE_triangle", None)}
def labels() -> tuple:
    """The document's labels, the rules' label built from the factors in force when the study runs (ruling 153 (a)
    G2: the label states the rule the document's noise_factor and undersampling_steps record)."""
    return ("VSG per setting by KR-071 (Eqn. 7.3 estimate; App. C.1 for WG)",
            "floor k = 1: spatial sigma of the same strain settings on the static images (KR-202), step included",
            "peak: the largest |value| on the cut, sampled every 1 px by bilinear interpolation of the strain lattice",
            rule_label(NOISE_FACTOR, UNDERSAMPLING_STEPS),
            "SE = sigma(w1 - w2) / |p1|: the two peaks' linear forms in the displacements, signed by the peaks, "
            "propagated by track A's linear_operator_sigma (lead ruling 51 1.9 (a))")


LABELS = labels()
STATED_FLOOR = ("floor k = 1: 0 at every VSG, from a stated noise-free model (sigma_I = 0) and no static images "
                "(lead ruling 58 1.29 (a))")


@dataclass(frozen=True)
class VSGRow:
    component: str
    vsg_px: float
    vsg_mm: float | None
    peak: float | None
    peak_xy: Any
    floor_k1: float | None
    verdict: str


@dataclass(frozen=True, eq=False)
class VSGStudy:
    """The table (VSGRow per setting and component), the per-component verdicts and the kdic-vsg-study/2 document
    (without its `release` block until `study_json` adds it)."""

    table: tuple
    verdicts: tuple
    document: dict
    selection: dict | None = None     # the KR-200 block's input: the selected setting with its verdicts (KR:1715)


# ---------------------------------------------------------------- the rules
def row_verdict(peak, floor_k1, width_px, step_px, *, have_floor) -> str:
    if not have_floor:
        return NOT_EVALUATED
    noisy = peak is None or floor_k1 is None or abs(peak) <= NOISE_FACTOR * floor_k1
    narrow = width_px is not None and width_px < UNDERSAMPLING_STEPS * step_px
    return {(True, True): "noise-inflated and undersampled", (True, False): "noise-inflated",
            (False, True): "undersampled", (False, False): "significant"}[(noisy, narrow)]


def component_verdict(vsgs, peaks, row_verdicts, *, se):
    """(verdict, (vsg1, vsg2) or None, relative change or None, threshold or None, note or None) of one component.
    se(k1, k2) -> (sigma of |p_k1| - |p_k2|, or None; its label or the reason), k1, k2 indices of the lists."""
    if all(v == NOT_EVALUATED for v in row_verdicts):
        return NOT_EVALUATED, None, None, None, None
    sig = sorted((vsgs[k], k) for k, r in enumerate(row_verdicts) if r == "significant")
    if len(sig) < 2:
        return "lower bound", None, None, None, None
    (v1, k1), (v2, k2) = sig[0], sig[1]
    p1, p2 = peaks[k1], peaks[k2]
    rel = abs(abs(p1) - abs(p2)) / abs(p1)                  # peak magnitudes (GPG2:3617)
    sigma, note = se(k1, k2)
    pair = (float(v1), float(v2))
    if sigma is None:                                       # max(2 SE, 2 %) >= 2 %: only a change below 2 % is shown
        return ("converged" if rel < 0.02 else "lower bound"), pair, float(rel), None, note
    threshold = max(2 * float(sigma) / abs(p1), 0.02)
    return ("converged" if rel < threshold else "lower bound"), pair, float(rel), float(threshold), note


def _grad_mag(grids, step):
    total = 0.0
    for c in COMPONENTS:
        gy, gx = np.gradient(np.asarray(grids[c], dtype=float), step, axis=(-2, -1))
        total = total + gx * gx + gy * gy
    return np.sqrt(total)


def highest_gradient_frame(grids, step) -> int:
    """The 1-based frame whose 99th percentile of |grad strain| (all three components, NaN-aware) is highest."""
    mag = _grad_mag(grids, step)
    p99 = [np.nanpercentile(f, 99) if np.isfinite(f).any() else -np.inf for f in mag]
    return int(np.argmax(p99)) + 1


def _peak(dist, xs, ys, vals):
    if not np.isfinite(vals).any():
        return None, None, None
    i = int(np.nanargmax(np.abs(vals)))
    half = abs(vals[i]) / 2
    run = np.isfinite(vals) & (np.abs(vals) >= half) & (np.sign(vals) == np.sign(vals[i]))
    a = b = i
    while a > 0 and run[a - 1]:
        a -= 1
    while b < len(vals) - 1 and run[b + 1]:
        b += 1
    return i, [float(xs[i]), float(ys[i])], float(dist[b] - dist[a] + 1.0)


# ---------------------------------------------------------------- the study
def _analyse(images, settings, **kw):
    from kdic.commands.analyse import analyse
    return analyse(list(images), settings, **kw)


def _noise_free(noise) -> bool:
    """A stated noise-free model: sigma_I = 0 as a number, or an S5 NoiseModel whose two curves are that statement."""
    if isinstance(noise, (int, float)) and not isinstance(noise, bool):
        return float(noise) == 0.0
    curves = (getattr(noise, "reference", None), getattr(noise, "current", None))
    return all(c is not None and not c.level and c.slope == 0.0 and c.intercept == 0.0 for c in curves)


def _with(settings, setting):
    from kdic.settings import QOIProcessing, StrainMethod, Subset, lattice
    kind, order = _METHODS[setting["method"]]
    qoi = QOIProcessing(quantities="both", strain_method=StrainMethod(kind, order=order),
                        measure=settings.qoi.measure, window_points=None if kind == "CD" else setting["window_points"])
    return dataclasses.replace(settings, subset=Subset(int(setting["subset"])), points=lattice(int(setting["step"])),
                               qoi=qoi)


def _setting_of(settings) -> dict:
    q = settings.qoi.strain_method
    name = f"PLS{q.order}" if q.kind == "PLS" else q.kind
    return {"subset": int(settings.subset.size), "step": int(settings.points.spacing), "method": name,
            "window_points": settings.qoi.effective_window}


def _plan(settings, windows, grid):
    if not settings.qoi.has_strain:
        raise ValueError("the VSG study needs a strain QOI in the settings (GPG row A9: method and measure)")
    if grid is not None:
        return "user grid", [dict(g) for g in grid]
    sm = settings.qoi.strain_method
    if sm.kind != "PLS":
        raise ValueError("a window sweep needs a PLS strain method (CD's window is 3 points and WG has none); fix: "
                         "set PLS1 or PLS3 in the settings, or give a user grid of settings")
    base = _setting_of(settings)
    unknowns = (sm.order + 1) * (sm.order + 2) // 2
    wins = [w for w in (range(3, 32, 2) if windows is None else windows) if w * w >= unknowns]
    return "window sweep", [{**base, "window_points": int(w)} for w in wins]


def _blocked(result):
    """(F, P) points a cut may not cross: DISCONTINUITY or MASKED, or CONVERGED with an excluded flag bit (a failed
    point is only a missing value)."""
    from kdic.metrology.strain import strain_points
    from kdic.status import Status
    status = np.asarray(result.status)
    flagged = (status == Status.CONVERGED) & ~strain_points(result)
    return (status == Status.DISCONTINUITY) | (status == Status.MASKED) | flagged


def record_of(results) -> dict:
    """The study's record class (lead ruling 105 (g) G-2): RECORD when every analysis it ran is a record, else
    NON-RECORD with their reasons in first-seen order; an analysis without a record class is "no record class", as
    k-dic report reads a run (ARCH 2.1 rule 7). Each analysis's block is kdic.io.provenance.record_status's."""
    cls, reasons = "RECORD", []
    for res in results:
        block = dict(getattr(res, "blocks", {}) or {}).get("record") or {}
        if block.get("class") == "RECORD":
            continue
        cls = "NON-RECORD"
        for reason in list(block.get("reasons") or []) or ["no record class"]:
            if reason not in reasons:
                reasons.append(reason)
    return {"class": cls, "reasons": reasons}


def _lattice(result, step):
    from kdic.metrology.strain import lattice_indices
    ix, iy, shape = lattice_indices(result.x, result.y, step)
    return ix, iy, shape, float(result.x.min()), float(result.y.min())


def vsg_study(images, settings, *, static=None, windows=None, grid=None, line=None, frame=None, select=None,
              noise=None, roi_mask_image=None):
    """A VSGStudy: the table, the verdicts and the four plots' series (kdic-vsg-study/2). select: the user's setting,
    a 1-based VSG index of the table (KR-204's "once the user selects a setting"; lead ruling 51 1.9 (j)); noise and
    roi_mask_image: `kdic.analyse`'s, for every analysis (lead ruling 58 1.29 (a), 1.28 (e))."""
    from kdic.metrology.floors import FloorError, floor_noise, spatial_sigma
    from kdic.metrology.strain import STRAIN_OK, strain_for_result, to_grid
    from kdic.metrology.vsg_se import se_source
    mode, plan = _plan(settings, windows, grid)
    if select is not None and not 1 <= int(select) <= len(plan):
        raise ValueError(f"the selection {select} is not a row of the table (settings 1 to {len(plan)}); fix: give "
                         "--select N with N one of the table's VSG indices")
    stated = not static and _noise_free(noise)                  # the stated noise-free floor (R58 1.29 (a))
    cache, have_floor = {}, bool(static) or stated
    kw = {k: v for k, v in (("noise", noise), ("roi_mask_image", roi_mask_image)) if v is not None}
    # the floor's analysis: the given noise, else the static images' own model (lead ruling 129 (b))
    floor_kw = {**kw, "noise": floor_noise(static, noise)} if static else None

    def results(s):
        key = (s.subset.size, s.points.spacing)
        if key not in cache:
            cache[key] = (_analyse(images, s, **kw), _analyse(static, s, **floor_kw) if static else None)
        return cache[key]

    first, _ = results(_with(settings, plan[0]) if mode == "user grid" else settings)
    step0 = int(settings.points.spacing if mode == "window sweep" else plan[0]["step"])
    ix, iy, shape, x0, y0 = _lattice(first, step0)
    f0 = strain_for_result(first, _with(settings, plan[0]) if mode == "user grid" else settings)
    grids = {c: to_grid(getattr(f0.strain, c), ix, iy, shape) for c in COMPONENTS}
    rule = "user" if frame is not None else FRAME_RULE
    frame = int(frame) if frame is not None else highest_gradient_frame(grids, step0)
    if line is None:
        mag = _grad_mag({c: g[frame - 1] for c, g in grids.items()}, step0)
        i, _ = np.unravel_index(int(np.nanargmax(np.where(np.isfinite(mag), mag, -1.0))), mag.shape)
        line = [(x0, y0 + i * step0), (x0 + (shape[1] - 1) * step0, y0 + i * step0)]
    rows, cuts, entries = [], [], {c: [] for c in COMPONENTS}
    for n, setting in enumerate(plan):
        s = _with(settings, setting)
        res, floor_res = results(s)
        field = strain_for_result(res, s)
        jx, jy, shp, ax, ay = _lattice(res, s.points.spacing)
        ok_nodes = to_grid(np.ones(res.n_points), jx, jy, shp) > 0.5
        blocked = to_grid(_blocked(res)[frame - 1].astype(float), jx, jy, shp) > 0.5
        floors = dict.fromkeys(COMPONENTS, 0.0) if stated else {}
        if static:
            ff = strain_for_result(floor_res, s)
            for c in COMPONENTS:
                vals = np.where(ff.status == STRAIN_OK, getattr(ff.strain, c), np.nan)
                try:
                    floors[c] = spatial_sigma(vals)
                except FloorError:
                    floors[c] = None
        vsg_px = float(field.vsg.px)
        vsg_mm = None if field.vsg_mm is None else float(field.vsg_mm[0])
        for c in COMPONENTS:
            values = to_grid(getattr(field.strain, c)[frame - 1], jx, jy, shp)
            d, xs, ys, v, start = cut_samples(line, values, ok_nodes, blocked, ax, ay, s.points.spacing)
            i, xy, width = _peak(d, xs, ys, v)
            peak = None if i is None else float(v[i])
            fl = floors.get(c)
            rows.append(VSGRow(c, vsg_px, vsg_mm, peak, xy, fl,
                               row_verdict(peak, fl, width, s.points.spacing, have_floor=have_floor)))
            entries[c].append((res, s, peak, xy, n, c))
            cuts.append({"component": c, "vsg_px": vsg_px, "start_px": start, "distance_px": _list(d),
                         "x_px": _list(xs), "y_px": _list(ys), "values": _list(v)})
    verdicts, notes = [], []
    for c in COMPONENTS:
        rs = [r for r in rows if r.component == c]
        v, pair, rel, thr, note = component_verdict([r.vsg_px for r in rs], [r.peak for r in rs],
                                                    [r.verdict for r in rs], se=se_source(entries[c], frame))
        verdicts.append({"component": c, "verdict": v, "vsg_pair_px": None if pair is None else list(pair),
                         "relative_change": rel, "threshold": thr})
        if note:
            notes.append(f"{c}: {note}")
    record = record_of([r for pair in cache.values() for r in pair if r is not None])
    doc = _document(first, settings, static, windows, grid, mode, frame, rule, line, plan, rows, verdicts, cuts,
                    record)
    doc["labels"] += notes + ([STATED_FLOOR] if stated else [])
    selection = None
    if select is not None:
        k = int(select) - 1
        mine = rows[3 * k:3 * k + 3]
        study = {v["component"]: v["verdict"] for v in verdicts}
        doc["selected"] = {**plan[k], "verdict": [{"component": r.component, "row": r.verdict,  # SC-2 (R58 1.29 (e))
                                                   "study": study[r.component]} for r in mine]}
        selection = {"setting": dict(plan[k]), "vsg_px": mine[0].vsg_px, "vsg_mm": mine[0].vsg_mm,
                     "row_verdicts": {r.component: r.verdict for r in mine},
                     "verdicts": study}
    return VSGStudy(tuple(rows), tuple(verdicts), doc, selection)


def _list(a):
    return [None if not np.isfinite(x) else float(x) for x in np.asarray(a, dtype=float)]


def _document(first, settings, static, windows, grid, mode, frame, rule, line, plan, rows, verdicts, cuts, record):
    from kdic.io.runstore import sha256_file
    from kdic.release import release_identity
    table = [{"component": r.component, "setting": plan[k // 3], "vsg_px": r.vsg_px, "vsg_mm": r.vsg_mm,
              "peak": r.peak, "peak_xy": r.peak_xy, "floor_k1": r.floor_k1, "verdict": r.verdict}
             for k, r in enumerate(rows)]
    series = {"cut": cuts, "peak_vs_vsg": [], "floor_vs_vsg": [], "peak_vs_floor": []}
    for c in COMPONENTS:
        rs = [r for r in rows if r.component == c]
        vs_, pk, fl = [r.vsg_px for r in rs], [r.peak for r in rs], [r.floor_k1 for r in rs]
        series["peak_vs_vsg"].append({"component": c, "vsg_px": vs_, "peak": pk})
        series["floor_vs_vsg"].append({"component": c, "vsg_px": vs_, "floor_k1": fl})
        series["peak_vs_floor"].append({"component": c, "floor_k1": fl, "peak": pk})
    return {"schema": SCHEMA, "release": release_identity(),
            "measure": settings.qoi.measure, "record": record,                          # G-1, G-2
            "noise_factor": NOISE_FACTOR, "undersampling_steps": UNDERSAMPLING_STEPS,  # G-5
            "inputs": {"images_sha256": list(first.image_sha256), "settings_id": settings.settings_id,
                       "static_sha256": None if not static else [sha256_file(p) for p in static],
                       "windows": None if mode != "window sweep" else [p["window_points"] for p in plan],
                       "grid": None if grid is None else [dict(g) for g in grid]},
            "mode": mode, "frame": {"index": int(frame), "rule": rule},
            "line": {"vertices_px": [[float(a), float(b)] for a, b in line]}, "table": table,
            "verdicts": verdicts, "selected": None, "series": series, "labels": list(labels())}


def study_json(study: VSGStudy) -> str:
    """The document's bytes as written: strict JSON (no NaN), sorted keys."""
    return json.dumps(study.document, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def table_text(study: VSGStudy) -> str:
    """The table in the format of the guide's example (GPG2:3614-3620; KR-204 (d), format only): per component and
    VSG, the VSG in px and mm, the peak +- the k = 1 floor, and the verdict; then each component's verdict."""
    head = ["| Component | VSG (px) | VSG (mm) | Peak | Floor (k = 1) | Verdict |", "|---|---|---|---|---|---|"]
    fmt = lambda v, f: "n/a" if v is None else f.format(v)  # noqa: E731
    lines = [f"| {r.component} | {r.vsg_px:g} | {fmt(r.vsg_mm, '{:.3g}')} | {fmt(r.peak, '{:.4g}')} m/m "
             f"± {fmt(None if r.floor_k1 is None else r.floor_k1 * 1e6, '{:.3g}')} µm/m | "
             f"{fmt(r.floor_k1, '{:.3g}')} | {r.verdict} |" for r in study.table]
    tail = [f"- {v['component']}: {v['verdict']}" + ("" if v["vsg_pair_px"] is None else
            f" (VSG {v['vsg_pair_px'][0]:g} to {v['vsg_pair_px'][1]:g} px: relative change "
            f"{v['relative_change']:.3g}, threshold {fmt(v['threshold'], '{:.3g}')}"
            f"{' (SE not computed)' if v['threshold'] is None else ''})") for v in study.verdicts]
    return "\n".join(head + lines + [""] + tail)
