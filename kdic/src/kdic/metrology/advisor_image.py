"""The KR-080 predictor on the reference image, the pre-test mode and the run prediction (KR-083, KR-224's kdic
side; plan S8 track P).

Provenance: I0 stub written by the S8 I0 agent from plans/S8_S9_TRACKS.md section 2 (interface stubs); bodies written
by the S8 track P builder from KR-080 (Cov(p) = H^-1 (sum SD^T SD var) H^-1, KR:782-786), KR-081, KR-083 (KR:837-856),
KR-224, track P's rules (noise source, FA-GN, point set) and lead ruling 45 (b); no oracle, harness or third-party
code. A signature changes only through the lead (plans/logs/S89_NOTES.md).

The predictor (P1). KR-083's "displacement noise n (KR-080 predictor)" is computed before any correlation through the
one canonical covariance path, A-H1's `PairSolver.response` (plan section 2 rule 3): on the pair (reference,
reference) built by `PairSolver.build` at q = 0 with gain 1 (a noise-free exact registration, where S6's response is
EV3's sandwich) and the noise model of the caller's noise source, at the given points, with no solve. Per point it
gives sigma_u and sigma_v (true units, px); n is the RMS of sigma_v over the points with a finite prediction (KR-080
(a)'s form; D-99f; ruling 45 (b)), n_u the RMS of sigma_u beside it, and a point whose response does not exist is NaN
and counted. l10% and the MEI stay S5's SG theory (`advisor.predict_row`; the MEI is n l10%, S5's product, at this n).
The pair reaches `screen.ImagePair.build` through `PairSolver.build` with no saturation masks: the margin and the
full-scale rule apply and PREP's masks do not, which is acceptable for a q = 0 prediction (STAGE_B_SEAMS F3).

Noise source (KR:831): the static pair or series the caller gives (through S5's KR-081 model, the call `k-dic analyse
--static` makes), else a sigma_I the caller gives, else none, and then n, sigma and mei are null with NO_NOISE_SOURCE.
The single-image estimate that `PairSolver.build` falls back to is never a KR-083 source, so no pair is built without
a source. FA-GN: n, sigma and mei are null with S6's FAGN_SIGMA_WITHHELD (ruling 19 (d)).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from kdic.commands.solve_points import _image
from kdic.core import grid
from kdic.core.pairsolve import PairSolver
from kdic.core.subset import SubsetGeometry
from kdic.io.images import read_image
from kdic.metrology import advisor as s5
from kdic.metrology import uncertainty as uq
from kdic.theory.windows import describe as describe_window

NO_NOISE_SOURCE = "no noise source: no static pair or sigma_I given (KR-083)"
# S6's text (lane/S6 metrology/uncertainty.py:50, rulings 18 and 19 (d)); this base predates it, so the text is quoted
# here until S6 lands, and S6's own constant is used from then on (one text).
FAGN_SIGMA_WITHHELD = getattr(uq, "FAGN_SIGMA_WITHHELD",
                              "not validated for FA-GN: per-point sigma under-predicts at small subsets")
NO_PREDICTION = "no point has a finite predicted sigma (every subset's response is missing)"
NO_RESPONSE = ("the KR-080 predictor needs PairSolver.response (plan S8 track A, hook commit A-H1), which is not in "
               "this build")
PREDICTOR_VERSION = ("KR-080 predictor: PairSolver.response on (reference, reference) at q = 0, gain 1, no solve "
                     "(plan S8 track P)")
LABEL_IMAGE = ("n from the KR-080 predictor on the reference image and the noise source (before any correlation); "
               "l10% and MEI from S5's SG theory")
_SHAPES = {"affine": "affine6", "affine6": "affine6", "1": "affine6", "quadratic": "quadratic12",
           "quadratic12": "quadratic12", "2": "quadratic12"}


@dataclass(frozen=True)
class NoiseSource:
    """KR-083's noise input (KR:831): kind "static" (a static pair or series, through S5's KR-081 model) or
    "sigma_i" (a given sigma_I); `static_sha256` names the static images."""

    kind: str
    model: Any
    sigma_i: float | None
    static_sha256: tuple[str, ...]

    def to_dict(self) -> dict:
        """The `advisor_inputs.noise_source` record: kind, sigma_I, the static images' sha256 and the model kind."""
        return {"kind": self.kind, "model": self.model.model, "sigma_i": self.sigma_i,
                "static_sha256": list(self.static_sha256)}


def noise_source(*, static=None, sigma_i=None) -> NoiseSource | None:
    """The noise rule: a static pair or series (paths, LoadedImage or arrays), else sigma_I in GL, else None."""
    from kdic.image import noise_model as nm  # noqa: PLC0415

    if static is not None:
        loaded = [read_image(f) if isinstance(f, (str, Path)) else f for f in static]    # IMG-2: the files' names
        frames = [_image(f, "static") for f in loaded]
        if len(frames) < 2:
            raise ValueError("a static noise source needs a pair or a series: at least two images (KR-081)")
        return NoiseSource("static", nm.build_noise_model(reference_static=loaded), None, tuple(f[2] for f in frames))
    if sigma_i is not None:
        s = float(sigma_i)
        if not (math.isfinite(s) and s > 0):
            raise ValueError(f"sigma_I must be a positive number of grey levels, got {sigma_i!r}")
        return NoiseSource("sigma_i", nm.build_noise_model(sigma=s), s, ())
    return None


def candidate_settings(settings, size: int):
    """The user's settings at another subset size (shape and weighting kept)."""
    return dataclasses.replace(settings, subset=dataclasses.replace(settings.subset, size=int(size)))


def run_points(settings, shape, roi_mask_image=None) -> np.ndarray:
    """(P, 2) x, y of the points a run of `settings` requests on an image of `shape`, as `field.prepare` computes
    them (`grid.roi_mask_for`, then `grid.requested_points`; KR-083 (d), ruling 45 (b))."""
    roi0 = grid.roi_mask_for(settings, tuple(shape), roi_mask_image)
    xs, ys, _, _ = grid.requested_points(settings.points, tuple(shape), roi0,
                                         SubsetGeometry.from_settings(settings.subset))
    return np.column_stack([xs, ys])


def _points(points) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] < 1:
        raise ValueError(f"points must be an (n, 2) array of integer x, y with n >= 1, got shape {p.shape}")
    if not (np.all(np.isfinite(p)) and np.all(p == np.rint(p))):
        raise ValueError("points must be integer pixel centres (non-integer points are not in this build)")
    return p


def _rms(a: np.ndarray) -> float | None:
    ok = a[np.isfinite(a)]
    return float(np.sqrt(np.mean(ok ** 2))) if ok.size else None


def _null(n: int, reason: str) -> dict:
    return {"points": n, "missing": n, "sigma_u": None, "sigma_v": None, "n_u": None, "n_v": None, "n": None,
            "reason": reason}


def _response():
    fn = getattr(PairSolver, "response", None)
    if fn is None:
        raise RuntimeError(NO_RESPONSE)
    return fn


def build_pair(settings, reference, noise, *, full_scale=None) -> PairSolver:
    """The prediction's pair (reference, reference) with the noise source's model (never a single-image estimate)."""
    return PairSolver.build(reference, reference, settings, noise=noise.model, full_scale=full_scale)


def from_pair(solver: PairSolver, points) -> dict:
    """P1 on a built pair: per-point sigma_u, sigma_v at q = 0, gain 1 (no solve) and their RMS per component."""
    pts = _points(points)
    n, basis = pts.shape[0], solver.basis
    xs, ys = np.ascontiguousarray(pts[:, 0]), np.ascontiguousarray(pts[:, 1])
    _, cov = _response()(solver, xs, ys, np.zeros((n, basis.n_params)), np.ones(n), np.ones(n, dtype=bool),
                         basis=basis, covariance=True)
    with np.errstate(invalid="ignore"):
        su, sv = np.sqrt(cov[:, 0, 0]), np.sqrt(cov[:, basis.n_mono, basis.n_mono])
    n_u, n_v = _rms(su), _rms(sv)
    return {"points": n, "missing": int(np.count_nonzero(~(np.isfinite(su) & np.isfinite(sv)))), "sigma_u": su,
            "sigma_v": sv, "n_u": n_u, "n_v": n_v, "n": n_v, "reason": None if n_v is not None else NO_PREDICTION}


def kr080_prediction(settings, reference, noise, *, points) -> dict:
    """Per-point sigma_u, sigma_v and their RMS per component before any correlation (KR:834).

    settings: the job's `AnalysisSettings`; reference: a path, LoadedImage or integer array; noise: a NoiseSource or
    None; points: (n, 2) integer x, y. Returns {points, missing, sigma_u, sigma_v, n_u, n_v, n, reason}; n = n_v.
    """
    return predict_points(settings, noise, _points(points), lambda: build_pair(settings, reference, noise))


def predict_points(settings, noise, pts, pair) -> dict:
    """The noise and FA-GN rules, then P1 on the pair that `pair()` gives (built here, or kept by the stream)."""
    if noise is None:
        return _null(pts.shape[0], NO_NOISE_SOURCE)
    if settings.shape_function.solver == "fagn":
        return _null(pts.shape[0], FAGN_SIGMA_WITHHELD)
    return from_pair(pair(), pts)


# ------------------------------------------------------------------ k-dic advise --reference (the sweep)
def describe_points(settings) -> str:
    """The point set in words, for the sweep and the prediction document."""
    p, roi = settings.points, settings.roi
    where = ""
    if roi is not None:
        what = {"rectangle": lambda: "rectangle " + ",".join(str(v) for v in roi.rect),
                "polygon": lambda: f"polygon of {len(roi.vertices)} vertices"}.get(roi.kind, lambda: "mask image")
        where = f" inside the ROI ({what()})"
    if p.kind == "line":
        return f"line cut along row {p.row} ({p.spacing} px apart){where}"
    if p.kind == "band":
        return f"band of rows {p.row} +- {p.m} ({p.spacing} px apart){where}"
    if p.kind == "points":
        return f"{len(p.coords)} listed points"
    return f"lattice, step {p.spacing} px{where}"


def shape_family(shape) -> str:
    """S5's --shape spelling as the engine's family (the engine has affine6 and quadratic12 only)."""
    family = _SHAPES.get(str(shape))
    if family is None:
        raise ValueError(f"KR-083 (d): the image predictor runs the engine's shape functions only, not {shape!r}; "
                         "fix: use --shape affine or quadratic")
    return family


def image_sweep(reference, noise, settings, sizes, *, target_noise=None, target_l10=None, roi_mask_image=None,
                feature_size_px=None) -> dict:
    """The sweep of KR-083 with P1's n per candidate size on the run's points, S5's l10% and S5's rule (`_recommend`).

    settings: the user's settings (point set, ROI, shape function); sizes: S5's candidate grid. Raises ValueError
    without a noise source (NO_NOISE_SOURCE) or for a refused setting."""
    if noise is None:
        raise ValueError(f"KR-083 (d): {NO_NOISE_SOURCE}; fix: give --static A B or --sigma-i GL")
    import warnings  # noqa: PLC0415

    from kdic.settings import GPGRuleWarning  # noqa: PLC0415

    order = s5.shape_order(settings.shape_function.family)
    shape = _image(reference, "reference")[0].shape
    rows, table = [], []
    for size in s5.parse_sizes(sizes):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", GPGRuleWarning)    # the GPG flags are printed below (KR-083 (ii))
            cand = candidate_settings(settings, size)
        pred = kr080_prediction(cand, reference, noise, points=run_points(cand, shape, roi_mask_image))
        theory = s5.predict_row(size, order, 1.0)               # l10% does not depend on sigma_d
        n = math.nan if pred["n"] is None else pred["n"]
        rows.append(dataclasses.replace(theory, n_px=n, mei_px2=n * theory.l10_px))
        table.append({"size": size, "n_px": pred["n"], "n_u_px": pred["n_u"], "points": pred["points"],
                      "missing": pred["missing"], "l10_px": theory.l10_px,
                      "mei_px2": None if pred["n"] is None else n * theory.l10_px})
    recommended, text = s5._recommend(rows, target_noise, target_l10)
    step = None if settings.points.kind == "points" else settings.points.spacing
    flagged = recommended if recommended is not None else rows[0].size
    return {"theory_version": f"{s5.THEORY_VERSION}; {PREDICTOR_VERSION}", "point_set": describe_points(settings),
            "noise_source": noise.to_dict(), "shape_function": settings.shape_function.family, "rows": table,
            "recommended": recommended, "recommendation": text,
            "warnings": list(s5.rule_of_thumb_warnings(flagged, step, feature_size_px)),
            "labels": [s5.LABEL_PREDICTED, LABEL_IMAGE]}


def sweep_lines(doc: dict) -> list[str]:
    """The printed form of `image_sweep`'s document."""
    def f(v, spec):
        return "-" if v is None else format(v, spec)
    lines = ["K-DIC settings advisor (KR-080 predictor on the reference image)", "",
             f"point set: {doc['point_set']}", f"noise source: {doc['noise_source']['kind']}", "",
             "| S [px] | n [px] | n_u [px] | points | no prediction | l10% [px] | MEI [px^2] |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['size']} | {f(r['n_px'], '.4g')} | {f(r['n_u_px'], '.4g')} | {r['points']} | {r['missing']} | "
              f"{r['l10_px']:.2f} | {f(r['mei_px2'], '.4g')} |" for r in doc["rows"]]
    lines += ["", doc["recommendation"]] + [f"GPG flag: {w}" for w in doc["warnings"]]
    return lines + [""] + [f"Label: {label}" for label in doc["labels"]]


def pretest(static, settings, *, target, k=3, why, sizes=None):
    """KR-083 (i) (KR:841): provisional settings and the predicted and measured floors (`metrology/advisor_pretest.py`
    holds the mode; this is its entry as the plan names it). Returns an `advisor_pretest.PreTest`."""
    from kdic.metrology import advisor_pretest  # noqa: PLC0415

    return advisor_pretest.pretest(static, settings, target=target, k=k, why=why, sizes=sizes)


def dumps(doc: dict) -> str:
    """The one serialisation of a prediction document (the one-job form and every stream line): sorted keys, no
    spaces, no NaN."""
    import json  # noqa: PLC0415

    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _window(settings) -> str:
    return "square" if settings.subset.shape == "square" else "disc"


def _vsg(settings, order: int) -> tuple[float | None, str | None]:
    """The VSG of S5's theory: the subset size for displacement (S5's `to_prediction`), else the strain VSG."""
    q, size = settings.qoi, settings.subset.size
    if not q.has_strain:
        return float(size), None
    m, step = q.strain_method, None if settings.points.kind == "points" else settings.points.spacing
    names = {"WG": "WG", "CD": "CD", "PLS": f"PLS{m.order}"}
    try:
        spec = s5.StrainSpec(names[m.kind], step=None if m.kind == "WG" else step,
                             half_width=(q.window_points - 1) // 2 if m.kind == "PLS" else None)
        row = s5.predict_row(size, order, 1.0, _window(settings), spec)
    except (KeyError, ValueError, TypeError) as exc:
        return None, f"S5's theory gives no VSG for strain method {m.kind} on this point set ({exc})"
    return float(row.strain_vsg_px), None


def prediction_document(settings, reference_sha256: str, noise, pts, pred: dict, *, row_id, run_key) -> dict:
    """The kdic-prediction/1 body from P1's prediction `pred` at the points `pts` (predict_run and the stream)."""
    order = s5.shape_order(settings.shape_function.family)
    l10 = s5.predict_row(settings.subset.size, order, 1.0, _window(settings)).l10_px
    vsg, vsg_reason = _vsg(settings, order)
    n, reason = pred["n"], pred["reason"]
    not_predicted = {} if n is not None else {q: reason for q in ("n", "sigma", "mei")}
    if vsg_reason is not None:
        not_predicted["vsg"] = vsg_reason
    source = noise.to_dict() if noise is not None else {"kind": None, "model": None, "sigma_i": None,
                                                         "static_sha256": []}
    inputs = {"reference_sha256": reference_sha256, "noise_source": source, "subset": settings.subset.size,
              "shape_function": settings.shape_function.family, "solver": settings.shape_function.solver,
              "window": describe_window(_window(settings), settings.subset.size),
              "points": {"set": describe_points(settings), "count": int(pts.shape[0]),
                         "without_prediction": int(pred["missing"]) if n is not None else int(pts.shape[0])},
              "not_predicted": not_predicted}
    predictions = {"n": n, "l10": l10, "mei": None if n is None else n * l10, "vsg": vsg,
                   "sigma": None if n is None else {"u": pred["n_u"], "v": pred["n_v"]}}
    return {"schema": "kdic-prediction/1", "run_key": run_key, "code": "kdic", "row_id": row_id,
            "settings_id": settings.settings_id, "theory_version": f"{s5.THEORY_VERSION}; {PREDICTOR_VERSION}",
            "advisor_inputs": inputs, "predictions": predictions}


def predict_run(settings, reference, noise, *, points, row_id, run_key) -> dict:
    """The body of a kdic-prediction/1 document (KR-224); the one signature both Stage B plans use.

    noise: a NoiseSource or None (n, sigma and mei null with NO_NOISE_SOURCE); points: (n, 2) integer x, y, the
    run's own points (`run_points`); run_key: the caller's job key (the harness's job_key, or a local run's
    `kdic.seeds.local_job_key`)."""
    pts = _points(points)
    pred = kr080_prediction(settings, reference, noise, points=pts)
    return prediction_document(settings, _image(reference, "reference")[2], noise, pts, pred, row_id=row_id,
                               run_key=run_key)


def predict_stream(lines, out) -> int:
    """The `k-dic advise --predict-run --jobs -` loop: one document or error object per input line (the loop, its
    parse function and the kept pair are in `metrology/advisor_stream.py`). Returns the number of lines written."""
    from kdic.metrology import advisor_stream  # noqa: PLC0415

    return advisor_stream.predict_stream(lines, out)


def __getattr__(name: str):
    """The stream's parse function and kept pair, reachable here as the plan names them (lazy: no import cycle)."""
    if name in ("settings_from_job", "PairKeeper"):
        from kdic.metrology import advisor_stream  # noqa: PLC0415

        return getattr(advisor_stream, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
