"""The predicted lag-1 neighbour correlation of a run's point errors (KR-223 (b); lead ruling 170, T7-21 B4d).

Provenance: written by the AUD2-ENGINE round 4 builder from KR-223's statement (delta u_i = sum_x a_i(x) e(x), the
correlation of two points' errors from their influence functions) and acceptance (b), on track A's exact form
(`metrology.propagate`, `linear_forms.exact_for_rows`: the run's settings, its images, its recorded noise model and,
on a mask-ROI run, its mask image, red team round 4 B-1); no oracle or third-party code.

For frame 1 (the result's first frame) and each lattice direction (x, then y), the pairs (i, j) of valid points one
lattice step apart (j at x_i + s or y_i + s, s the point spacing) are sampled evenly, at most SAMPLE pairs, in the
order of the result's points. A band's rows are 1 px apart and its columns s apart, and its 'y' pairs too are s
rows apart, as `lag_px` states for both directions; at s = 1 (the CLI's and the adapter's bands) both are the 1 px
neighbours (red team r4 G-4). Each pair is one row of four linear forms (u_i, u_j, v_i, v_j); its exact covariance C
gives rho_u = C01 / sqrt(C00 C11) and rho_v = C23 / sqrt(C22 C33) under the run's noise model (independent or
correlated pixel noise, KR-223 statement item 1). The block states, per direction, the mean of rho_u and of rho_v
over the sampled pairs whose rho of both u and v is finite, and the count of those pairs (a re-solve whose points do
not converge leaves a pair non-finite; red team re-review G-6, round 4b-F); a direction without such a pair, or a run
whose sigma is withheld (FA-GN, a low-pass filtered run) or whose exact form is refused (a preprocessed or averaged
reference), gives null with the reason.
It goes into the result's blocks["neighbour_rho"] and the results file's meta.neighbour_rho (amendment rsv2-a3).
"""
from __future__ import annotations

import dataclasses
from typing import Mapping

import numpy as np

SCHEMA = "kdic-neighbour-rho/1"
SAMPLE = 16
DIRECTIONS = {"x": (1, 0), "y": (0, 1)}
NO_LATTICE = ("not computed: a lag-1 neighbour is the point one lattice step away, and the run's points are a {kind} "
              "with no spacing")
NO_PAIR = "not computed: no two valid points of frame 1 are one step of {step} px apart along {axis}"
NOT_A_PAIR = "not computed: frame 1 has fewer than two valid points"
NO_FINITE = ("not computed: none of the {n} sampled pairs along {axis} has a finite rho of both u and v in the exact "
             "form (their points did not converge when solved again)")
SATURATION_MAPS = ("not computed: the run excludes pixels by a saturation map (the camera's or PREP's, D-81b), and the "
                   "exact form solves the sampled points again on the images alone")


def _pairs(x, y, ok, step: int, d: tuple[int, int]) -> np.ndarray:
    """(n, 2) indices (i, j) of valid points with j one step from i along d, in point order, at most SAMPLE evenly."""
    where = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(x.tolist(), y.tolist())) if ok[k]}
    found = [(k, where[(int(a) + d[0] * step, int(b) + d[1] * step)])
             for k, (a, b) in enumerate(zip(x.tolist(), y.tolist()))
             if ok[k] and (int(a) + d[0] * step, int(b) + d[1] * step) in where]
    if not found:
        return np.empty((0, 2), np.int64)
    pick = np.unique(np.linspace(0, len(found) - 1, min(SAMPLE, len(found))).astype(int))
    return np.asarray(found, np.int64)[pick]


def _rho(cov: np.ndarray, a: int, b: int) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return cov[:, a, b] / np.sqrt(cov[:, a, a] * cov[:, b, b])


def _direction(result, s: Mapping, images, pairs: np.ndarray, pixel_rho, mask, axis: str) -> dict:
    from kdic.metrology import propagate  # noqa: PLC0415 (propagate imports the solver chain)
    weights = np.zeros((pairs.shape[0], 2, 4, 2))
    weights[:, 0, 0, 0] = weights[:, 1, 1, 0] = 1.0          # u_i, u_j
    weights[:, 0, 2, 1] = weights[:, 1, 3, 1] = 1.0          # v_i, v_j
    cov = propagate._exact(result, s, images, pairs, weights, pixel_rho, mask)
    r_u, r_v = _rho(cov, 0, 1), _rho(cov, 2, 3)
    used = np.isfinite(r_u) & np.isfinite(r_v)          # the pairs both means are taken over, and counted (G-6)
    if not used.any():
        return {"u": None, "v": None, "pairs": 0, "reason": NO_FINITE.format(n=pairs.shape[0], axis=axis)}
    return {"u": float(np.mean(r_u[used])), "v": float(np.mean(r_v[used])), "pairs": int(used.sum()), "reason": None}


def predicted(result, images, *, withheld: str | None = None, mask=None, full_scale=None, image_pair=None,
              profile=None) -> dict:
    """The kdic-neighbour-rho/1 block of a run's result on the images it correlated; `withheld`: the caller's reason
    not to compute it (a run with saturation maps); `mask`: the run's ROI mask image (a path, LoadedImage or bool
    array), which a mask-ROI run's exact form needs (red team round 4 B-1); `full_scale`: the run's own, which a
    float-image run's exact form needs (KR-012 (d)); `image_pair`: the run's own frame-1 pair (`PairSolver.pair`),
    which the exact form then reuses instead of building it again (round 4b-G); `profile`: the run's own analysis
    profile, under which the exact form solves the sampled points again (None: the one default; unit FIX-GATE2: a
    robust run's points kept with flag SATURATED are not masked there by the strict rule)."""
    from kdic.metrology import linear_forms as lf  # noqa: PLC0415
    from kdic.metrology import propagate  # noqa: PLC0415
    model = propagate.noise_model_name(result)
    doc = {"schema": SCHEMA, "frame": 1, "model": model, "method": "influence functions (exact form, KR-223)",
           "lag_px": None, "sample": SAMPLE, "x": None, "y": None, "reason": None}
    s = propagate._effective(result)
    points = s.get("points") or {}
    step = points.get("spacing")
    if points.get("kind") == "points" or not step:
        return {**doc, "reason": NO_LATTICE.format(kind=points.get("kind"))}
    doc["lag_px"] = int(step)
    withheld = withheld or (None if propagate._withheld(s) is None else f"not computed: {propagate._withheld(s)}")
    if withheld is not None:
        return {**doc, "reason": withheld}
    x, y = np.asarray(result.x, np.float64), np.asarray(result.y, np.float64)
    ok = np.asarray(result.valid)[0]
    if int(ok.sum()) < 2:
        return {**doc, "reason": NOT_A_PAIR}
    try:
        if full_scale is not None:
            images = dataclasses.replace(lf.pair_of(result, images), full_scale=full_scale)
        if image_pair is not None:
            images = dataclasses.replace(lf.pair_of(result, images), image_pair=image_pair)
        if profile is not None:
            images = dataclasses.replace(lf.pair_of(result, images), profile=profile)
        pixel_rho = propagate._pixel_rho(result) if model == "correlated" else None
        for axis, d in DIRECTIONS.items():
            pairs = _pairs(x, y, ok, int(step), d)
            doc[axis] = ({"u": None, "v": None, "pairs": 0, "reason": NO_PAIR.format(step=step, axis=axis)}
                         if pairs.shape[0] == 0 else _direction(result, s, images, pairs, pixel_rho, mask, axis))
    except ValueError as exc:                      # the exact form's refusals (rule 3), in their words
        return {**doc, "x": None, "y": None, "reason": f"not computed: {exc}"}
    return doc
