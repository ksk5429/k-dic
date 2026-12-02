"""The fields of an imperfect run in one call: outlier marks, quality weights, strain on incomplete windows, the
optional display fill and the unit of displacement, each with its flags and its statement (RQ6; D-166 to D-166e).

Provenance: written by the TRAIN8 RQ6 builder from D-166 ("we can carry out analysis and give results (displacement
fields or strain fields) even if raw data are bad or imperfect"), D-166c (mm), D-166e ("robust and reliable results
generation instead of accuracy with poor result"); it joins `post.outliers`, `post.quality`,
`metrology.strain_robust`, `post.gapfill` and `post.units`; no oracle or third-party code.

TRAIN8 fix unit FIX-STRAIN (lead decision D6): a point without an outlier verdict is a doubtful input of the strain
(doubt weight, STRAIN_DOUBTFUL_INPUT), and a frame too sparse for any 5 x 5 window is fitted again on a wider one
(`WIDEN_RULE`), so that no frame with a displacement ends without a strain while every such value carries its flag.
FIX-STRAIN2 (review FIX-STRAINR): every value of a widened frame carries STRAIN_INCOMPLETE and the document states
the window each frame stands on (`windows_used`); a frame with a displacement and still no strain is named with its
reason (`no_strain`, `post.strain_gaps`); a doubt bit named by the run's own flag table counts (`flag_table`).

`robust_fields(result, settings)` never raises for a property of the data: a frame without a single point, a point
list without a lattice, unequal x and y scales or a result without sigma each give the parts that can be computed,
and the document says in words what was not computed and why. Nothing is deleted: every measured value stays in
`result`; this module adds per-point marks (`post_flags`, `post.quality.PostFlag`) and arrays beside it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kdic.metrology import strain_robust as sr
from kdic.post import gapfill, outliers as ol, strain_gaps
from kdic.post.quality import PostFlag, PointQuality, point_quality, post_flag_bits, table_bits
from kdic.post.units import STRAIN_UNIT, displacement_statement, factors
from kdic.status import Status, flag_bits

SCHEMA = "kdic-robust-fields/1"
STATEMENT = ("robust fields (D-166): every measured point is kept; a doubtful, outlying or filled value carries a "
             "flag (post_flags) and a strain on an incomplete window carries its enlargement factor; nothing "
             "flagged is a verified value")
STRAIN_COUNTS = (("incomplete", PostFlag.STRAIN_INCOMPLETE), ("no_centre", PostFlag.STRAIN_NO_CENTRE),
                 ("one_sided", PostFlag.STRAIN_ONE_SIDED), ("doubtful_input", PostFlag.STRAIN_DOUBTFUL_INPUT),
                 ("high_uncertainty", PostFlag.STRAIN_HIGH_UNCERTAINTY))


@dataclass(frozen=True, eq=False)
class RobustFields:
    """`quality` and `outliers` per point; `strain` and `fill`: name -> (F, P) array, or None with the reason in
    `document`; `post_flags` (F, P) uint16: every mark of this module on a point; `document`: the metadata."""

    quality: PointQuality
    outliers: ol.OutlierResult
    strain: dict | None
    fill: dict | None
    post_flags: np.ndarray
    document: dict


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _no_outlier_test(result) -> ol.OutlierResult:
    shape = np.shape(result.status)
    return ol.OutlierResult(_ro(np.full(shape, np.nan)), _ro(np.zeros(shape, bool)), _ro(np.zeros(shape, bool)),
                            _ro(np.zeros(shape, np.uint16)),
                            {"test": None, "not_tested": "the outlier test was switched off by the caller",
                             "statement": ol.STATEMENT, "counts": [{"outlier": 0, "tested": 0, "untested": 0}
                                                                   for _ in range(shape[0])]})


def _marks(result) -> list[dict]:
    """fields.json's "marks": per frame the valid points (KR-024), those with a warning mark of the register and each
    mark's count (`io.marks_meta.block`; unit T8-FLAGS item 5). "counts" keeps its four keys."""
    from kdic.io.marks_meta import block  # noqa: PLC0415
    flags = np.zeros(np.shape(result.status), np.uint16) if result.flags is None else result.flags
    valid = (np.asarray(result.status) == 0) & np.isfinite(result.u) & np.isfinite(result.v)
    return block(flags, valid, result.frame_index)["per_frame"]


def _lattice(result, settings):
    """(ix, iy, shape, step) of the run's lattice, or the reason there is none."""
    from kdic.metrology.strain import lattice_indices  # noqa: PLC0415
    pts = settings.points
    if pts.kind not in ("lattice", "band") or (pts.kind == "band" and pts.spacing != 1 and pts.m > 0):
        return None, (f"row A7 is a {pts.kind}: no lattice of one step in x and y, so no window of neighbours "
                      "exists")
    try:
        return (*lattice_indices(result.x, result.y, pts.spacing), int(pts.spacing)), None
    except ValueError as exc:
        return None, str(exc)


def _strain_scales(settings) -> str | None:
    from kdic.metrology.vsg import UnequalScalesError, check_equal_scales  # noqa: PLC0415
    try:
        check_equal_scales(settings.scale)
    except UnequalScalesError as exc:
        return str(exc)
    return None


def _strain_doc(gs, quality, status, flags, scale, has_sigma) -> dict:
    n = 2 * gs.half_width + 1
    vsg = float((n - 1) * gs.step_px + gs.subset_px)
    f = factors(scale)
    counts = []
    for st, fl in zip(status, flags):
        row = {"ok": int((st == sr.STRAIN_OK).sum()), "no_window": int((st == sr.NO_WINDOW).sum()),
               "no_point": int((st == sr.NO_POINT).sum())}
        row.update({name: int(((fl & int(bit)) != 0).sum()) for name, bit in STRAIN_COUNTS})
        counts.append(row)
    return {"state": "computed", "method": sr.METHOD, "label": gs.label, "measure": gs.measure,
            "window_points": n, "half_width": gs.half_width, "min_points": gs.min_points, "step_px": gs.step_px,
            "subset_px": gs.subset_px, "unit": STRAIN_UNIT, "weights": quality.basis,
            "high_factor": sr.HIGH_FACTOR, "status_codes": {"0": "OK", "1": "NO_POINT", "2": "NO_WINDOW"},
            "vsg": {"px": vsg, "mm": None if f is None else [vsg / f[0], vsg / f[1]],
                    "label": "Eqn 7.3 for the complete window; the per-point VSG is stored (KR-075)"},
            "uncertainty": ("factor_x, factor_y: the standard deviation of d/dx, d/dy over that of a complete window "
                            "of healthy points (>= 1); gain_x, gain_y in 1/px per px of point noise; "
                            + sr.SIGMA_LABEL),
            "sigma": (sr.SIGMA_LABEL if has_sigma else "not computed: the result holds no per-point sigma_u, sigma_v"),
            "counts": counts}


WIDEN_HALF_WIDTHS = (4, 8, 16)   # [prop] tried in order on a frame without a strain at any node (FIX-STRAIN, D6)
WIDEN_RULE = ("a frame that holds the least number of usable points and no strain at any node of its window is "
              "fitted again on a wider window (half width 4, then 8, then 16 nodes, until one node has a strain); "
              "every such value lacks nodes of its window and carries STRAIN_INCOMPLETE, and its larger gauge is "
              "stored per point (vsg_x_px, vsg_y_px)")


def _widen(grids, u, v, weight, barrier, doubtful, sigma, *, step, subset, half_width, min_points, measure) -> list:
    """Fit again, on a wider window (`WIDEN_RULE`), every frame of `grids` (name -> (F, ny, nx), changed in place)
    with no strain at a single node although it holds `min_points` usable points, so that no frame with a
    displacement ends without a strain (lead decision D6). Returns [(frame k, window points)] of the frames fitted."""
    done = []
    for k in range(u.shape[0]):
        if (grids["status"][k] == sr.STRAIN_OK).any() or np.count_nonzero(weight[k] > 0) < min_points:
            continue
        for m in (h for h in WIDEN_HALF_WIDTHS if h > half_width):
            g = sr.robust_grid_strain(u[k], v[k], step_px=step, subset_px=subset, half_width=m, weight=weight[k],
                                      barrier=barrier[k], min_points=min_points, measure=measure,
                                      doubtful=doubtful[k], sigma_u=None if sigma is None else sigma[0][k],
                                      sigma_v=None if sigma is None else sigma[1][k])
            if (g.status == sr.STRAIN_OK).any():
                for name, grid in grids.items():
                    grid[k] = getattr(g, name)
                grids["post_flags"][k] |= np.where(g.status == sr.STRAIN_OK, int(PostFlag.STRAIN_INCOMPLETE),
                                                   0).astype(np.uint16)   # FIX-STRAIN2 (W1): every value, not some
                done.append((k, 2 * m + 1))
                break
            if m >= max(u.shape[-2:]):                    # the window already spans the whole lattice
                break
    return done


def _windows_used(frame_index, widened, asked: int, step: int, subset: int, scale) -> dict:
    """fields.json's statement of the window each frame's strain stands on (FIX-STRAIN2, W1): `widened`, one entry
    per frame fitted on a wider window (its window, half width and complete-window VSG), and `windows_used`, the
    window of every frame (the asked one unless widened)."""
    f = factors(scale)
    wider = dict(widened)
    vsg = lambda n: float((n - 1) * step + subset)  # noqa: E731
    return {"widened": [{"frame": int(frame_index[k]), "window_points": n, "half_width": (n - 1) // 2,
                         "vsg": {"px": vsg(n), "mm": None if f is None else [vsg(n) / f[0], vsg(n) / f[1]]},
                         "flag": "STRAIN_INCOMPLETE on every value"} for k, n in widened],
            "windows_used": [{"frame": int(i), "window_points": wider.get(k, asked)}
                             for k, i in enumerate(frame_index)]}


def robust_fields(result, settings, *, outliers: bool = True, fill: bool = False,
                  half_width: int = sr.HALF_WIDTH, min_points: int = sr.MIN_POINTS, measure: str | None = None,
                  use_sigma: bool = True, outlier_parameters: dict | None = None,
                  flag_table: dict | None = None) -> RobustFields:
    """The robust fields of `result` (a `DisplacementResult`) under `settings` (its effective settings).

    outliers: run the normalised median test and keep OUTLIER points out of the strain fits and the fill's inputs
    (they stay in the result, flagged). fill: also give display-only filled values (INTERPOLATED). measure: the
    strain measure (default: the settings' own, else green_lagrange). flag_table: the run's own `meta.flag_bits`
    (bit index as text -> name), so a doubt bit the run's build named is a doubt bit here too
    (`quality.doubt_mask`). Raises ValueError only for a bad argument."""
    from kdic.metrology.strain import to_grid  # noqa: PLC0415
    out = ol.outliers_for_result(result, settings, **(outlier_parameters or {})) if outliers \
        else _no_outlier_test(result)
    unverified = ~np.asarray(out.tested) if outliers else None          # FIX-STRAIN (RQ6R B1): no verdict = doubt
    quality = point_quality(result, outlier=out.outlier if outliers else None, use_sigma=use_sigma,
                            unverified=unverified, flag_table=flag_table)
    doubt_in = quality.doubtful if unverified is None else quality.doubtful | (quality.measured & unverified)
    flags = np.array(out.post_flags, dtype=np.uint16)
    flags |= np.where(quality.doubtful, int(PostFlag.DOUBTFUL), 0).astype(np.uint16)
    unit, said = displacement_statement(settings.scale)
    if measure is None:
        measure = settings.qoi.measure if settings.qoi.has_strain else "green_lagrange"
    doc = {"schema": SCHEMA, "statement": STATEMENT, "displacement": {"unit": unit, "statement": said},
           "outliers": out.document, "quality": {"weights": quality.basis},
           "post_flag_bits": post_flag_bits(),
           "flag_bits": {**flag_bits(), **{str(i): n for i, n in table_bits(flag_table).items()}},  # the run's names
           "counts": [{"points": int(m.size), "measured": int(m.sum()), "usable": int(u.sum()),
                       "doubtful": int(d.sum())}
                      for m, u, d in zip(quality.measured, quality.usable, quality.doubtful)]}
    doc["marks"] = _marks(result)                       # T8-FLAGS item 5: each warning mark per frame, by name
    lattice, why = _lattice(result, settings)
    strain = filled = None
    if lattice is None:
        doc["strain"] = {"state": "not computed", "reason": why}
        doc["fill"] = {"state": "not computed" if fill else "not asked", "reason": why if fill else None}
        return RobustFields(quality, out, None, None, _ro(flags), doc)
    ix, iy, shape, step = lattice
    put = lambda a: to_grid(a, ix, iy, shape)  # noqa: E731
    take = lambda a: a[..., iy, ix]  # noqa: E731
    has_point = np.isfinite(put(np.ones(ix.size)))
    barrier = ~has_point[None] | (put((np.asarray(result.status) == Status.DISCONTINUITY).astype(float)) > 0.5)
    weight = np.nan_to_num(put(quality.weight))
    u, v = put(np.where(quality.usable, result.u, np.nan)), put(np.where(quality.usable, result.v, np.nan))
    refused = _strain_scales(settings)
    if refused is not None:
        doc["strain"] = {"state": "not computed", "reason": refused}
    else:
        has_sigma = result.sigma_u is not None and result.sigma_v is not None
        gs = sr.robust_grid_strain(
            u, v, step_px=step, subset_px=settings.subset.size, half_width=half_width, weight=weight,
            barrier=barrier, min_points=min_points, measure=measure, doubtful=put(doubt_in) > 0.5,
            sigma_u=put(result.sigma_u) if has_sigma else None, sigma_v=put(result.sigma_v) if has_sigma else None)
        names = sr.ARRAYS + (sr.SIGMAS if has_sigma else ())
        grids = {k: np.array(getattr(gs, k)) for k in names}
        widened = _widen(grids, u, v, weight, barrier, put(doubt_in) > 0.5,
                         (put(result.sigma_u), put(result.sigma_v)) if has_sigma else None, step=step,
                         subset=settings.subset.size, half_width=half_width, min_points=min_points, measure=measure)
        strain = {k: _ro(take(grids[k])) for k in names}
        flags |= strain["post_flags"]
        doc["strain"] = _strain_doc(gs, quality, strain["status"], strain["post_flags"], settings.scale, has_sigma)
        doc["strain"].update(_windows_used(result.frame_index, widened, 2 * half_width + 1, step,
                                           settings.subset.size, settings.scale))
        doc["strain"]["widen_rule"] = WIDEN_RULE
        doc["strain"]["no_strain"] = strain_gaps.frames_without_strain(
            quality.measured, weight, grids["status"], result.frame_index, min_points=min_points,
            widest=2 * max((h for h in WIDEN_HALF_WIDTHS if h > half_width), default=half_width) + 1)
        doc["strain"]["doubtful_input"] = (
            "STRAIN_DOUBTFUL_INPUT: the fit used a point with a doubt bit (DOUBTFUL)"
            + (" or without an outlier verdict (OUTLIER_UNTESTED)" if outliers else
               "; the outlier test was switched off, so no point has a verdict and none is down-weighted for it"))
    if fill:
        g = gapfill.fill_gaps(u, v, weight, half_width=half_width, min_points=min_points, barrier=barrier)
        filled = {"u_fill": _ro(take(g.u_fill)), "v_fill": _ro(take(g.v_fill)), "fill_factor": _ro(take(g.factor)),
                  "interpolated": _ro(take(g.interpolated))}
        flags |= take(g.post_flags)
        doc["fill"] = {"state": "computed", "statement": gapfill.STATEMENT, "half_width": g.half_width,
                       "min_points": g.min_points, "counts": [int(k.sum()) for k in filled["interpolated"]]}
    else:
        doc["fill"] = {"state": "not asked", "reason": None}
    return RobustFields(quality, out, strain, filled, _ro(flags), doc)
