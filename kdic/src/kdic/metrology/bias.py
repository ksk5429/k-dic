"""The bias ledger's items: drift, out-of-plane, rigid motion, the S-curve (KR-203, KR-135, KR-085 bias side;
plan S8 track A, A6-A8).

Provenance: I0 stub written by the S8 I0 agent from plans/S8_S9_TRACKS.md section 2 (interface stubs); bodies
written by the S8 track A builder from the plan (A6-A8), KR-203, KR-135 and KR-085 (specification level) and from
ordinary least squares; no third-party code.

Every item is a `records.BiasItem`; `ledger()` always lists the six of `records.BIAS_ITEMS` in order with the fixed
caveat (KR-203 (d)), and an item not given reads NOT_EVALUATED with its reason (KR-203 (e)). The fits:
- drift (KR-203 (a)): the mean of u and of v over the valid points of each static frame against time (default the
  frame index), slope and its standard error by ordinary least squares, also over the first and last thirds (KR-203
  (b)); the item carries the component with the larger |slope|;
- out-of-plane (KR-203 (c)): the uniform dilation of each frame (u = d x + a, v = d y + b, free centre), its slope
  against the applied dZ, and the stand-off Z fitted through d = Z / (Z + dZ) - 1, i.e. dZ = Z (-d / (1 + d));
- rigid motion (KR-135): u_mean = scale stage + offset, ordinary or weighted (known SEs) least squares;
- the predicted out-of-plane bias for the user's expected dZ (KR-085's false strain) against the strain floor at k = 3.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kdic.metrology.records import BIAS_ITEMS, BiasItem, BiasLedger

PIB_REASON = "pattern-induced bias (PIB) is not evaluated in this release: Must (v1.0): plan S12"
REASONS = {"drift": "no static series given (k-dic bias --static)",
           "interpolation_s_curve": "no ultimate-error study given (k-dic budget)",
           "lowpass_vsg": "no VSG study attached (k-dic vsg-study)", "pib": PIB_REASON,
           "lens_distortion": "no rigid-translation runs given (k-dic bias --rigid)",
           "out_of_plane": "no out-of-plane images and no expected dZ given (k-dic bias --out-of-plane, "
                           "--expected-dz)"}
K_SIGNIFICANT = 3                     # D-24: k = 3 for "significant" statements


@dataclass(frozen=True)
class DriftFit:
    """Per component (u, v): slope and SE over all frames, and ((slope, se) first third, (slope, se) last third)
    or None when a third holds fewer than three frames."""

    times: tuple[float, ...]
    slope: dict
    se: dict
    thirds: dict


@dataclass(frozen=True)
class OOPFit:
    dz_mm: tuple[float, ...]
    dilation: np.ndarray
    slope_per_mm: float
    se_slope_per_mm: float
    standoff_mm: float


@dataclass(frozen=True)
class RigidFit:
    scale: float
    offset: float
    se_scale: float
    se_offset: float
    residuals: np.ndarray


def _ols(t, m) -> tuple[float, float]:
    t, m = np.asarray(t, dtype=float), np.asarray(m, dtype=float)
    tc = t - t.mean()
    slope = float(np.sum(tc * (m - m.mean())) / np.sum(tc * tc))
    resid = m - (m.mean() + slope * tc)
    return slope, float(np.sqrt(np.sum(resid * resid) / (t.size - 2) / np.sum(tc * tc)))


def _dataset(result) -> str:
    return f"images {result.images[0]} ... {result.images[-1]} (first sha256 {result.image_sha256[0][:12]})"


def _frame_means(result, name) -> np.ndarray:
    a = np.where(np.asarray(result.valid), np.asarray(getattr(result, name), dtype=float), np.nan)
    if not np.isfinite(a).any(axis=1).all():
        raise ValueError("every static frame needs at least one valid point for its mean (KR-203 (a))")
    return np.array([float(np.mean(row[np.isfinite(row)])) for row in a])


def drift_fit(floor_result, times=None) -> DriftFit:
    t = np.arange(1, floor_result.n_frames + 1, dtype=float) if times is None else np.asarray(times, dtype=float)
    if t.shape != (floor_result.n_frames,):
        raise ValueError(f"times must hold one time per static frame ({floor_result.n_frames}), got {t.size}")
    if t.size < 3:
        raise ValueError("a drift slope with its standard error needs at least three static frames")
    slope, se, thirds = {}, {}, {}
    k = t.size // 3
    for name in ("u", "v"):
        m = _frame_means(floor_result, name)
        slope[name], se[name] = _ols(t, m)
        thirds[name] = (_ols(t[:k], m[:k]), _ols(t[-k:], m[-k:])) if k >= 3 else None
    return DriftFit(tuple(float(x) for x in t), slope, se, thirds)


def drift(floor_result, times=None):
    """KR-203 (a): BiasItem "drift" (MEASURED) of the component with the larger |slope|, both in the reason."""
    fit = drift_fit(floor_result, times)
    name = max(("u", "v"), key=lambda c: abs(fit.slope[c]))
    text = "; ".join(f"{c}: slope {fit.slope[c]:.6g} px per time unit, SE {fit.se[c]:.3g}" for c in ("u", "v"))
    return BiasItem("drift", "MEASURED", value=fit.slope[name], se=fit.se[name], dataset=_dataset(floor_result),
                    reason=f"largest |slope| in {name}; {text}")


def dilation(result) -> np.ndarray:
    """(F,) uniform dilation d per frame: least squares of u = d x + a, v = d y + b over the valid points."""
    out = []
    for f in range(result.n_frames):
        ok = np.asarray(result.valid[f])
        x, y, u, v = (np.asarray(a, dtype=float)[ok] for a in (result.x, result.y, result.u[f], result.v[f]))
        xc, yc = x - x.mean(), y - y.mean()
        out.append(float((np.sum(xc * u) + np.sum(yc * v)) / (np.sum(xc * xc) + np.sum(yc * yc))))
    return np.array(out)


def out_of_plane(result, dz_mm):
    """(BiasItem, OOPFit): the dilation of each out-of-plane image against its applied dZ (mm) and the fitted
    stand-off (KR-203 (c)); the item is MEASURED with the dilation slope per mm of dZ and its SE."""
    dz = np.asarray(dz_mm, dtype=float).reshape(-1)
    if dz.shape != (result.n_frames,):
        raise ValueError(f"give one dZ per frame ({result.n_frames}), got {dz.size}")
    d = dilation(result)
    slope, se = _ols(dz, d) if dz.size >= 3 else (float(np.sum(dz * d) / np.sum(dz * dz)), 0.0)
    y = -d / (1 + d)
    fit = OOPFit(tuple(float(x) for x in dz), d, slope, se, float(np.sum(dz * y) / np.sum(y * y)))
    return BiasItem("out_of_plane", "MEASURED", value=slope, se=se, dataset=_dataset(result),
                    reason=f"apparent dilation per mm of dZ; fitted stand-off {fit.standoff_mm:.6g} mm"), fit


def rigid_motion_fit(u_mean, stage, se=None):
    """KR-135: u_mean = scale stage + offset; with `se` (known SEs), weighted least squares."""
    u, t = np.asarray(u_mean, dtype=float), np.asarray(stage, dtype=float)
    if u.shape != t.shape or u.ndim != 1 or u.size < 3:
        raise ValueError("u_mean and stage need one value per position, at least three positions")
    if se is None:
        scale, se_scale = _ols(t, u)
        offset = float(u.mean() - scale * t.mean())
        tc = t - t.mean()
        resid = u - (u.mean() + scale * tc)
        s2 = np.sum(resid * resid) / (t.size - 2)
        se_offset = float(np.sqrt(s2 * (1 / t.size + t.mean() ** 2 / np.sum(tc * tc))))
    else:
        w = 1 / np.asarray(se, dtype=float) ** 2
        tw, uw = np.sum(w * t) / np.sum(w), np.sum(w * u) / np.sum(w)
        sxx = np.sum(w * (t - tw) ** 2)
        scale = float(np.sum(w * (t - tw) * (u - uw)) / sxx)
        se_scale, offset = float(np.sqrt(1 / sxx)), float(uw - scale * tw)
        se_offset = float(np.sqrt(1 / np.sum(w) + tw ** 2 / sxx))
    return RigidFit(scale, offset, se_scale, se_offset, u - (offset + scale * t))


def s_curve_item(ultimate):
    """KR-203 (d): the S-curve amplitude (max |bias| over the shifts) of a KR-173 budget (its kdic-budget/1 document
    or an object with `curves`), ESTIMATED; NOT_EVALUATED without one."""
    if ultimate is None:
        return BiasItem("interpolation_s_curve", "NOT_EVALUATED", reason=REASONS["interpolation_s_curve"])
    curves = ultimate["curves"] if isinstance(ultimate, dict) else ultimate.curves
    get = (lambda c, k: c[k]) if all(isinstance(c, dict) for c in curves) else getattr
    biases = [abs(get(c, "bias_px")) for c in curves if get(c, "bias_px") is not None]
    if not biases:
        return BiasItem("interpolation_s_curve", "NOT_EVALUATED", reason="the budget holds no valid bias value")
    return BiasItem("interpolation_s_curve", "ESTIMATED", value=float(max(biases)),
                    reason="sub-pixel S-curve amplitude, max |bias| over the shifts of KR-173's ultimate error (px)")


def ledger(**items):
    """records.BiasLedger of the six BIAS_ITEMS in order; an item not given is NOT_EVALUATED with its reason."""
    unknown = sorted(set(items) - set(BIAS_ITEMS))
    if unknown:
        raise ValueError(f"unknown bias item(s) {unknown}; the ledger lists {BIAS_ITEMS}")
    for name, item in items.items():
        if not isinstance(item, BiasItem) or item.name != name:
            raise ValueError(f"the {name} entry must be a BiasItem named {name!r}")
    return BiasLedger(items=tuple(items.get(n) or BiasItem(n, "NOT_EVALUATED", reason=REASONS[n])
                                  for n in BIAS_ITEMS))


def predicted_oop_bias(expected_dz_mm, standoff_mm, floor, *, false_strain=None):
    """false_strain None: kdic.design.out_of_plane.false_strain, imported at call time (S9 part D's D0)."""
    if false_strain is None:
        from kdic.design.out_of_plane import false_strain  # noqa: PLC0415
    value = float(false_strain(float(standoff_mm), float(expected_dz_mm)))
    k3 = None if floor is None else floor.strain_summary(K_SIGNIFICANT)
    if k3 is None:
        cmp = "no strain floor to compare with (KR-202)"
    else:
        cmp = (f"{'above' if abs(value) > k3 else 'within'} the strain noise floor {k3:.3g} at k = {K_SIGNIFICANT}")
    return BiasItem("out_of_plane", "ESTIMATED", value=value,
                    reason=f"predicted 2D out-of-plane false strain for an expected dZ of {expected_dz_mm:g} mm at a "
                           f"stand-off of {standoff_mm:g} mm (KR-085: d1 / (d1 + dZ) - 1); {cmp}")


# ------------------------------------------------------------------ A8: lens distortion and the low-pass item
@dataclass(frozen=True)
class RigidInput:
    """KR-203 (b)'s input: rigid-translation runs (DisplacementResults, one frame each) and their stage offsets
    (n_runs, 2) in px (the user's own stage record; never derived from truth at S10, STAGE_B_SEAMS J11)."""

    runs: tuple
    stage: np.ndarray


@dataclass(frozen=True)
class LensFit:
    residual_rms: float
    residual_max: float
    ratio_to_floor: float | None
    n_points: int
    per_run_rms: tuple[float, ...]


def _rigid_dilation_residual(result) -> np.ndarray:
    """u, v residuals of one frame after the least-squares rigid motion and uniform dilation about the centroid."""
    ok = np.asarray(result.valid[0])
    x, y, u, v = (np.asarray(a, dtype=float)[ok] for a in (result.x, result.y, result.u[0], result.v[0]))
    xc, yc = x - x.mean(), y - y.mean()
    n = xc.size
    a = np.zeros((2 * n, 4))
    a[:n, 0], a[n:, 1] = 1, 1
    a[:n, 2], a[n:, 2] = xc, yc                           # uniform dilation
    a[:n, 3], a[n:, 3] = -yc, xc                          # rigid rotation
    b = np.r_[u, v]
    return b - a @ np.linalg.lstsq(a, b, rcond=None)[0]


def lens_distortion(runs, stage, *, floor_k1=None):
    """KR-203 (b) (A8): (BiasItem "lens_distortion" MEASURED, LensFit). The residual of the rigid-translation runs
    after the best rigid motion and a uniform dilation, its RMS (the value; SE RMS / sqrt(2 N)), its maximum and
    its ratio to the k = 1 displacement floor `floor_k1` (S8.kr211_distortion_ratio judges it)."""
    runs, stage = list(runs), np.asarray(stage, dtype=float)
    if not runs or stage.shape != (len(runs), 2):
        raise ValueError(f"give one stage offset per run (x, y px): {len(runs)} runs, stage shape {stage.shape}")
    res = [_rigid_dilation_residual(r) for r in runs]
    allr = np.concatenate(res)
    rms = float(np.sqrt(np.mean(allr * allr)))
    ratio = None if floor_k1 is None else rms / float(floor_k1)
    fit = LensFit(rms, float(np.max(np.abs(allr))), ratio, int(allr.size // 2),
                  tuple(float(np.sqrt(np.mean(r * r))) for r in res))
    text = "not compared (no static floor given)" if ratio is None else f"{ratio:.3g} x the k = 1 displacement floor"
    return BiasItem("lens_distortion", "MEASURED", value=rms, se=rms / np.sqrt(allr.size), dataset="; ".join(
        dict.fromkeys(_dataset(r) for r in runs)), reason=f"residual RMS after the best rigid motion and a uniform "
                                                          f"dilation of {len(runs)} rigid-translation runs; {text}"), fit


def lowpass_vsg(study):
    """KR-204/KR-203 (A8): BiasItem "lowpass_vsg" from B's built `VSGStudy` (lead ruling 58 1.28 (d)): its
    `selection` (the --select N setting with its VSG and the study's verdicts, KR:1715) and its document's table rows
    (each with its setting). For every component whose verdict is "converged", the relative low-pass bias is the peak
    at the selected setting against the converged peak (at the smaller VSG of the component's converged pair); the
    item is ESTIMATED with the largest |bias| as its value and every component named in the reason. NOT_EVALUATED
    with the reason without a study, without a selection, or with no "converged" component."""
    if study is None:
        return BiasItem("lowpass_vsg", "NOT_EVALUATED", reason=REASONS["lowpass_vsg"])
    if not all(hasattr(study, a) for a in ("selection", "verdicts", "document")):
        raise TypeError(f"lowpass_vsg reads a VSGStudy (kdic.metrology.vsg_study.vsg_study), got {type(study)!r}")
    sel = study.selection
    if not sel:
        return BiasItem("lowpass_vsg", "NOT_EVALUATED", reason="the VSG study names no selected setting (k-dic "
                                                                "vsg-study --select N)")
    rows = study.document["table"]
    found, parts = {}, []
    for v in study.verdicts:
        comp = v["component"]
        if v["verdict"] != "converged":
            parts.append(f"{comp}: verdict {v['verdict']!r}, no converged peak")
            continue
        v0 = v["vsg_pair_px"][0]
        mine = next(r["peak"] for r in rows if r["component"] == comp and r["setting"] == sel["setting"])
        ref = next(r["peak"] for r in rows if r["component"] == comp and r["vsg_px"] == v0)
        found[comp] = mine / ref - 1
        parts.append(f"{comp}: {found[comp]:+.4g} against the converged peak at VSG {v0:g} px")
    if not found:
        return BiasItem("lowpass_vsg", "NOT_EVALUATED", reason="the VSG study has no converged component (lower "
                                                                "bound or not evaluated): " + "; ".join(parts))
    worst = max(found, key=lambda c: abs(found[c]))
    return BiasItem("lowpass_vsg", "ESTIMATED", value=float(found[worst]),
                    reason=f"relative low-pass bias of the strain peak at the selected VSG {sel['vsg_px']:g} px, "
                           f"largest for {worst} (KR-204): " + "; ".join(parts))
