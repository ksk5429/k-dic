"""User axes, units, tensor rotation, polar outputs and the scale-difference flag (KR-103; plan S8 track B, B2).

Provenance: written by the S8 track B builder from KR-103 (s_x and s_y in px/mm with uncertainties, a float
origin, axes with a rotation and a handedness, Q^T E Q, polar outputs, the unit factors) and the convention block
(`kdic.conventions`: x = column right, y = row down, angles positive from +x towards +y); plane geometry only, no
oracle or third-party code.

Axes(origin_px, angle_deg, y_up): the user x axis points at `angle_deg` from the image +x axis (towards +y), the
user y axis 90 deg further, reversed when `y_up` (a left-handed change of frame). Q holds the user axes as columns
in image coordinates: positions p' = Q^T (p - origin), vectors u' = Q^T u, tensors T' = Q^T T Q, the gradient
tensor H = du_i/dX_j included. With a scale, lengths become mm (each image axis by its own s, so with s_x != s_y
x and u use s_x and y and v use s_y) and then `unit`; the gradient becomes S H S^-1 with S = diag(1/s_x, 1/s_y).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from kdic.conventions import UNIT_FACTORS_FROM_MM

_LENGTHS = (("x", "y"), ("u", "v"))
_GRAD = ("dudx", "dudy", "dvdx", "dvdy")
_TENSOR = ("exx", "eyy", "exy")


@dataclass(frozen=True)
class Axes:
    origin_px: Any
    angle_deg: float
    y_up: bool


def _q(axes: Axes) -> np.ndarray:
    t = math.radians(float(axes.angle_deg))
    flip = -1.0 if axes.y_up else 1.0
    return np.array([[math.cos(t), -math.sin(t) * flip], [math.sin(t), math.cos(t) * flip]])


def _vec(q, a, b):
    return q[0, 0] * a + q[1, 0] * b, q[0, 1] * a + q[1, 1] * b


def _rot_tensor(q, t11, t12, t21, t22):
    """Q^T T Q for a general 2 x 2 tensor field."""
    a11, a12 = q[0, 0] * t11 + q[1, 0] * t21, q[0, 0] * t12 + q[1, 0] * t22
    a21, a22 = q[0, 1] * t11 + q[1, 1] * t21, q[0, 1] * t12 + q[1, 1] * t22
    return (a11 * q[0, 0] + a12 * q[1, 0], a11 * q[0, 1] + a12 * q[1, 1],
            a21 * q[0, 0] + a22 * q[1, 0], a21 * q[0, 1] + a22 * q[1, 1])


def _scales(scale, unit):
    if scale is None:
        return 1.0, 1.0, "px"
    if unit not in UNIT_FACTORS_FROM_MM:
        raise ValueError(f"unknown unit {unit!r}; known: {sorted(UNIT_FACTORS_FROM_MM)}")
    f = UNIT_FACTORS_FROM_MM[unit]
    return f / float(scale.px_per_mm_x), f / float(scale.px_per_mm_y), unit


def to_axes(arrays, axes, *, scale=None, unit="mm") -> dict:
    """The user-axes columns `<name>_axes` of x, y, u, v, the gradients and exx, eyy, exy found in `arrays`, with
    `length_unit` and the scale label. Under unequal scales a strain tensor needs the gradients and its `measure`
    (it is recomputed from the scaled gradients)."""
    q = _q(axes)
    kx, ky, length_unit = _scales(scale, unit)
    get = lambda k: np.asarray(arrays[k], dtype=float)  # noqa: E731
    out: dict = {"length_unit": length_unit, "axes": f"origin {tuple(map(float, axes.origin_px))} px, x axis at "
                 f"{float(axes.angle_deg):g} deg from image +x towards +y, y {'up' if axes.y_up else 'down'}"}
    out["scale"] = ("none (px)" if scale is None else f"s_x {float(scale.px_per_mm_x):g}, s_y "
                    f"{float(scale.px_per_mm_y):g} px/mm ({scale.source}), an ROI average (GPG2:4409-4411)")
    for (a, b), origin in zip(_LENGTHS, (tuple(map(float, axes.origin_px)), (0.0, 0.0))):
        have = [k for k in (a, b) if k in arrays]
        if not have:
            continue
        if len(have) == 1 and float(axes.angle_deg) % 360.0 != 0.0:
            raise ValueError(f"rotated axes need both {a} and {b}: only {have[0]} was given")
        zero = np.zeros_like(get(have[0]))
        ra, rb = _vec(q, (get(a) - origin[0]) * kx if a in arrays else zero,
                      (get(b) - origin[1]) * ky if b in arrays else zero)
        out.update({f"{k}_axes": r for k, r in ((a, ra), (b, rb)) if k in arrays})
    anisotropic = kx != ky
    if all(k in arrays for k in _GRAD):
        ux, uy, vx, vy = (get(k) for k in _GRAD)
        uy, vx = uy * (kx / ky) if anisotropic else uy, vx * (ky / kx) if anisotropic else vx
        for name, value in zip(_GRAD, _rot_tensor(q, ux, uy, vx, vy)):
            out[f"{name}_axes"] = value
    if all(k in arrays for k in _TENSOR):
        if anisotropic:
            if not (all(k in arrays for k in _GRAD) and "measure" in arrays):
                raise ValueError("under unequal x and y scales the strain tensor must be recomputed from the scaled "
                                 "gradients: pass dudx, dudy, dvdx, dvdy and the measure")
            from kdic.metrology.strain import strain_measures
            exx, eyy, exy = strain_measures(*(out[f"{k}_axes"] for k in _GRAD), str(arrays["measure"]))
        else:
            exx, eyy, exy = (get(k) for k in _TENSOR)
            exx, exy, _, eyy = _rot_tensor(q, exx, exy, exy, eyy)
        out["exx_axes"], out["eyy_axes"], out["exy_axes"] = exx, eyy, exy
    return out


def polar(arrays, axes) -> dict:
    """Polar outputs in px about the axes' origin, in the user frame: r, theta_deg (degrees, from the user x axis),
    u_r, u_t (the reference polar frame) and, with exx, eyy, exy, e_rr, e_tt, e_rt."""
    q = _q(axes)
    x0, y0 = map(float, axes.origin_px)
    X, Y = _vec(q, np.asarray(arrays["x"], dtype=float) - x0, np.asarray(arrays["y"], dtype=float) - y0)
    phi = np.arctan2(Y, X)
    c, s = np.cos(phi), np.sin(phi)
    out = {"r": np.hypot(X, Y), "theta_deg": np.degrees(phi),
           "label": "polar frame about the axes' origin: theta in degrees from the user x axis; u_r, u_t in px"}
    if "u" in arrays and "v" in arrays:
        u, v = _vec(q, np.asarray(arrays["u"], dtype=float), np.asarray(arrays["v"], dtype=float))
        out["u_r"], out["u_t"] = c * u + s * v, -s * u + c * v
    if all(k in arrays for k in _TENSOR):
        exx, exy, _, eyy = _rot_tensor(q, *(np.asarray(arrays[k], dtype=float) for k in ("exx", "exy", "exy", "eyy")))
        out["e_rr"] = c * c * exx + 2 * c * s * exy + s * s * eyy
        out["e_tt"] = s * s * exx - 2 * c * s * exy + c * c * eyy
        out["e_rt"] = (c * c - s * s) * exy + c * s * (eyy - exx)
    return out


def scale_compared(scale) -> bool:
    """Whether KR-103's comparison runs: both axes' scales and uncertainties are given (FRZ A12; ruling 104 (b))."""
    return scale is not None and scale.u_x is not None and scale.u_y is not None


def scale_check(scale) -> str | None:
    """The KR-103 flag text when the x and y scales differ beyond twice their combined standard uncertainty. No
    comparison (None) when an uncertainty was not given (None; ruling 104 (b)); a stated 0 is compared."""
    if not scale_compared(scale):
        return None
    sx, sy, ux, uy = (float(scale.px_per_mm_x), float(scale.px_per_mm_y), float(scale.u_x), float(scale.u_y))
    limit = 2 * math.hypot(ux, uy)
    if abs(sx - sy) <= limit:
        return None
    return (f"the x and y image scales differ: s_x = {sx:g} and s_y = {sy:g} px/mm, |s_x - s_y| = {abs(sx - sy):g} "
            f"px/mm > {limit:g} (twice their combined standard uncertainty; KR-103 [prop]). Verify the image scale "
            "in both directions (E2p:3716-3717); every mm value uses its own axis's scale")
