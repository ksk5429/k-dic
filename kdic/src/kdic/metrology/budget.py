"""The ultimate-error budget on the user's own reference image (KR-173 (a)(b); plan S8 track G, G5).

Provenance: I0 stub written by the S8 I0 agent from plans/S8_S9_TRACKS.md section 2 (interface stubs); body written
by the S8 track G builder from KR-173 (P15:690-700 as KR-173 quotes it) and the plan's G5 (specification level); no
third-party code.

Per axis ("x", "y") and shift s in [0, 1] px: the copy of the reference with its content moved by s along the axis
(S5 `image.fourier.shift_copies`: the DFT shift of the symmetric extension, unrounded float64), optionally with noise
drawn from the KR-081 model at the shifted grey levels, is solved against the reference at the given points with
the applied shift as the initial guess (S6 `solve_points`, the caller's settings). The error at a point is the
measured displacement along the axis minus s (NaN where the point is not CONVERGED). Per shift: bias = mean over the
valid points, random = their standard deviation (ddof 1), se = random / sqrt(n). Noise copies take one seed per axis,
`kdic.seeds.derive(seed_key, ROUTINE.format(axis=...))` (plan rule 1; ruling 27 (a): the caller's key of inputs and
settings, never of thread count, ISA or profile); a noise-free budget records no seed. The bias S-curve feeds the
bias item `interpolation_s_curve` (track A's `bias.s_curve_item`) and KR-203 (d).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

import kdic.seeds as seeds        # by full name, not through kdic.__getattr__ (lead rulings 60 (e), 91 (f))

ROUTINE = "kr173_ultimate_error_noise_{axis}"
AXES = ("x", "y")
LABELS = (
    "ultimate error (KR-173 (a)): Fourier-shifted copies of the reference (S5 image/fourier.py), solved at the given "
    "points with the applied shift as the initial guess",
    "bias = mean over the valid points of the measured minus the applied shift; random = their standard deviation "
    "(ddof 1); se = random / sqrt(n)",
)


@dataclass(frozen=True)
class CurvePoint:
    """One shift along one axis: bias, its standard error, the random error (px) and the valid-point count."""

    axis: str
    shift_px: float
    bias_px: float
    se_px: float
    random_px: float
    n_valid: int


@dataclass(frozen=True, eq=False)
class UltimateError:
    """The KR-173 sweep: the points, shifts and axes, the noise record (None: noise-free copies), one CurvePoint per
    axis and shift (axes outer, shifts inner), the per-point errors per axis (n_shifts, n_points), seeds, labels."""

    x: np.ndarray
    y: np.ndarray
    shifts: tuple[float, ...]
    axes: tuple[str, ...]
    noise: Mapping | None
    curves: tuple[CurvePoint, ...]
    errors: Mapping[str, np.ndarray]
    seeds: Mapping[str, int]
    labels: tuple[str, ...]

    def curve(self, axis: str) -> tuple[CurvePoint, ...]:
        return tuple(c for c in self.curves if c.axis == axis)


def _reference(reference):
    from kdic.io.images import LoadedImage, read_image  # noqa: PLC0415
    if isinstance(reference, (str, Path)):
        reference = read_image(reference)
    if isinstance(reference, LoadedImage):
        return reference, np.asarray(reference.data, dtype=np.float64), reference.info.full_scale
    arr = np.asarray(reference)
    if arr.ndim != 2 or arr.dtype.kind not in "ui":
        raise ValueError("the reference is an image file, a LoadedImage or a 2-D integer array (its full scale is "
                         f"its dtype's), got {arr.dtype} of shape {arr.shape}; fix: give the image file")
    return arr, arr.astype(np.float64), float(np.iinfo(arr.dtype).max)


def _check(points, shifts, axes, seed_key):
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] < 1 or not np.isfinite(p).all():
        raise ValueError(f"points: an (n, 2) array of finite x, y with n >= 1, got shape {p.shape}; fix: give the "
                         "points (k-dic budget --points X,Y;... or --points-from RUN)")
    s = tuple(float(v) for v in shifts)
    if len(s) < 2 or not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in s):
        raise ValueError(f"shifts: at least two shifts between 0 and 1 px (KR-173: 0 to 1 px in 0.1 px steps), "
                         f"got {s}")
    a = tuple(axes)
    if not a or len(set(a)) != len(a) or not set(a) <= set(AXES):
        raise ValueError(f"axes: one or both of {AXES}, each once, got {a}")
    if not isinstance(seed_key, str) or not seed_key:
        raise ValueError("seed_key: a non-empty key of the inputs and settings (kdic.seeds.local_job_key)")
    return p, s, a


def _noise(noise):
    """(the solver's noise argument, the copies' variance curve, the noise record)."""
    from kdic.image import noise_model as nm  # noqa: PLC0415
    from kdic.metrology.advisor_image import NoiseSource  # noqa: PLC0415  (the predictor's noise rule, track P)
    if noise is None:
        return None, None, None
    if isinstance(noise, NoiseSource):
        return noise.model, noise.model.current, {"kind": noise.kind, "sigma_i": noise.sigma_i, "realisations": 1,
                                                  "static_sha256": list(noise.static_sha256) or None}
    if isinstance(noise, nm.NoiseModel):
        return noise, noise.current, {"kind": "static", "sigma_i": None, "static_sha256": None, "realisations": 1}
    if isinstance(noise, (int, float)) and not isinstance(noise, bool) and math.isfinite(noise) and noise > 0:
        return float(noise), nm.homoscedastic_curve(float(noise)), {"kind": "sigma_i", "sigma_i": float(noise),
                                                                    "static_sha256": None, "realisations": 1}
    raise ValueError(f"noise: None, the predictor's NoiseSource (advisor_image.noise_source), a KR-081 NoiseModel or "
                     f"a positive sigma_I in grey levels, got {noise!r}")


def _point(axis: str, shift: float, e: np.ndarray) -> CurvePoint:
    ok = e[np.isfinite(e)]
    n = int(ok.size)
    bias = float(np.mean(ok)) if n else math.nan
    random = float(np.std(ok, ddof=1)) if n >= 2 else math.nan
    return CurvePoint(axis, shift, bias, random / math.sqrt(n) if n >= 2 else math.nan, random, n)


def ultimate_error(reference, settings, *, points, shifts, axes=("x", "y"), noise=None, seed_key):
    """Fourier-shifted copies of the reference at the given points: the bias S-curve and the random error.

    reference: an image file, a `LoadedImage` or a 2-D integer array; settings: the AnalysisSettings to solve with
    (subset, shape function, interpolant, acceptance); points: (n, 2) integer x, y; shifts: values in [0, 1] px;
    noise: None (noise-free copies), the predictor's `advisor_image.NoiseSource` (its KR-081 model; recorded with its
    kind, sigma_I and static images), a KR-081 `NoiseModel` (the copies take its current-image curve) or sigma_I in GL;
    seed_key: the key the noise seeds derive from. Returns an UltimateError. A mask-ROI settings needs its mask
    image: `ultimate_error_with_mask`."""
    return ultimate_error_with_mask(reference, settings, points=points, shifts=shifts, axes=axes, noise=noise,
                                    seed_key=seed_key, roi_mask_image=None)


def ultimate_error_with_mask(reference, settings, *, points, shifts, axes=("x", "y"), noise=None, seed_key,
                             roi_mask_image):
    """`ultimate_error` with the mask image of a mask-ROI settings (lead ruling 197 (b) CW-C): a path, LoadedImage
    or bool array (`run_mask.mask_of_run`), checked against the ROI's sha256 and read as the run's analysis reads
    it (`grid.roi_mask_for`); None: no mask image, which is `ultimate_error`."""
    from kdic.commands.solve_points import solve_points  # noqa: PLC0415  (numba: imported when a budget runs)
    from kdic.core.grid import roi_mask_for  # noqa: PLC0415
    from kdic.image.fourier import shift_copies  # noqa: PLC0415
    pts, shifts, axes = _check(points, shifts, axes, seed_key)
    ref, data, full_scale = _reference(reference)
    roi = None if roi_mask_image is None else roi_mask_for(settings, data.shape, roi_mask_image)
    solver_noise, curve, record = _noise(noise)
    used, curves, errors = {}, [], {}
    for axis in axes:
        seed = None
        if curve is not None:
            routine = ROUTINE.format(axis=axis)
            seed = used[routine] = seeds.derive(seed_key, routine)
        rows = []
        for s, copy in shift_copies(data, axis=axis, shifts=shifts, noise=curve, seed=seed):
            guess = np.array([s, 0.0]) if axis == "x" else np.array([0.0, s])
            res = solve_points(ref, copy, pts, settings=settings, initial_guess=guess, noise=solver_noise,
                               full_scale=full_scale, roi_mask_image=roi)
            measured = res.u[0] if axis == "x" else res.v[0]
            rows.append(np.where(np.asarray(res.status[0]) == 0, measured - s, np.nan))
            curves.append(_point(axis, s, rows[-1]))
        errors[axis] = np.array(rows)
        errors[axis].setflags(write=False)
    noise_label = ("copies without added noise: a noise-free budget (no noise source: no static pair or sigma_I "
                   "given)" if record is None else
                   "copies with noise drawn from the KR-081 model at the shifted grey levels, one realisation per "
                   "shift (seeds: kdic.seeds.derive of the key)")
    return UltimateError(pts[:, 0].copy(), pts[:, 1].copy(), shifts, axes, record, tuple(curves), errors, used,
                         LABELS + (noise_label,))
