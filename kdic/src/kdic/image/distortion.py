"""Lens distortion from the member's own calibration file, corrected after correlation (spec 003 Story 5; FR-015 to
FR-018, FR-034, FR-035; D-73a; KR-104 (a); contract §4.2, §4.3; ARCH §3 `image/distortion.py`, ARCH:192).

Provenance: written by lane PREP builder B from the Brown-Conrady model's published equations as contract §4.2
states them, in the convention of OpenCV's camera model that KR-212 names (KR:1814), and from the fixed-point
(Banach) contraction argument; no lensfun, LibRaw, darktable or other third-party source was opened (D-3, D-13;
the lensfun source is quarantined, `validation/env/forbidden_paths.toml` [licence]).

- Normalised coordinates x = (X - cx) / fx, y = (Y - cy) / fy, r^2 = x^2 + y^2. The forward map D (ideal to
  recorded) is x_d = x (1 + k1 r^2 + k2 r^4 + k3 r^6) + 2 p1 x y + p2 (r^2 + 2 x^2), y_d = y (1 + k1 r^2 + k2 r^4
  + k3 r^6) + p1 (r^2 + 2 y^2) + 2 p2 x y, evaluated as x + delta(x) with the radial sum in Horner form.
- The inverse U = D^-1 is the iteration x <- x_d - delta(x) from x = x_d, stopped when the step is below
  INVERSE_STEP_PX (in px); a point that has not stopped after INVERSE_MAX_ITER steps raises. When the file is
  loaded, the image rectangle R (pixel edges) is grown by the iteration's reach rho = 2 sup_R |delta| and
  sup |delta| over the grown rectangle must not exceed rho, so the iteration maps the ball B(x_d, rho) into
  itself; L = sup ||J_delta||_2 there (px frame) is its contraction constant, and a model with L >=
  CONTRACTION_MAX is refused. After the stop the error is at most step L / (1 - L). Both suprema are taken on a
  257 x 257 grid that includes the edges and corners [num].
- The analytic Jacobian J_D is used for the gradients and the covariance (`kdic.image.lens_correct`); the images
  are never resampled (D-73a), and no built-in or camera lens profile is ever applied (FR-017).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kdic.image.preprocess_errors import R_DISTORTION, R_FILE, PreprocessRefused, Refusal

DISTORTION_SCHEMA = "kdic-distortion/1"
MODEL = "brown-conrady"
GRIDS = ("superpixel", "image")
COEFFICIENTS = ("k1", "k2", "k3", "p1", "p2")
GEOMETRY = ("cx", "cy", "fx", "fy")
KEYS = ("schema", "model") + COEFFICIENTS + GEOMETRY + ("grid", "full_frame_shape", "source")
INVERSE_STEP_PX = 1e-10            # SPREP.distortion_inverse_step_px
INVERSE_MAX_ITER = 100             # SPREP.distortion_inverse_max_iter
CONTRACTION_MAX = 0.5              # SPREP.distortion_contraction_max
BOUND_GRID = 257                   # points per side of the grid on which the suprema are taken [num]
NOT_CORRECTED = "Lens distortion is not corrected."
_FIX = ("calibrate on the analysis images' grid (k-dic preprocess --export-grey for a7 II RAW) and use the "
        "Brown-Conrady keys of contract §4.2 only")


class InverseNotConverged(ArithmeticError):
    """The iterated inverse did not stop within INVERSE_MAX_ITER steps (never an unconverged value)."""


def _refuse(cause: str, rule: str = R_DISTORTION, fix: str = _FIX) -> PreprocessRefused:
    return PreprocessRefused([(rule, cause, fix)])


@dataclass(frozen=True)
class LensModel:
    """A Brown-Conrady model on one pixel grid (contract §2, §4.2); `offset` is a crop's (x0, y0) (FR-015)."""

    k1: float
    k2: float
    k3: float
    p1: float
    p2: float
    cx: float
    cy: float
    fx: float
    fy: float
    grid: str
    full_frame_shape: tuple[int, int]
    sha256: str = ""
    source: str = ""
    offset: tuple[int, int] = (0, 0)
    contraction_L: float = field(init=False)
    reach_px: float = field(init=False)

    def __post_init__(self) -> None:
        bad = [k for k in COEFFICIENTS + GEOMETRY if isinstance(getattr(self, k), bool)
               or not isinstance(getattr(self, k), (int, float)) or not math.isfinite(getattr(self, k))]
        bad += [k for k in ("fx", "fy") if k not in bad and getattr(self, k) <= 0]
        if bad:
            raise _refuse(f"lens model: {', '.join(bad)} must be finite numbers (fx and fy > 0)")
        if self.grid not in GRIDS:
            raise _refuse(f"lens model: grid {self.grid!r} is not one of {', '.join(GRIDS)}")
        shape = tuple(self.full_frame_shape)
        if len(shape) != 2 or not all(isinstance(s, int) and not isinstance(s, bool) and s > 0 for s in shape):
            raise _refuse(f"lens model: full_frame_shape {list(self.full_frame_shape)} is not [rows, columns]")
        for k in COEFFICIENTS + GEOMETRY:
            object.__setattr__(self, k, float(getattr(self, k)))
        object.__setattr__(self, "full_frame_shape", shape)
        object.__setattr__(self, "offset", tuple(int(v) for v in self.offset))
        L, reach = _contraction(self)
        if not L < CONTRACTION_MAX:
            raise _refuse(f"lens model ({self.source or 'no source'}): its inverse does not contract over the "
                          f"image (contraction L = {L:.4g}; below {CONTRACTION_MAX} is required)")
        object.__setattr__(self, "contraction_L", L)
        object.__setattr__(self, "reach_px", reach)

    def shifted(self, x0: int, y0: int) -> "LensModel":
        """The model in the coordinates of a crop at (x0, y0): centre minus the offset, exactly (FR-015)."""
        return dataclasses.replace(self, cx=self.cx - x0, cy=self.cy - y0,
                                   offset=(self.offset[0] + int(x0), self.offset[1] + int(y0)))

    def coefficients(self) -> dict:
        return {k: getattr(self, k) for k in COEFFICIENTS + GEOMETRY}

    def to_record(self) -> dict:
        """The record's `lens` block (contract §5)."""
        return {"model": MODEL, "applied": "after correlation", "coefficients": self.coefficients(),
                "contraction_L": self.contraction_L, "sha256": self.sha256, "grid": self.grid,
                "full_frame_shape": list(self.full_frame_shape), "source": self.source}


# ------------------------------------------------------------------ the maps
def _normal(m: LensModel, X, Y) -> tuple[np.ndarray, np.ndarray]:
    return (np.asarray(X, dtype=np.float64) - m.cx) / m.fx, (np.asarray(Y, dtype=np.float64) - m.cy) / m.fy


def _delta(m: LensModel, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """delta = D - identity in normalised coordinates."""
    r2 = x * x + y * y
    radial = r2 * (m.k1 + r2 * (m.k2 + r2 * m.k3))
    return (x * radial + 2.0 * m.p1 * x * y + m.p2 * (r2 + 2.0 * x * x),
            y * radial + m.p1 * (r2 + 2.0 * y * y) + 2.0 * m.p2 * x * y)


def distort(model: LensModel, X, Y) -> tuple[np.ndarray, np.ndarray]:
    """Ideal to recorded positions (px), the forward map D; NaN stays NaN."""
    x, y = _normal(model, X, Y)
    dx, dy = _delta(model, x, y)
    return model.cx + model.fx * (x + dx), model.cy + model.fy * (y + dy)


def _jacobian_n(m: LensModel, x, y) -> np.ndarray:
    r2 = x * x + y * y
    rad = 1.0 + r2 * (m.k1 + r2 * (m.k2 + r2 * m.k3))
    drad = m.k1 + r2 * (2.0 * m.k2 + 3.0 * r2 * m.k3)               # d(radial) / d(r^2)
    off = 2.0 * x * y * drad + 2.0 * m.p1 * x + 2.0 * m.p2 * y
    out = np.empty(np.shape(x) + (2, 2))
    out[..., 0, 0] = rad + 2.0 * x * x * drad + 2.0 * m.p1 * y + 6.0 * m.p2 * x
    out[..., 0, 1] = off
    out[..., 1, 0] = off
    out[..., 1, 1] = rad + 2.0 * y * y * drad + 6.0 * m.p1 * y + 2.0 * m.p2 * x
    return out


def jacobian(model: LensModel, X, Y) -> np.ndarray:
    """J_D = dD/dX at ideal positions, in px (shape (..., 2, 2), rows x_d, y_d; columns X, Y)."""
    x, y = _normal(model, X, Y)
    J = _jacobian_n(model, x, y)
    J[..., 0, 1] *= model.fx / model.fy
    J[..., 1, 0] *= model.fy / model.fx
    return J


def undistort(model: LensModel, Xd, Yd) -> tuple[np.ndarray, np.ndarray]:
    """Recorded to ideal positions (px), U = D^-1 by fixed-point iteration (contract §4.2); NaN stays NaN; the
    inputs are not changed."""
    xd, yd = _normal(model, Xd, Yd)
    shape = np.broadcast_shapes(xd.shape, yd.shape)
    xd, yd = np.broadcast_to(xd, shape).ravel(), np.broadcast_to(yd, shape).ravel()
    x, y = xd.copy(), yd.copy()
    active = np.flatnonzero(np.isfinite(xd) & np.isfinite(yd))
    for _ in range(INVERSE_MAX_ITER):
        if not active.size:
            break
        dx, dy = _delta(model, x[active], y[active])
        nx, ny = xd[active] - dx, yd[active] - dy
        step = np.hypot((nx - x[active]) * model.fx, (ny - y[active]) * model.fy)
        x[active], y[active] = nx, ny
        active = active[~(step < INVERSE_STEP_PX)]
    else:
        if active.size:
            raise InverseNotConverged(f"the lens model's inverse did not stop within {INVERSE_MAX_ITER} steps "
                                      f"at {active.size} point(s), for example recorded "
                                      f"({float(model.cx + model.fx * xd[active[0]]):.3f}, "
                                      f"{float(model.cy + model.fy * yd[active[0]]):.3f}) px")
    return (model.cx + model.fx * x).reshape(shape), (model.cy + model.fy * y).reshape(shape)


# ------------------------------------------------------------------ the contraction bound (checked at load)
def _sup_delta(m: LensModel, X, Y) -> float:
    dx, dy = _delta(m, *_normal(m, X, Y))
    return float(np.hypot(dx * m.fx, dy * m.fy).max())


def _grid(m: LensModel, pad: float):
    h, w = m.full_frame_shape
    ox, oy = m.offset
    xs = np.linspace(-0.5 - ox - pad, w - 0.5 - ox + pad, BOUND_GRID)
    ys = np.linspace(-0.5 - oy - pad, h - 0.5 - oy + pad, BOUND_GRID)
    return np.meshgrid(xs, ys)


def _spectral_norm(M: np.ndarray) -> np.ndarray:
    a, b, c, d = M[..., 0, 0], M[..., 0, 1], M[..., 1, 0], M[..., 1, 1]
    fro = a * a + b * b + c * c + d * d
    det = a * d - b * c
    return np.sqrt(0.5 * (fro + np.sqrt(np.maximum(fro * fro - 4.0 * det * det, 0.0))))


def _contraction(m: LensModel) -> tuple[float, float]:
    reach = 2.0 * _sup_delta(m, *_grid(m, 0.0))
    X, Y = _grid(m, reach)
    if _sup_delta(m, X, Y) > reach:
        return math.inf, reach
    J = jacobian(m, X, Y)
    J[..., 0, 0] -= 1.0
    J[..., 1, 1] -= 1.0
    return float(_spectral_norm(J).max()), reach


# ------------------------------------------------------------------ the calibration file and the checks
def _value_problems(raw: dict) -> list[str]:
    """The faults of the keys that are present (missing keys are named separately)."""
    out = []
    for k in COEFFICIENTS + GEOMETRY:
        v = raw.get(k, 1.0)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            out.append(f"{k} = {v!r} is not a finite number")
        elif k in ("fx", "fy") and v <= 0:
            out.append(f"{k} = {v!r} must be > 0")
    shape = raw.get("full_frame_shape", [1, 1])
    if not (isinstance(shape, list) and len(shape) == 2 and all(isinstance(s, int) and not isinstance(s, bool)
                                                                and s > 0 for s in shape)):
        out.append(f"full_frame_shape = {shape!r} is not [rows, columns]")
    if raw.get("grid", GRIDS[0]) not in GRIDS:
        out.append(f"grid = {raw['grid']!r} is not one of {', '.join(GRIDS)}")
    if not isinstance(raw.get("source", ""), str):
        out.append("source must be a string saying how the calibration was made")
    return out


def load_lens_model(path, sha256: str | None = None) -> LensModel:
    """Read a `kdic-distortion/1` file (contract §4.2): known keys only, every fault named at once."""
    p = Path(path)
    if not p.is_file():
        raise _refuse(f"lens calibration file {p} not found", R_FILE, "give the path of the calibration file")
    data = p.read_bytes()
    own = hashlib.sha256(data).hexdigest()
    if sha256 is not None and sha256.lower() != own:
        raise _refuse(f"lens calibration file {p.name}: sha256 {own} differs from the given {sha256.lower()}",
                      R_FILE, "use the file the checksum belongs to, or remove the checksum")
    try:
        raw = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _refuse(f"lens calibration file {p.name} is not UTF-8 JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise _refuse(f"lens calibration file {p.name} is not a JSON object")
    problems = [f"unknown key {k!r} (refused, never ignored)" for k in sorted(set(raw) - set(KEYS))]
    problems += [f"missing key {k!r}" for k in KEYS if k not in raw]
    if raw.get("schema", DISTORTION_SCHEMA) != DISTORTION_SCHEMA:
        problems.append(f"schema {raw['schema']!r} is not {DISTORTION_SCHEMA!r}")
    if raw.get("model", MODEL) != MODEL:
        problems.append(f"model {raw['model']!r} is not {MODEL!r}")
    problems += _value_problems(raw)
    if problems:
        raise PreprocessRefused([(R_DISTORTION, f"lens calibration file {p.name}: {q}", _FIX) for q in problems])
    return LensModel(**{k: raw[k] for k in COEFFICIENTS + GEOMETRY}, grid=raw["grid"],
                     full_frame_shape=tuple(raw["full_frame_shape"]), sha256=own, source=raw["source"])


def grid_of(image) -> tuple[str, tuple[int, int]]:
    """The images' pixel grid and full-frame shape, as a calibration file must state them (FR-018)."""
    from kdic.io.raw_arw import ArwImage
    return ("superpixel" if isinstance(image, ArwImage) else "image"), tuple(int(s) for s in image.info.shape)


def check_lens_grid(model: LensModel, *, grid: str, full_frame_shape) -> list[Refusal]:
    """Refusals when the file was made on another grid or full-frame size than the images, naming both."""
    out: list[Refusal] = []
    shape = tuple(int(s) for s in full_frame_shape)
    if model.grid != grid:
        out.append((R_DISTORTION, f"the lens file was made on the {model.grid!r} grid, the images are on the "
                    f"{grid!r} grid", _FIX))
    if model.full_frame_shape != shape:
        a, b = model.full_frame_shape, shape
        out.append((R_DISTORTION, f"the lens file's full frame is {a[0]} x {a[1]} px, the images' {b[0]} x "
                    f"{b[1]} px (rows x columns); a calibration from the camera's JPEG images is invalid for RAW",
                    _FIX))
    return out


def lens_text(model: LensModel, file_name: str) -> str:
    """The text of GPG Table 6.1 row C4 and Table 6.2 row A9 (contract §4.3)."""
    c = model.coefficients()
    return (f"Brown-Conrady (k1 {c['k1']:.6g}, k2 {c['k2']:.6g}, k3 {c['k3']:.6g}, p1 {c['p1']:.6g}, "
            f"p2 {c['p2']:.6g}, centre (cx, cy) ({c['cx']:.6g}, {c['cy']:.6g}) px, scale (fx, fy) "
            f"({c['fx']:.6g}, {c['fy']:.6g}) px), applied after correlation to positions, displacements and "
            f"gradients; calibration file {file_name}, sha256 {model.sha256}")


def __getattr__(name: str):
    """`correct_result` lives in `kdic.image.lens_correct` (contract §1.1 names it here)."""
    if name == "correct_result":
        from kdic.image.lens_correct import correct_result
        return correct_result
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
