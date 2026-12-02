"""Immutable result types in structure-of-arrays layout (ARCH 4.5; KR-024, KR-101, KR-102).

Provenance: written from KDIC_ARCHITECTURE.md 4.5 (specification level); no third-party code.

Arrays are private copies marked read-only. A point whose status is not CONVERGED holds NaN in every float
field, never a value (KR-024). `SeriesResult`, the lazy view over the HDF5 series store, comes with that store
(plan S13).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from kdic.status import Status

_FP_FLOAT = ("u", "v", "sf_dudx", "sf_dudy", "sf_dvdx", "sf_dvdy", "zncc", "znssd_ratio", "sigma_u", "sigma_v",
             "cov_uv", "residual_norm")
_OPTIONAL = ("sf_dudx", "sf_dudy", "sf_dvdx", "sf_dvdy", "znssd_ratio", "flags", "sigma_u", "sigma_v", "cov_uv",
             "params")
_STATUS_VALUES = {int(s) for s in Status}
MEASURES = ("small", "green_lagrange", "almansi", "hencky", "gradient")


def _frozen(value: Any, dtype: Any) -> np.ndarray:
    arr = np.array(value, dtype=dtype, copy=True)
    arr.setflags(write=False)
    return arr


def _exact_int(name: str, value: Any, dtype: Any) -> np.ndarray:
    src = np.asarray(value)
    if src.dtype.kind not in "iu" and src.size:
        raise ValueError(f"{name} must hold integers, got dtype {src.dtype}")
    out = src.astype(dtype)
    if not np.array_equal(out, src):
        raise ValueError(f"{name} holds values outside {np.dtype(dtype)}")
    return out


@dataclass(frozen=True, eq=False)
class DisplacementResult:
    x: np.ndarray
    y: np.ndarray
    images: tuple[str, ...]
    image_sha256: tuple[str, ...]
    frame_index: np.ndarray
    pair_ref_index: np.ndarray
    u: np.ndarray
    v: np.ndarray
    zncc: np.ndarray
    status: np.ndarray
    iterations: np.ndarray
    sf_dudx: np.ndarray | None = None
    sf_dudy: np.ndarray | None = None
    sf_dvdx: np.ndarray | None = None
    sf_dvdy: np.ndarray | None = None
    znssd_ratio: np.ndarray | None = None
    flags: np.ndarray | None = None
    sigma_u: np.ndarray | None = None
    sigma_v: np.ndarray | None = None
    cov_uv: np.ndarray | None = None
    params: np.ndarray | None = None
    blocks: Mapping[str, Any] = field(default_factory=dict)   # convention, settings, execution, provenance, links
    residual_norm: np.ndarray | None = None    # plan S7b (KR-217): (F, P), a diagnostic outside the result digest
    gradient_cov: np.ndarray | None = None   # (F, P, 6, 6) WG block (A-H1); not in refresults/2 or result_digest

    def __post_init__(self) -> None:
        put = lambda name, value: object.__setattr__(self, name, value)  # noqa: E731
        put("images", tuple(str(i) for i in self.images))
        put("image_sha256", tuple(str(h) for h in self.image_sha256))
        put("x", _frozen(self.x, np.float64))
        put("y", _frozen(self.y, np.float64))
        n_img, n_pts = len(self.images), self.x.shape[0]
        if self.x.ndim != 1 or self.y.shape != self.x.shape:
            raise ValueError("x and y must be 1-D arrays of one length P")
        if len(self.image_sha256) != n_img or n_img < 2:
            raise ValueError("images and image_sha256 need one entry per image, the reference included")
        for name in ("frame_index", "pair_ref_index"):
            put(name, _frozen(_exact_int(name, getattr(self, name), np.int64), np.int64))
        n_fr = self.frame_index.shape[0]
        if self.frame_index.ndim != 1 or self.pair_ref_index.shape != (n_fr,):
            raise ValueError("frame_index and pair_ref_index must be 1-D arrays of one length F")
        if np.any(self.frame_index < 1) or np.any(self.frame_index >= n_img):
            raise ValueError("frame_index must point at a deformed image (1 <= value < N)")
        if np.any(self.pair_ref_index < 0) or np.any(self.pair_ref_index >= self.frame_index):
            raise ValueError("pair_ref_index must be an earlier image (0 <= value < frame_index)")
        status = _exact_int("status", self.status, np.int8)
        if status.shape != (n_fr, n_pts) or not set(np.unique(status).tolist()) <= _STATUS_VALUES:
            raise ValueError("status must be (F, P) and hold Status codes only")
        failed = status != Status.CONVERGED
        put("status", _frozen(status, np.int8))
        put("iterations", _frozen(_exact_int("iterations", self.iterations, np.int16), np.int16))
        if self.flags is not None:
            put("flags", _frozen(_exact_int("flags", self.flags, np.uint16), np.uint16))
        for name in ("iterations", "flags"):
            arr = getattr(self, name)
            if arr is not None and arr.shape != (n_fr, n_pts):
                raise ValueError(f"{name} must have shape (F, P) = {(n_fr, n_pts)}")
        for name in _FP_FLOAT:
            value = getattr(self, name)
            if value is None:
                continue
            arr = np.array(value, dtype=np.float64, copy=True)
            if arr.shape != (n_fr, n_pts):
                raise ValueError(f"{name} must have shape (F, P) = {(n_fr, n_pts)}, got {arr.shape}")
            arr[failed] = np.nan
            put(name, _frozen(arr, np.float64))
        if self.params is not None:
            arr = np.array(self.params, dtype=np.float64, copy=True)
            if arr.ndim != 3 or arr.shape[:2] != (n_fr, n_pts):
                raise ValueError("params must have shape (F, P, n_p)")
            arr[failed] = np.nan
            put("params", _frozen(arr, np.float64))
        if self.gradient_cov is not None:
            arr = np.array(self.gradient_cov, dtype=np.float64, copy=True)
            if arr.shape != (n_fr, n_pts, 6, 6):
                raise ValueError(f"gradient_cov must have shape (F, P, 6, 6) = {(n_fr, n_pts, 6, 6)}, got {arr.shape}")
            arr[failed] = np.nan
            put("gradient_cov", _frozen(arr, np.float64))
        put("blocks", dict(self.blocks))

    @property
    def n_frames(self) -> int:
        return int(self.frame_index.shape[0])

    @property
    def n_points(self) -> int:
        return int(self.x.shape[0])

    @property
    def valid(self) -> np.ndarray:
        out = self.status == Status.CONVERGED
        out.setflags(write=False)
        return out


@dataclass(frozen=True, eq=False)
class StrainResult:
    """Strain on the displacement points: measure, GPG App. C method, window and VSG (plan S8 fills it)."""

    measure: str
    gpg_method: str
    window_points: int | None
    vsg_px: tuple[float, float]
    dudx: np.ndarray
    dudy: np.ndarray
    dvdx: np.ndarray
    dvdy: np.ndarray
    exx: np.ndarray
    eyy: np.ndarray
    exy: np.ndarray

    def __post_init__(self) -> None:
        if self.measure not in MEASURES:
            raise ValueError(f"measure must be one of {MEASURES}, got {self.measure!r}")
        if not self.gpg_method.startswith("C."):
            raise ValueError("gpg_method names a GPG Appendix C method (C.1 ... C.6)")
        object.__setattr__(self, "vsg_px", tuple(float(v) for v in self.vsg_px))
        shape = np.shape(self.dudx)
        for name in ("dudx", "dudy", "dvdx", "dvdy", "exx", "eyy", "exy"):
            arr = _frozen(getattr(self, name), np.float64)
            if arr.shape != shape or arr.ndim != 2:
                raise ValueError(f"{name} must be (F, P) like dudx")
            object.__setattr__(self, name, arr)
