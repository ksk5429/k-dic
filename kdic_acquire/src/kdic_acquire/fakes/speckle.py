"""Synthetic speckle with an exactly known displacement.

A pattern is a set of Gaussian speckles (standard deviation ``radius_px``) at continuous positions. An image is the
continuous field I(x, y) = background + contrast * (1 - exp(-S(x - u, y - v))), with S the sum of the speckles,
sampled at pixel centres (x = column, y = row). Rendering with (u, v) shifts the continuous field by exactly (u, v),
so a material point at (x, y) in the reference image is at (x + u, y + v) in the shifted one, with no
interpolation in between. The pattern extends beyond the image by a margin, so shifted images stay filled.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DEFAULT_BACKGROUND = 0.15
DEFAULT_CONTRAST = 0.70
_WINDOW_SIGMAS = 5.0


@dataclass(frozen=True)
class Pattern:
    xs: np.ndarray
    ys: np.ndarray
    radius_px: float
    seed: int | None = None
    fill: float | None = None

    def describe(self) -> dict:
        return {"n_speckles": int(self.xs.size), "radius_px": float(self.radius_px), "seed": self.seed,
                "fill": self.fill, "model": "sum of Gaussian speckles S; I = b + c (1 - exp(-S))"}


def make_pattern(width: int, height: int, *, seed: int, radius_px: float = 2.5, fill: float = 0.6,
                 margin_px: float = 32.0) -> Pattern:
    rng = np.random.default_rng(seed)
    area = (width + 2 * margin_px) * (height + 2 * margin_px)
    n = max(1, int(round(fill * area / (math.pi * (2 * radius_px) ** 2))))
    xs = rng.uniform(-margin_px, width + margin_px, n)
    ys = rng.uniform(-margin_px, height + margin_px, n)
    return Pattern(xs, ys, float(radius_px), seed, fill)


def render(pattern: Pattern, u: float, v: float, width: int, height: int, *,
           background: float = DEFAULT_BACKGROUND, contrast: float = DEFAULT_CONTRAST) -> np.ndarray:
    """The field shifted by (u, v) px, as float64 in [0, 1], shape (height, width)."""
    s = pattern.radius_px
    h = int(math.ceil(_WINDOW_SIGMAS * s))
    cx, cy = pattern.xs + u, pattern.ys + v
    keep = (cx > -h - 1) & (cx < width + h + 1) & (cy > -h - 1) & (cy < height + h + 1)
    cx, cy = cx[keep], cy[keep]
    offs = np.arange(-h, h + 1)
    ix = np.floor(cx).astype(np.int64)[:, None] + offs[None, :]
    iy = np.floor(cy).astype(np.int64)[:, None] + offs[None, :]
    gx = np.exp(-((ix - cx[:, None]) ** 2) / (2 * s * s))
    gy = np.exp(-((iy - cy[:, None]) ** 2) / (2 * s * s))
    vals = (gy[:, :, None] * gx[:, None, :]).ravel()
    rows = np.broadcast_to(iy[:, :, None], (iy.shape[0], iy.shape[1], ix.shape[1])).ravel()
    cols = np.broadcast_to(ix[:, None, :], (ix.shape[0], iy.shape[1], ix.shape[1])).ravel()
    ok = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    flat = np.bincount(rows[ok] * width + cols[ok], weights=vals[ok], minlength=width * height)
    field = flat.reshape(height, width)
    return background + contrast * (1.0 - np.exp(-field))


def to_uint16(img: np.ndarray, *, noise_sd: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """Scale [0, 1] to 16-bit DN, add Gaussian read noise of ``noise_sd`` DN, round and clip."""
    dn = img * 65535.0
    if noise_sd > 0:
        dn = dn + (rng or np.random.default_rng()).normal(0.0, noise_sd, dn.shape)
    return np.clip(np.rint(dn), 0, 65535).astype(np.uint16)
