"""What a kept value's subset holds in the run's reference image: its pattern features and its information weights
(TRAIN8 unit T8-SPARSE; lead ruling 263; RED3's BLOCK N1).

Provenance: written by the T8-SPARSE builder from the diagnosis of N1 (plans/logs/T8-SPARSE.md, item 1), the iDICs
Good Practices Guide's rule for the subset size (GPG2 5.2.7, GPG2:3069-3070: "The rule of thumb is that the subset
should contain a minimum of three DIC pattern features"), the robust preflight's own feature detector
(`preflight_measure.feature_map`) and the zero-normalised Gauss-Newton Hessian of `core.screen` (its steepest-descent
images with the mean and the reference grey's direction projected out); no third-party code.

Both numbers are read in frame 0, the run's reference image, at the value's reference position (a chained subset
follows the same material, whose spots move by about the strain times the half-width: on N1 the weights of frame 0
lie within 10 to 30 % of photo k-1's), at the size that solved the value:
- `count`: how many of the preflight's pattern features (the local extrema of the locally normalised image that
  `preflight_measure.speckle` counts, inside the ROI and off clipped pixels) lie inside the square subset;
  MIN_FEATURES is the GPG's three (register SSPARSE.min_features).
- `rows`: B (2 x 6), the translation rows of H^-1 G. H = SD^T SD, SD the subset's first-order steepest-descent images
  (f_x, f_y, f_x xi, f_x eta, f_y xi, f_y eta; xi, eta the offsets over the half-width M) with the mean and the
  reference grey's direction projected out, as the engine's zero-normalised criterion does; G = SD^T R, R the six
  second-order monomials times the gradients (f_x X^2 / 2, f_x X Y, f_x Y^2 / 2, then f_y alike; X, Y in px). For
  a motion whose second-order part is (u_xx X^2 + 2 u_xy X Y + u_yy Y^2) / 2 in u (v alike) the first-order solve at
  convergence without noise, linearised in the image, is off at the centre by B c, c = (u_xx, u_xy, u_yy, v_xx, v_xy,
  v_yy). With even information (gradients alike everywhere, uncorrelated) B's u row is (k, 0, k, 0, 0, 0),
  k = M (M + 1) / 6: rule S's own term (`robust.marks.shape`). Where the pattern sits in a few spots off the centre,
  the same curvature moves the centre several times more (N1: the subset's own projection of the true field gave the
  error 0.60 of 0.74 px, rule S's uniform term 0.12 px).
A subset that leaves the image has no weights (NaN). Clipped reference pixels leave the subset with weight 0, as in
the solve (`screen.nb_select`).
"""
from __future__ import annotations

import numpy as np

from kdic.robust import preflight_measure as pm

MIN_FEATURES = 3            # GPG2 5.2.7 (register SSPARSE.min_features): fewer features than this make a thin subset
BLOCK_PIXELS = 1 << 19      # subset pixels per block of the weights' gather (memory bound, about 50 MB)


class SubsetInfo:
    """The reference image's tables f, f_x, f_y (the engine's own, (H, W)), its feature map (bool (H, W)) and the
    run's points (xs, ys: reference positions, rounded to the integer centres the solver uses)."""

    def __init__(self, f, fx, fy, features, xs, ys, clip=None):
        self.f = np.asarray(f, dtype=np.float64)
        keep = 1.0 if clip is None else (np.asarray(clip) == 0).astype(np.float64)
        self.fx, self.fy = np.asarray(fx, dtype=np.float64) * keep, np.asarray(fy, dtype=np.float64) * keep
        self.features = np.asarray(features, dtype=bool)
        if self.features.shape != self.f.shape or self.fx.shape != self.f.shape or self.fy.shape != self.f.shape:
            raise ValueError(f"tables {self.f.shape}, {self.fx.shape}, {self.fy.shape} and features "
                             f"{self.features.shape} must have one shape")
        self.xs = np.rint(np.asarray(xs, dtype=np.float64)).astype(np.int64)
        self.ys = np.rint(np.asarray(ys, dtype=np.float64)).astype(np.int64)
        total = np.zeros((self.f.shape[0] + 1, self.f.shape[1] + 1))
        total[1:, 1:] = np.cumsum(np.cumsum(self.features, axis=0), axis=1)
        self._total = total
        self._rows: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    @classmethod
    def of_run(cls, prepared) -> SubsetInfo | None:
        """The run's: frame 0's tables from its first pair's solver, the preflight's features of frame 0 inside the
        ROI and off clipped pixels, the run's points. None for a solver without an image pair (test fakes)."""
        from kdic.core.adaptive_subset import unwrap  # noqa: PLC0415  (core imports nothing of robust)
        pair = getattr(unwrap(prepared.solver), "pair", None)
        if pair is None:
            return None
        grey, fs, _, clipped = pm.load(prepared.first)
        features = pm.feature_map(grey, prepared.roi0, pm.clip_mask(grey, fs, clipped))
        t = pair.tables
        return cls(t.f, t.fx, t.fy, features, prepared.points[0], prepared.points[1], clip=pair.ref_clip)

    def count(self, idx, size: int) -> np.ndarray:
        """(n,) float: the features inside the square subset of `size` px of each point `idx` (clipped to the image)."""
        idx = np.asarray(idx, dtype=np.int64)
        m = (int(size) - 1) // 2
        h, w = self.features.shape
        r0, r1 = np.clip(self.ys[idx] - m, 0, h), np.clip(self.ys[idx] + m + 1, 0, h)
        c0, c1 = np.clip(self.xs[idx] - m, 0, w), np.clip(self.xs[idx] + m + 1, 0, w)
        t = self._total
        return t[r1, c1] - t[r0, c1] - t[r1, c0] + t[r0, c0]

    def rows(self, idx, size: int) -> np.ndarray:
        """(n, 2, 6): B of each point `idx` at the subset `size` (module docstring), worked out once per point and
        size; NaN where the subset leaves the image."""
        idx = np.asarray(idx, dtype=np.int64)
        size = int(size)
        if size not in self._rows:
            self._rows[size] = (np.full((self.xs.size, 2, 6), np.nan), np.zeros(self.xs.size, dtype=bool))
        table, done = self._rows[size]
        need = np.unique(idx[~done[idx]])
        if need.size:
            table[need] = weights(self.f, self.fx, self.fy, self.xs[need], self.ys[need], size)
            done[need] = True
        return table[idx]


def weights(f, fx, fy, ix, iy, size: int) -> np.ndarray:
    """(n, 2, 6): B at the integer centres (ix, iy) for the square subset of `size` px (module docstring)."""
    m = (size - 1) // 2
    dy, dx = (a.ravel() for a in np.mgrid[-m:m + 1, -m:m + 1])
    xi, eta = dx / m, dy / m
    h, w = f.shape
    out = np.full((ix.size, 2, 6), np.nan)
    block = max(1, BLOCK_PIXELS // dx.size)
    for start in range(0, ix.size, block):
        sl = slice(start, start + block)
        rows, cols = iy[sl, None] + dy[None, :], ix[sl, None] + dx[None, :]
        inside = (rows.min(axis=1) >= 0) & (cols.min(axis=1) >= 0) & (rows.max(axis=1) < h) & (cols.max(axis=1) < w)
        if not inside.any():
            continue
        rows, cols = rows[inside], cols[inside]
        gx, gy, g = fx[rows, cols], fy[rows, cols], f[rows, cols]
        sd = np.stack([gx, gy, gx * xi, gx * eta, gy * xi, gy * eta], axis=-1)
        mono = np.stack([gx * xi * xi / 2, gx * xi * eta, gx * eta * eta / 2,
                         gy * xi * xi / 2, gy * xi * eta, gy * eta * eta / 2], axis=-1) * float(m * m)
        ft = g - g.mean(axis=1, keepdims=True)
        norm = np.maximum(np.einsum("bp,bp->b", ft, ft), np.finfo(np.float64).tiny)[:, None]
        sd = sd - sd.mean(axis=1, keepdims=True)
        sd = sd - ft[..., None] * (np.einsum("bp,bpi->bi", ft, sd) / norm)[:, None, :]
        hess = np.matmul(np.swapaxes(sd, 1, 2), sd)
        rhs = np.matmul(np.swapaxes(sd, 1, 2), mono)
        out[np.flatnonzero(inside) + start] = _solve(hess, rhs)[:, :2, :]
    return out


def _solve(hess: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """H^-1 G per point; a singular H (a subset with no pattern) gives NaN for that point."""
    try:
        return np.linalg.solve(hess, rhs)
    except np.linalg.LinAlgError:
        out = np.full(rhs.shape, np.nan)
        for i, (a, b) in enumerate(zip(hess, rhs)):
            try:
                out[i] = np.linalg.solve(a, b)
            except np.linalg.LinAlgError:
                pass                     # singular: no weights; rule S keeps its uniform term there
        return out
