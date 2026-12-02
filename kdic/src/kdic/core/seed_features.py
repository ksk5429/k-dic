"""The feature fallback of seeding: a global rotation estimate from ORB or AKAZE matches (plan S7 track A; KR-042,
ARCH 6 row 12, 9.4 D10).

Provenance: written by the S7 track A builder from ARCH 6 row 12 (ORB/AKAZE with `cv2.setNumThreads(1)` and a fixed
RNG seed) and the plan conventions (seed = `kdic.seeds.derive(job_key, "seed_features")`). OpenCV (BSD/Apache, a
declared runtime dependency, KR-151) detects and describes the keypoints and matches them; the model fit is written
here: a RANSAC (Fischler and Bolles 1981) over two-point similarity hypotheses, then the closed-form least-squares
similarity on the inliers (Umeyama 1991, with complex numbers z = x + i y). No third-party code is copied.

Determinism: OpenCV runs with one thread (`cv2.setNumThreads(1)`, process-wide, so it is set and restored under a
module lock), the matcher is the brute-force Hamming matcher with cross-check, matches are sorted by (distance,
query, train), and the RANSAC draws come from numpy's PCG64 seeded with the caller's `rng_seed` (the derived seed, so
it enters provenance). The estimate gives the rotation (and the scale) of the current image against the reference;
seeding then searches with the template at that angle (core/seed.py), so the uniqueness test and the IC-GN refinement
are the same as for an FFT seed.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import cv2
import numpy as np

METHODS = ("orb", "akaze")
N_FEATURES = 4000          # ORB keypoints per image [prop]
RANSAC_DRAWS = 2000        # two-point hypotheses [prop]
INLIER_PX = 2.0            # inlier distance [prop]
MIN_INLIERS = 8            # fewer inliers: no estimate [prop]
_CV_LOCK = threading.Lock()


@dataclass(frozen=True)
class Similarity:
    """x' = scale R(angle) x + (tx, ty), angle positive from +x towards +y (ARCH 4.4); inliers of the fit."""

    angle_deg: float
    scale: float
    tx: float
    ty: float
    inliers: int


def available(method: str) -> bool:
    """Whether this OpenCV build provides the feature method."""
    if method not in METHODS:
        raise ValueError(f"feature method must be one of {METHODS}, got {method!r}")
    return hasattr(cv2, "ORB_create") if method == "orb" else hasattr(cv2, "AKAZE_create")


def to_uint8(image, full_scale: float) -> np.ndarray:
    """Grey levels scaled to 8 bits by the image's full scale (what the detectors read)."""
    a = np.asarray(image, dtype=np.float64)
    return np.clip(np.rint(np.nan_to_num(a) * (255.0 / float(full_scale))), 0, 255).astype(np.uint8)


def require(method: str) -> None:
    """Raise ValueError when this OpenCV build lacks the feature method."""
    if not available(method):
        raise ValueError(f"the feature fallback {method.upper()} is not in this OpenCV build ({cv2.__version__}); "
                         "choose feature_fallback='orb' or 'none'")


def _detector(method: str):
    require(method)
    return cv2.ORB_create(nfeatures=N_FEATURES) if method == "orb" else cv2.AKAZE_create()


def _keypoints(detector, image: np.ndarray, mask: np.ndarray | None):
    """(points (n, 2) f8, descriptors) of one 8-bit image; called with one OpenCV thread, under the lock."""
    kp, desc = detector.detectAndCompute(image, None if mask is None else mask.astype(np.uint8) * 255)
    pts = np.array([k.pt for k in kp], dtype=np.float64).reshape(-1, 2)
    return pts, desc


def _match(d1, d2) -> np.ndarray:
    """(m, 2) index pairs of cross-checked Hamming matches, sorted by (distance, query, train)."""
    if d1 is None or d2 is None or len(d1) == 0 or len(d2) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    found = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    rows = sorted((m.distance, m.queryIdx, m.trainIdx) for m in found)
    return np.array([(q, t) for _, q, t in rows], dtype=np.int64).reshape(-1, 2)


def estimate_rotation(reference, current, full_scale: float, *, method: str, rng_seed: int,
                      mask: np.ndarray | None = None) -> Similarity | None:
    """The similarity mapping the reference onto the current image, or None when the matches do not support one.

    mask: bool (H, W) of the reference (the ROI), or None. rng_seed: the RANSAC seed (`kdic.seeds.derive`).
    """
    ref8, cur8 = to_uint8(reference, full_scale), to_uint8(current, full_scale)
    with _CV_LOCK:
        previous = cv2.getNumThreads()
        cv2.setNumThreads(1)
        try:
            detector = _detector(method)
            p1, d1 = _keypoints(detector, ref8, mask)
            p2, d2 = _keypoints(detector, cur8, None)
            pairs = _match(d1, d2)
        finally:
            cv2.setNumThreads(previous)
    if pairs.shape[0] == 0:
        return None
    return fit_similarity(p1[pairs[:, 0]], p2[pairs[:, 1]], rng_seed=rng_seed)


def fit_similarity(src, dst, *, rng_seed: int) -> Similarity | None:
    """RANSAC over two-point hypotheses, then least squares on the inliers (module docstring)."""
    src, dst = np.asarray(src, dtype=np.float64), np.asarray(dst, dtype=np.float64)
    n = src.shape[0]
    if n < max(MIN_INLIERS, 2):
        return None
    z, w = src[:, 0] + 1j * src[:, 1], dst[:, 0] + 1j * dst[:, 1]
    rng = np.random.Generator(np.random.PCG64(rng_seed))
    i = rng.integers(0, n, RANSAC_DRAWS)
    j = rng.integers(0, n, RANSAC_DRAWS)
    dz = z[j] - z[i]
    good = np.abs(dz) >= 1.0                                 # two distinct points at least 1 px apart
    best, best_count = None, 0
    for a_i, a_j in zip(i[good], j[good]):
        a = (w[a_j] - w[a_i]) / (z[a_j] - z[a_i])
        b = w[a_i] - a * z[a_i]
        inliers = np.abs(a * z + b - w) <= INLIER_PX
        count = int(inliers.sum())
        if count > best_count:                               # strictly more: the first best draw is kept
            best, best_count = inliers, count
    if best is None or best_count < MIN_INLIERS:
        return None
    zi, wi = z[best], w[best]
    mz, mw = zi.mean(), wi.mean()
    a = np.sum((wi - mw) * np.conj(zi - mz)) / np.sum(np.abs(zi - mz) ** 2)
    b = mw - a * mz
    return Similarity(math.degrees(math.atan2(a.imag, a.real)), float(abs(a)), float(b.real), float(b.imag),
                      best_count)
