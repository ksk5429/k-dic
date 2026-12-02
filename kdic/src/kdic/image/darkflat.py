"""Dark-frame subtraction and flat-field correction from the member's own frames: pure array functions (spec 003
Story 3; FR-009, FR-010, FR-011, FR-032; contract §4.6; plan "Design" item 5; ARCH §3, new row `image/darkflat.py`).

Provenance: written by lane PREP builder B from spec 003 and its contract (specification level): a mean, a
difference, a ratio and sample statistics; no third-party DIC or image-processing code was read.

Reading the frames, their checks (`kdic.image.darkflat_checks`), the order of the operations and the record are
the preprocessor's (`kdic.image.preprocess`). Here, for arrays of one shape:
- master frame: the mean of N frames, summed in the given order and divided by N (exact for exact data);
- master flat F̂ = mean of the N_F flat frames minus the mean of their N_FD dark frames; the normalising mean m is
  taken over the valid pixels of the whole flat, one value for a grey image and one per cell position c (R, G1,
  G2, B) for a RAW colour-filter mosaic, so no channel gain is introduced (KR-005, KR:247; the reader applies
  none, `kdic/src/kdic/io/raw_arw.py:18-20`); the normalised gain is F̂ / m;
- flat-invalid: F̂ <= 0 (a flat pixel at or below its dark), non-finite, or saturated in a flat frame; the gain is
  NaN there and the corrected value is NaN, never divided (FR-010);
- correction: I' = (I - D̂) / (F̂ / m), a new float64 array (the input is unchanged). For a RAW mosaic it runs per
  photosite before the grey conversion, which then uses black (0, 0, 0, 0) (FR-011);
- full scale after dark subtraction: camera white - mean(D̂) per cell position, averaged over the cell as the
  reader does (`raw_arw.py:328`), or the input's full scale - mean(D̂); flat division leaves it unchanged;
- noise (FR-032): the master's spatial standard deviation s (ddof 0, over the valid pixels), its own noise e = the
  RMS over pixels of (per-pixel sample standard deviation, ddof 1) / sqrt(N) (None, "not estimable", for N = 1),
  and the pattern sqrt(max(0, s^2 - e^2)); the own noise of F̂ adds the variances of its two means; for a flat
  both are relative to m. A master dark with e >= its pattern warns: subtraction adds more fixed pattern than it
  removes, and that noise is the same in every corrected image (contract §4.6);
- equal frames: a dark, flat or flat dark stack in which two frames hold equal values (as the float64 the mean
  takes) is refused by lane RAWDUP's `kdic.io.equal_samples.refuse_equal_samples`, naming every group by index
  (spec 002 FR-009's duplicate rule; lead ruling 58 1.5 (a)): one exposure twice would give a noise the stack
  never measured.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

POSITIONS = ("R", "G1", "G2", "B")                     # cell positions (row, column) (0,0), (0,1), (1,0), (1,1)
_CELL = ((0, 0), (0, 1), (1, 0), (1, 1))
NOT_ESTIMABLE = "not estimable from one frame"
DARK_PATTERN_WARNING = "dark subtraction adds more fixed pattern than it removes"
RECOMMENDED_FRAMES = 16                               # spec 003 FR-032 [proposed]; fewer are allowed
EQUAL_STACK = "; a stack of dark or flat frames with equal raw samples would report a noise it never measured"


def _frozen(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    a.setflags(write=False)
    return a


def _array(values, what: str) -> np.ndarray:
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 2 or not a.size:
        raise ValueError(f"{what} must be a non-empty 2-D array, got shape {a.shape}")
    return a


def _same(a: np.ndarray, b: np.ndarray, what: str) -> None:
    if a.shape != b.shape:
        raise ValueError(f"{what}: shape {b.shape} differs from {a.shape}")


def _check_pattern(pattern, shape) -> bool:
    if pattern is None:
        return False
    if np.asarray(pattern).shape != (2, 2):
        raise ValueError(f"a colour-filter pattern is a 2 x 2 array, got {pattern!r}")
    if shape[0] % 2 or shape[1] % 2:
        raise ValueError(f"a colour-filter mosaic is made of whole 2 x 2 cells, got shape {shape}")
    return True


@dataclass(frozen=True, eq=False)
class MasterFrame:
    """The mean of N frames (read-only float64) and its noise (contract §4.6, §5 `master_frames`)."""

    mean: np.ndarray
    frames: int
    spatial_std: float
    own_noise: float | None
    pattern_std: float | None
    relative: bool
    warning: str | None
    pixel_variance: np.ndarray | None = None          # per-pixel variance of the mean (sample var / N); None, N = 1

    def to_record(self) -> dict:
        out = {"frames": self.frames, "spatial_std": self.spatial_std, "own_noise": self.own_noise,
               "pattern_std": self.pattern_std, "relative_to_mean": self.relative, "warning": self.warning}
        if self.own_noise is None:
            out["own_noise_note"] = NOT_ESTIMABLE
        return out


def _refuse_equal_frames(items: Sequence, what: str, stack: str) -> None:
    """FR-009's duplicate rule on a stack, compared as the float64 values the mean takes (one conversion in memory
    at a time): raises `kdic.io.images.EqualSamplesError` (a ValueError) naming every group of equal frames by index
    (lead ruling 58 1.5 (a))."""
    from kdic.io.equal_samples import refuse_equal_samples  # noqa: PLC0415 (keeps the image readers out of import)
    refuse_equal_samples((_array(f, what) for f in items), context=stack, note=EQUAL_STACK)


def _mean_and_variance(frames: Iterable, what: str, stack: str) -> tuple[np.ndarray, np.ndarray | None, int]:
    items = list(frames)
    if not items:
        raise ValueError(f"{what}: at least one frame is needed")
    total = _array(items[0], what).copy()
    for f in items[1:]:
        a = _array(f, what)
        _same(total, a, what)
        total += a
    _refuse_equal_frames(items, what, stack)
    n = len(items)
    mean = total / n
    if n < 2:
        return mean, None, n
    acc = np.zeros_like(mean)
    for f in items:
        d = _array(f, what) - mean
        acc += d * d
    return mean, acc / (n - 1) / n, n


class NoValidFlatPixel(ValueError):
    """No valid flat pixel is left to normalise the flat: over the whole grey flat (`positions` empty) or at each
    named cell position of a mosaic. The preprocessor refuses it in its all-checks pass (T078)."""

    def __init__(self, positions: Sequence[str] = ()) -> None:
        self.positions = tuple(positions)
        label = {0: "", 1: " at cell position "}.get(len(self.positions), " at cell positions ")
        self.where = label + ", ".join(self.positions)            # "", " at cell position R", " ... R, B"
        super().__init__(f"no valid flat pixel{self.where} is left to normalise the flat")


def _position_mean_map(values: np.ndarray, valid: np.ndarray, cfa: bool) -> tuple[np.ndarray, tuple[float, ...]]:
    """m per pixel (one value, or one per cell position) over the valid pixels, and the means themselves."""
    out = np.empty(values.shape)
    if not cfa:
        sel = values[valid]
        if not sel.size:
            raise NoValidFlatPixel()
        m = float(sel.mean())
        out.fill(m)
        return out, (m,)
    means, empty = [], []
    for name, (r, k) in zip(POSITIONS, _CELL):
        sel = values[r::2, k::2][valid[r::2, k::2]]
        if not sel.size:
            empty.append(name)
            continue
        means.append(float(sel.mean()))
        out[r::2, k::2] = means[-1]
    if empty:
        raise NoValidFlatPixel(empty)
    return out, tuple(means)


def _statistics(values, pixel_variance, n, *, valid, scale, dark) -> tuple[float, float | None, float | None,
                                                                              str | None]:
    v = values[valid] if scale is None else (values / scale)[valid]
    if not v.size:
        raise ValueError("no valid pixel is left to describe the master frame")
    spatial = float(np.std(v))
    if pixel_variance is None:
        return spatial, None, None, None
    var = pixel_variance[valid] if scale is None else (pixel_variance / (scale * scale))[valid]
    own = math.sqrt(float(np.mean(var)))
    pattern = math.sqrt(max(0.0, spatial * spatial - own * own))
    warning = DARK_PATTERN_WARNING if dark and own >= pattern else None
    return spatial, own, pattern, warning


def master_frame(frames: Sequence, *, relative: bool = False, pattern=None, valid=None) -> MasterFrame:
    """The mean of the frames and its noise; `relative` gives the noise as a fraction of the frame's mean (one
    value, or per cell position with a colour-filter `pattern`); a non-relative master is a dark and warns
    when its own noise is not smaller than its pattern (FR-032)."""
    mean, var, n = _mean_and_variance(frames, "master frame", "the master frame's stack")
    ok = np.isfinite(mean) if valid is None else (np.asarray(valid, dtype=bool) & np.isfinite(mean))
    scale = _position_mean_map(mean, ok, _check_pattern(pattern, mean.shape))[0] if relative else None
    spatial, own, pat, warning = _statistics(mean, var, n, valid=ok, scale=scale, dark=not relative)
    return MasterFrame(_frozen(mean), n, spatial, own, pat, relative, warning,
                       None if var is None else _frozen(var))


def flat_gain(flat, flat_dark=None, *, saturated=None, pattern=None) -> tuple[np.ndarray, np.ndarray]:
    """(the normalised gain F̂ / m with NaN at flat-invalid pixels, the flat-invalid mask), F̂ = flat - flat_dark;
    m over the valid pixels of the whole flat, per cell position for a mosaic (`pattern`), else one value."""
    f = _array(flat, "flat")
    fhat = f if flat_dark is None else f - _array(flat_dark, "flat dark")
    _same(f, fhat, "flat dark")
    invalid = ~np.isfinite(fhat) | (fhat <= 0)
    if saturated is not None:
        sat = np.asarray(saturated, dtype=bool)
        _same(fhat, sat, "flat saturation mask")
        invalid |= sat
    m, _ = _position_mean_map(fhat, ~invalid, _check_pattern(pattern, fhat.shape))
    gain = np.full(fhat.shape, np.nan)
    np.divide(fhat, m, out=gain, where=~invalid)
    return _frozen(gain), _frozen(invalid)


def noise_factor_range(gain, invalid) -> tuple[float, float]:
    """The range of m / F̂ = 1 / gain over the valid pixels: the factor flat division puts on each pixel's noise
    (FR-019)."""
    g = np.asarray(gain, dtype=np.float64)[~np.asarray(invalid, dtype=bool)]
    if not g.size:
        raise ValueError("no valid flat pixel")
    factor = 1.0 / g
    return float(factor.min()), float(factor.max())


@dataclass(frozen=True, eq=False)
class MasterFlat:
    """F̂, its normalised gain, the flat-invalid mask, the means m and the noise of F̂ relative to m."""

    fhat: np.ndarray
    gain: np.ndarray
    invalid: np.ndarray
    means: tuple[float, ...]
    cfa: bool
    frames: int
    dark_frames: int
    noise: MasterFrame

    @property
    def invalid_pixels(self) -> int:
        return int(self.invalid.sum())

    @property
    def noise_factor_range(self) -> tuple[float, float]:
        return noise_factor_range(self.gain, self.invalid)

    def to_record(self) -> dict:
        out = self.noise.to_record()
        out.update(frames=self.frames, dark_frames=self.dark_frames, means=list(self.means),
                   positions=list(POSITIONS) if self.cfa else ["all"], invalid_pixels=self.invalid_pixels,
                   noise_factor_range=list(self.noise_factor_range))
        return out


def master_flat(flat_frames: Sequence, dark_frames: Sequence, *, saturated=None, pattern=None) -> MasterFlat:
    """The master flat from the flat frames and their own dark frames (FR-010, FR-032)."""
    fmean, fvar, nf = _mean_and_variance(flat_frames, "flat frames", "the flat frames")
    dmean, dvar, nd = _mean_and_variance(dark_frames, "flat dark frames", "the flat dark frames")
    _same(fmean, dmean, "flat dark frames")
    fhat = fmean - dmean
    gain, invalid = flat_gain(fhat, saturated=saturated, pattern=pattern)
    cfa = _check_pattern(pattern, fhat.shape)
    m, means = _position_mean_map(fhat, ~invalid, cfa)
    var = None if fvar is None or dvar is None else fvar + dvar
    spatial, own, pat, _ = _statistics(fhat, var, nf, valid=~invalid, scale=m, dark=False)
    noise = MasterFrame(_frozen(fhat), nf, spatial, own, pat, True, None, None if var is None else _frozen(var))
    return MasterFlat(noise.mean, gain, invalid, means, cfa, nf, nd, noise)


def correct(values, *, dark=None, gain=None, invalid=None) -> np.ndarray:
    """(values - dark) / gain as a new float64 array, NaN at the flat-invalid pixels (never divided there)."""
    v = _array(values, "image")
    out = v.copy() if dark is None else v - _shaped(dark, v, "master dark")
    if gain is None:
        return out
    g = _shaped(gain, v, "flat gain")
    bad = ~np.isfinite(g) if invalid is None else (np.asarray(invalid, dtype=bool) | ~np.isfinite(g))
    _same(v, bad, "flat-invalid mask")
    result = np.full(v.shape, np.nan)
    np.divide(out, g, out=result, where=~bad)
    return result


def _shaped(a, ref: np.ndarray, what: str) -> np.ndarray:
    b = _array(a, what)
    _same(ref, b, what)
    return b


def full_scale_after_dark(dark_mean, *, full_scale: float | None = None, camera_white=None,
                          pattern=None) -> float:
    """camera white - mean(D̂) per cell position, averaged over the cell (RAW, `camera_white` by position R, G1,
    G2, B), or `full_scale` - mean(D̂) (grey images) (FR-010; contract §4.6)."""
    d = _array(dark_mean, "master dark")
    if _check_pattern(pattern, d.shape):
        if camera_white is None or len(camera_white) != 4:
            raise ValueError("a RAW full scale needs the camera white level of each cell position R, G1, G2, B")
        by_pos = [float(d[r::2, k::2].mean()) for r, k in _CELL]
        return sum(w - b for w, b in zip(camera_white, by_pos)) / 4.0
    if full_scale is None:
        raise ValueError("a grey image's full scale after dark subtraction needs the input's full scale")
    return float(full_scale) - float(d.mean())
