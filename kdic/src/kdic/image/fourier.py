"""Fourier sub-pixel shift for the ultimate-error copies of a reference image (KR-173; ARCH 3 `image/fourier.py`).

Provenance: written from KR-173 (P15:690-700 as KR-173 quotes it) and the DFT shift theorem; no third-party code.

- Convention: the content moves by +dx (right, +x) and +dy (down, +y): out(x, y) = img(x - dx, y - dy), the
  deformed image of the rigid translation u = dx, v = dy (Lagrangian, ARCH 4.4).
- Symmetric padding. `pad="mirror"` (default) appends the flipped image along each axis: the 2N-periodic
  half-sample symmetric extension (numpy mode "symmetric"), whose periodic continuation is continuous at the
  borders, so the shift adds no wrap-around edge. An int p instead pads p px on every side with numpy mode
  "symmetric" and transforms N + 2p samples per axis.
- The phase ramp exp(-2 pi i (f_x dx + f_y dy)), with numpy.fft frequencies, multiplies the 2-D DFT; the
  inverse is cropped to the image and its real part returned, so an even-length Nyquist term enters as
  cos(pi d) times its value. Integer shifts are exact translations of the symmetric extension; a DCT-II basis
  cosine is shifted exactly.
- The result is unrounded float64 (the 1e-9 GL N-version comparison of ARCH 7.5 uses it); `quantise` rounds
  half to even and clips to the bit depth for an image file.
- `shift_copies` makes the KR-173 set: 0 to 1 px in 0.1 px steps along x or y, optionally with noise drawn
  from a KR-081 variance curve at the shifted grey levels, one child seed per copy (numpy SeedSequence of the
  caller's seed, which the caller derives with `kdic.seeds.derive`, ARCH 9.4 D10).
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

import numpy as np

from kdic.image import frame_cache
from kdic.image.noise_model import VarianceCurve, sample_noise

ULTIMATE_SHIFTS = tuple(k / 10 for k in range(11))     # 0, 0.1, ..., 1.0 px (KR-173)
BITS = (8, 12, 16)                                      # 12-bit stored unscaled in uint16


def _padded(img: np.ndarray, pad) -> tuple[np.ndarray, int]:
    if isinstance(pad, str):
        if pad != "mirror":
            raise ValueError(f"pad must be 'mirror' or an int >= 0, got {pad!r}")
        big = np.concatenate([img, img[::-1]], axis=0)
        return np.concatenate([big, big[:, ::-1]], axis=1), 0
    if isinstance(pad, bool) or not isinstance(pad, int) or pad < 0:
        raise ValueError(f"pad must be 'mirror' or an int >= 0, got {pad!r}")
    return np.pad(img, pad, mode="symmetric"), pad


def _padded_complex(img: np.ndarray, pad) -> tuple[np.ndarray, int]:
    """`_padded` as a complex array (imaginary part 0): the mirror extension is written straight into it, so the
    real copy of twice the frame's size is never made (X6-PERF; on a 2012 x 3012 frame 0.39 GB instead of 0.19 GB
    real + 0.39 GB complex + the transforms' own 0.39 GB each)."""
    if not isinstance(pad, str):
        big, off = _padded(img, pad)
        return big.astype(np.complex128), off
    if pad != "mirror":
        raise ValueError(f"pad must be 'mirror' or an int >= 0, got {pad!r}")
    h, w = img.shape
    out = np.zeros((2 * h, 2 * w), np.complex128)
    out.real[:h, :w] = img
    out.real[h:, :w] = img[::-1]
    out.real[:, w:] = out.real[:, w - 1::-1]
    return out, 0


def _transform(a: np.ndarray, *, inverse: bool) -> None:
    """np.fft.fft2 (or ifft2) of the complex array `a`, in place and on the thread budget (X6-PERF). numpy's fft2 is
    its 1-D transform along the last axis, then along the first, each line on its own; here the lines of each pass
    are shared among the threads in contiguous blocks (`frame_cache.thread_count()`), and each block is transformed
    in place by the same numpy call. A line's numbers do not depend on the block it is in, so the array equals
    np.fft.fft2(a) (np.fft.ifft2(a)) bit for bit at any thread count (KR-044; test_x6_fourier), without the two
    copies of the array that the out-of-place calls made."""
    fn = np.fft.ifft if inverse else np.fft.fft
    for axis in (1, 0):
        n = a.shape[1 - axis]
        workers = max(1, min(frame_cache.thread_count(), n))
        bounds = [n * k // workers for k in range(workers + 1)]

        def block(k, axis=axis, bounds=bounds):
            part = a[bounds[k]:bounds[k + 1]] if axis == 1 else a[:, bounds[k]:bounds[k + 1]]
            fn(part, axis=axis, out=part)
        if workers == 1:
            block(0)
        else:
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(block, range(workers)))


def fourier_shift(image, dx: float, dy: float, *, pad="mirror") -> np.ndarray:
    """The image with its content moved by (dx, dy) px, by the DFT shift theorem on a symmetric extension."""
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2 or img.size == 0:
        raise ValueError(f"the Fourier shift takes a non-empty 2-D grey image, got shape {img.shape}")
    for name, v in (("dx", dx), ("dy", dy)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{name} must be a finite number, got {v!r}")
    spectrum, off = _padded_complex(img, pad)
    _transform(spectrum, inverse=False)
    spectrum *= np.exp(-2j * np.pi * np.fft.fftfreq(spectrum.shape[0]) * float(dy))[:, None]   # separable ramp,
    spectrum *= np.exp(-2j * np.pi * np.fft.fftfreq(spectrum.shape[1]) * float(dx))[None, :]   # applied in place
    _transform(spectrum, inverse=True)
    h, w = img.shape
    return np.ascontiguousarray(spectrum.real[off:off + h, off:off + w])


def quantise(image, bits: int) -> np.ndarray:
    """Round half to even and clip to [0, 2^bits - 1]: uint8 for 8 bit, uint16 for 12 and 16 bit."""
    if bits not in BITS or isinstance(bits, bool):
        raise ValueError(f"bits must be one of {BITS}, got {bits!r}")
    x = np.asarray(image, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("cannot quantise NaN or inf")
    top = 2 ** bits - 1
    return np.clip(np.rint(x), 0, top).astype(np.uint8 if bits == 8 else np.uint16)


def shift_copies(image, *, axis: str = "x", shifts: Sequence[float] = ULTIMATE_SHIFTS,
                 noise: VarianceCurve | None = None, seed: int | None = None,
                 pad="mirror") -> tuple[tuple[float, np.ndarray], ...]:
    """The ultimate-error copies (shift, image) of KR-173, unrounded; noise is optional and needs a seed."""
    if axis not in ("x", "y"):
        raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
    shifts = tuple(float(s) for s in shifts)
    children = None
    if noise is not None:
        if seed is None:
            raise ValueError("noise-matched copies need a seed (kdic.seeds.derive(job_key, routine))")
        children = np.random.SeedSequence(int(seed)).generate_state(len(shifts), dtype=np.uint64)
    out = []
    for k, s in enumerate(shifts):
        copy = fourier_shift(image, s, 0.0, pad=pad) if axis == "x" else fourier_shift(image, 0.0, s, pad=pad)
        if children is not None:
            copy = copy + sample_noise(copy, noise, int(children[k]))
        out.append((s, copy))
    return tuple(out)
