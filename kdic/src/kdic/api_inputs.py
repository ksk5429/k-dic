"""The input half of the `kdic.api` facade the GUI imports (spec 002 plan, lead ruling 1; contracts/kdic_engine_api.md
2, 3, 6, 11): `open_series`, `preview_points`, `advisor_noise` with `StrainSpec`, `release_info`, `STATUS_NAMES` and
the public exception `RefusedError` (`Cancelled` and `FieldProgress` are S7's command names, `commands/analyse.API`).

Provenance: written by the lane API builder from spec 002 FR-002, FR-003, FR-007, FR-009, FR-011, FR-013, FR-014 and
FR-017 and the contract (specification level), over S5's image readers, lane RAW's reader and held-back guard, S7's
`core/grid.py` and S5's advisor; no third-party code. Nothing here computes a number the engine already computes.
`check_run`'s noise and full-scale rules call the engine's own checks (`solve_points._noise`, `screen._full_scale`).
"""
from __future__ import annotations

import functools
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kdic.api_refusals import Refusal, SeriesRefused, make, refusal_from_engine
from kdic.commands import analyse as an
from kdic.commands.report import RefusedError  # noqa: F401  (public through kdic.api)
from kdic.commands.solve_points import _image, _noise
from kdic.core import field, grid, reference, screen
from kdic.core.fieldtypes import UnreadableImageError
from kdic.core.subset import SubsetGeometry
from kdic.image.noise_model import pair_sigma
from kdic.io.heldout import HeldOutListError
from kdic.io.images import FrameInfo, ImageSeries, LoadedImage, read_image
from kdic.metrology.advisor import StrainSpec, sigma_d_from_image  # noqa: F401  (StrainSpec public)
from kdic.status import Status

BUILD_RECORD = "kdic_build.json"          # packaging/build_release.py writes it into the frozen bundle
STATUS_NAMES: dict[int, str] = {
    int(Status.CONVERGED): "converged", int(Status.MAX_ITER): "too many iterations",
    int(Status.DIVERGED): "diverged", int(Status.FLAT): "flat subset (no texture)",
    int(Status.SINGULAR): "singular system", int(Status.DEGENERATE): "degenerate subset",
    int(Status.OUT_OF_BOUNDS): "subset outside the image", int(Status.REJECTED_NOISE): "rejected by noise test",
    int(Status.DISCONTINUITY): "discontinuity", int(Status.NAN_INPUT): "NaN in the image",
    int(Status.NOT_REACHED): "not reached by propagation", int(Status.MASKED): "masked",
}
_LOSSY_MAGIC = ((b"\xff\xd8\xff", "JPEG"), (b"\x00\x00\x00\x0cjP  ", "JPEG 2000"), (b"\xffO\xffQ", "JPEG 2000"),
                (b"\xff\x0a", "JPEG XL"), (b"\x00\x00\x00\x0cJXL ", "JPEG XL"))
_LOSSY_TIFF = ("jpeg", "webp", "lerc", "lossy")


# ------------------------------------------------------------------ open_series (contract 3)
@dataclass(frozen=True)
class FrameView:
    """What the series table shows of one frame, as the reader read it (native values, FR-007)."""

    name: str
    path: str
    sha256: str
    format: str
    compression: str
    samples_per_pixel: int
    shape: tuple[int, int]
    dtype: str
    bits_per_sample: int
    value_bits: int
    full_scale: float | None
    conversions: tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class SeriesInfo:
    series: ImageSeries                     # what kdic.analyse and kdic.run_analysis accept
    frames: tuple[FrameView, ...]
    mixed_depth_confirmed: bool


def _view(info: FrameInfo) -> FrameView:
    return FrameView(info.name, info.path, info.sha256, info.format, info.compression, info.samples_per_pixel,
                     tuple(info.shape), info.dtype, info.bits_per_sample, info.value_bits, info.full_scale,
                     tuple(op.describe() for op in info.conversions))


def _lossy(path: Path, info: FrameInfo | None) -> str | None:
    """The lossy coding of the file, by its magic bytes or its TIFF compression; None when lossless."""
    with open(path, "rb") as f:
        head = f.read(16)
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "WebP"
    found = next((kind for magic, kind in _LOSSY_MAGIC if head.startswith(magic)), None)
    if found is None and info is not None and any(t in info.compression for t in _LOSSY_TIFF):
        found = f"TIFF with {info.compression} compression"
    return found


def _read(p: Path) -> tuple[LoadedImage | None, Refusal | None]:
    if not p.is_file():
        return None, make("image file", f"{p.name} does not exist ({p})", subject=p.name)
    try:
        kind = _lossy(p, None)
        if kind is not None:
            return None, make("lossy compression", f"{p.name} is {kind}-compressed", subject=p.name)
        img = read_image(p, colour="luma")
    except HeldOutListError as exc:
        return None, refusal_from_engine(str(exc), subject=p.name)
    except ValueError as exc:                  # K-DIC's own refusals pass; a decoder's ValueError is unreadable
        why = exc if type(exc).__module__.startswith("kdic.") else UnreadableImageError(p, exc)
        return None, refusal_from_engine(str(why), subject=p.name)
    except Exception as exc:  # noqa: BLE001  the decoders raise many types on damaged files (S7 CW-5, read_input)
        return None, refusal_from_engine(str(UnreadableImageError(p, exc)), subject=p.name)
    if img.info.samples_per_pixel > 1:
        return None, make("colour", f"{p.name} has {img.info.samples_per_pixel} samples per pixel "
                                    f"({img.info.photometric})", subject=p.name)
    kind = _lossy(p, img.info)
    if kind is not None:
        return None, make("lossy compression", f"{p.name} is a {kind}", subject=p.name)
    return img, None


def _series_refusals(images: list[LoadedImage], allow_mixed_depth: bool) -> list[Refusal]:
    out, ref = [], images[0].info
    for img in images[1:]:
        info = img.info
        if info.shape != ref.shape:
            out.append(make("image size", f"{info.name} is {info.shape[0]} x {info.shape[1]} px (rows x columns), "
                                          f"the reference {ref.name} is {ref.shape[0]} x {ref.shape[1]} px",
                            subject=info.name))
        elif info.depth != ref.depth and not allow_mixed_depth:
            out.append(make("bit depth", f"{info.name} is {info.depth}, the reference {ref.name} is {ref.depth}",
                            subject=info.name))
    return out


def listed_twice(path: Path, same_bytes_as: str | None = None, sha256: str = "") -> Refusal:
    """The listed-twice refusal (FR-009, KR-116; decision 4): `path` given again, or with `same_bytes_as` a copy of
    that file. One sentence for `open_series` and `check_run`."""
    if same_bytes_as is None:
        return make("listed twice", f"{path.name} is listed twice ({path})", subject=path.name)
    return make("listed twice", f"{path.name} has the same bytes as {same_bytes_as} (sha256 {sha256[:12]})",
                subject=path.name)


# ------------------------------------------------------------------ the run's noise and full scale (R2-W1)
def argument_refusals(noise, full_scale) -> list[Refusal]:
    """`check_run`'s rules for the run's noise and given full scale, by the engine's own checks (they cannot drift):
    noise is None, a NoiseModel or an int or float sigma_I, finite and >= 0 (`solve_points._noise`); a given
    full_scale is a finite number > 0 (`core/screen._full_scale`)."""
    found = []
    if noise is not None:
        try:
            _noise(noise, None, None)
        except (TypeError, ValueError) as exc:
            found.append(make("noise", str(exc), subject="noise"))
    if full_scale is not None:
        try:
            screen._full_scale((), full_scale)
        except (TypeError, ValueError):
            found.append(make("full scale", f"full_scale is {full_scale!r}, not a finite number of grey levels > 0",
                              subject="full_scale"))
    return found


def full_scale_refusals(images, settings) -> list[Refusal]:
    """Without a given full_scale: every pair of the run's plan has one, as `PairSolver.build` finds it (the
    reference's integer full scale, else both images arrays of one integer dtype; `core/screen._full_scale`). Call it
    on images `check_analysis` passed: it reads each pair's reference, and the current when the reference has none."""
    src = field.inputs(images)
    load = functools.lru_cache(maxsize=2)(lambda i: _image(src.items[i], src.names[i]))
    names, why = [], ""
    for k, r in reference.pair_plan(len(src.items), settings.reference):
        ref, _, _, ref_fs = load(r)
        if ref_fs is None:
            try:
                screen._full_scale((ref, load(k)[0]), None)
            except ValueError as exc:
                names, why = names + [src.names[r]], str(exc)
    names = list(dict.fromkeys(names))
    if not names:
        return []
    listing = ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
    return [make("full scale", f"no integer full scale for the pairs with reference {listing}; {why}",
                 subject=names[0] if len(names) == 1 else None)]


def open_series(paths, *, allow_mixed_depth: bool = False, crop=None) -> SeriesInfo:
    """The series in the given order (frame 0 = the reference, D-64e) at native values, or `SeriesRefused` naming
    each refused file and its rule (FR-009, FR-011, FR-013): a missing or unreadable file, colour, lossy coding, a
    file listed twice (same path or same sha256), a held-back test image, an ARW without the RAW reader, images of
    different sizes, mixed bit depths unless `allow_mixed_depth`. `crop` is refused until the engine takes one."""
    if crop is not None:
        raise SeriesRefused([make("crop", f"a crop {tuple(crop)} was asked for; kdic.analyse takes no crop in Lab "
                                          "Release 1.0")])
    paths = [Path(p) for p in paths]
    if not paths:
        raise SeriesRefused([make("images", "no image was given")])
    refusals, images, seen_path, seen_sha = [], [], {}, {}
    for p in paths:
        key = os.path.normcase(str(p.resolve()))
        if key in seen_path:
            refusals.append(listed_twice(p))
            continue
        seen_path[key] = p
        img, refusal = _read(p)
        if img is not None and img.info.sha256 in seen_sha:
            refusal = listed_twice(p, seen_sha[img.info.sha256], img.info.sha256)
        if img is not None:
            seen_sha.setdefault(img.info.sha256, p.name)
        if refusal is not None:
            refusals.append(refusal)
        else:
            images.append(img)
    if images:
        refusals += _series_refusals(images, allow_mixed_depth)
    if refusals:
        raise SeriesRefused(refusals)
    mixed = len({img.info.depth for img in images}) > 1
    series = ImageSeries(tuple(images), mixed_depth_confirmed=bool(mixed and allow_mixed_depth))
    return SeriesInfo(series, tuple(_view(img.info) for img in images), series.mixed_depth_confirmed)


# ------------------------------------------------------------------ preview_points (contract 6)
@dataclass(frozen=True, eq=False)
class PointsPreview:
    xs: np.ndarray
    ys: np.ndarray
    n_points: int
    largest_subset: int
    refusal: Refusal | None


def preview_points(shape, settings, *, roi_mask_image=None) -> PointsPreview:
    """The points where results can exist for the settings' ROI, subset and points (S7 track A's
    `grid.requested_points`), or none with the engine's refusal, which states the largest subset (FR-014)."""
    shape = (int(shape[0]), int(shape[1]))
    scope = reference.scope_refusals(settings)
    texts = an._roi_refusals(settings, shape, roi_mask_image, scope)    # the sentences of kdic.check_analysis
    texts += [t for t in scope if t.startswith("points (GPG row A7)")]
    try:
        roi = grid.roi_mask_for(settings, shape, roi_mask_image)
        largest = grid.largest_subset(shape, roi)
    except ValueError:
        roi, largest = None, 0
    empty = np.zeros(0)
    if texts:
        return PointsPreview(empty, empty.copy(), 0, int(largest), refusal_from_engine(texts[0]))
    xs, ys, _, _ = grid.requested_points(settings.points, shape, roi, SubsetGeometry.from_settings(settings.subset))
    return PointsPreview(xs, ys, int(xs.size), int(largest), None)


# ------------------------------------------------------------------ advisor_noise (contract 2)
@dataclass(frozen=True)
class AdvisorNoise:
    sigma_i_gl: float
    grad_rms_gl_per_px: float
    sigma_d_px: float
    n_pixels: int
    method: str
    sources: tuple[str, ...]


def _finite_ring(a, b, inside: np.ndarray) -> None:
    """Refuse NaN or inf in the pixels numpy.gradient reads beside the ROI: its neighbour along each axis (lead ruling
    87 (b)). pair_sigma has refused them inside the ROI; here a NaN would drop an axis from min() or give a NaN g."""
    ring = inside.copy()
    ring[1:] |= inside[:-1]
    ring[:-1] |= inside[1:]
    ring[:, 1:] |= inside[:, :-1]
    ring[:, :-1] |= inside[:, 1:]
    ring &= ~inside
    for img in (a, b):
        bad = int(np.count_nonzero(~np.isfinite(img.data[ring])))
        if bad:
            raise ValueError(f"{img.info.name} holds {bad} NaN or inf pixel(s) in the one-pixel ring around the ROI, "
                             "which the gradient reads; the advisor needs finite static frames there (give static "
                             "frames without NaN there, or an ROI at least one pixel away from them)")


def advisor_noise(static_a, static_b, *, roi_mask=None) -> AdvisorNoise:
    """The advisor's noise input from two static images of one scene (FR-017): sigma_I of the pair (S5's
    `pair_sigma`), the rms grey-level gradient of the pair mean on the ROI (numpy.gradient, the smaller of the two
    axes) and sigma_d = sqrt(2) sigma_I / g (S5's `sigma_d_from_image`)."""
    a, b = read_image(static_a), read_image(static_b)
    if a.data.shape != b.data.shape:
        raise ValueError(f"the static images differ in size ({a.info.name} {a.data.shape}, {b.info.name} "
                         f"{b.data.shape}); use two images of one size")
    mask = None if roi_mask is None else np.asarray(roi_mask, dtype=bool)
    est = pair_sigma(a, b, mask)            # the images, so that a refusal names the file (AUD2 IMG-2)
    inside = np.ones(a.data.shape, bool) if mask is None else mask
    _finite_ring(a, b, inside)
    gy, gx = np.gradient((a.data + b.data) / 2)
    g = min(float(np.sqrt(np.mean(gx[inside] ** 2))), float(np.sqrt(np.mean(gy[inside] ** 2))))
    method = (f"{est.method} over {est.pixel_set} pixels; gradient: numpy.gradient of the pair mean, rms per axis, "
              "the smaller axis; sigma_d = sqrt(2) sigma_I / g (KR-083)")
    return AdvisorNoise(est.sigma, g, sigma_d_from_image(est.sigma, g), est.n_pixels, method,
                        tuple(f"{i.info.name} (sha256 {i.info.sha256})" for i in (a, b)))


# ------------------------------------------------------------------ release_info (contract 11)
@dataclass(frozen=True)
class ReleaseInfo:
    label: str
    name: str
    version: str
    code_identity: str
    released_identity: str | None
    identity_matches: bool
    a7ii_raw_input: bool


def _released_identity() -> str | None:
    base = getattr(sys, "_MEIPASS", None)
    if not getattr(sys, "frozen", False) or base is None:
        return None
    path = Path(base) / BUILD_RECORD
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("kdic_identity")


def _raw_reader() -> bool:
    try:
        import rawpy  # noqa: F401, PLC0415  (optional extra, KR-151)
    except ImportError:
        return False
    return True


def release_info() -> ReleaseInfo:
    """The label, name, version and code identity of this build (S7's `kdic/release.py`), the identity the frozen
    build recorded (None from a source tree), whether they match (FR-003) and whether the ARW reader is in (FR-011)."""
    from kdic.release import release_identity  # noqa: PLC0415
    ident = release_identity()
    released = _released_identity()
    return ReleaseInfo(ident["label"], ident["name"], ident["version"], ident["code_identity"], released,
                       released is not None and released == ident["code_identity"], _raw_reader())
