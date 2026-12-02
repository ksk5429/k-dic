"""The averaged reference of a static series (KR-052 (a); plan S7b rule 5, section 1 "Averaged reference in the
results file"; GPG2 Tip 5.1).

Provenance: written by the S7b track R2 builder from plans/S7B_TRACKS.md sections 1-3 (rule 5, Track R2) and
KDIC_REQUIREMENTS.md KR-052 (specification level); no third-party code.

Rule 5: images[0:N] are the N static frames (N = `Reference.average_n`), averaged in float64 in index order; the
result frames are images[N:]; frame 0 of the convention is the averaged image. The reference noise model is the
source model with var_ref / N (`averaged_noise`), and the noise block says so. The averaged image's sha256 (the
`AveragedReference.sha256` key) hashes N, the N source sha256s and the averaged bytes, so the guide key, which hashes
the pair's image sha256s, covers N and the N sources. `average_n = 1` is the single reference: the frame loop does not
average then, so that run equals the single-reference run bit for bit (PLAN:572). With N > 1 the run folder gets
reference_average.tif (float64; its sha256 is the results file's image_sha256[0]) with its record
reference_average.json (kdic-reference-average/1: N, the N source
paths and sha256s, the noise note, `release_identity()`), written by `write_reference`.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kdic.image import noise_model as nm
from kdic.io.images import FrameInfo, ImageSeries, LoadedImage

NAME = "reference_average.tif"
RECORD = "reference_average.json"
RECORD_SCHEMA = "kdic-reference-average/1"
KEY_SCHEMA = "kdic-averaged-reference-key/1"
RULE = "averaged reference (KR-052, GPG row A3)"


@dataclass(frozen=True, eq=False)
class AveragedReference:
    """The average of N static frames. image: (H, W) float64, read-only; n: N; sha256s: the N source sha256s in index
    order; full_scale: the sources' common full scale (None for float arrays without one); noise_note: the sentence
    the noise block and the record print; names, paths: the sources' names and full paths (None: an array);
    saturation: the union of the sources' saturated pixels (the given masks and each frame's pixels at its full
    scale; D-81b), or None; source0: the first source frame (float64), whose noise model is the source model when
    the run is given none."""

    image: np.ndarray
    n: int
    sha256s: tuple[str, ...]
    full_scale: float | None
    noise_note: str
    names: tuple[str, ...] = ()
    paths: tuple[str | None, ...] = ()
    saturation: np.ndarray | None = field(default=None, repr=False)
    source0: np.ndarray | None = field(default=None, repr=False)

    @property
    def sha256(self) -> str:
        """The key of the averaged image: sha256 over N, the N source sha256s and the averaged bytes (rule 5)."""
        a = np.ascontiguousarray(self.image)
        payload = {"schema": KEY_SCHEMA, "n": self.n, "sources": list(self.sha256s),
                   "image": hashlib.sha256(f"{a.dtype.str}|{a.shape}|".encode("ascii") + a.tobytes()).hexdigest()}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()

    def encoded(self) -> bytes:
        """reference_average.tif's bytes: the float64 image as an uncompressed TIFF with no software or date tag, so
        the bytes, and `file_sha256`, are a function of the image alone."""
        import io  # noqa: PLC0415
        import tifffile  # noqa: PLC0415  (only an averaged reference needs it)
        buf = io.BytesIO()
        tifffile.imwrite(buf, np.ascontiguousarray(self.image, dtype=np.float64), photometric="minisblack",
                         metadata=None, software=False)
        return buf.getvalue()

    @property
    def file_sha256(self) -> str:
        """The sha256 of reference_average.tif (the results file's image_sha256[0], KR-116's index key)."""
        return hashlib.sha256(self.encoded()).hexdigest()

    def loaded(self) -> LoadedImage:
        """The averaged image as the run's frame 0: a LoadedImage named reference_average.tif whose sha256 is the
        key above and whose full scale is the sources'."""
        h, w = self.image.shape
        info = FrameInfo(path=NAME, name=NAME, sha256=self.sha256, format="average", reader="kdic.image.average",
                         compression="none", photometric="minisblack", shape=(int(h), int(w)), samples_per_pixel=1,
                         dtype="float64", bits_per_sample=64, value_bits=0, value_min=float(np.min(self.image)),
                         value_max=float(np.max(self.image)), full_scale=self.full_scale, n_pages=1, page=0,
                         colormap_sha256=None, colormap_identity_grey=None, conversions=())
        return LoadedImage(data=self.image, native=self.image, info=info)

    def record(self, release: dict) -> dict:
        """reference_average.json (kdic-reference-average/1; lead ruling 46 (b))."""
        return {"schema": RECORD_SCHEMA, "n": self.n,
                "sources": [{"path": p if p is not None else n, "sha256": s}
                            for n, p, s in zip(self.names, self.paths, self.sha256s)],
                "noise_note": self.noise_note, "release": release}


def _items(images) -> tuple:
    if isinstance(images, (str, Path, np.ndarray)):
        raise TypeError("images must be a sequence of images (paths, LoadedImages or arrays) or an ImageSeries")
    return tuple(images.images if isinstance(images, ImageSeries) else images)


def _data(obj) -> tuple[np.ndarray, float | None]:
    from kdic.core.fieldtypes import read_input  # noqa: PLC0415  (core imports image modules)
    img = read_input(obj) if isinstance(obj, (str, Path)) else obj
    if isinstance(img, LoadedImage):
        return np.asarray(img.data, dtype=np.float64), img.info.full_scale
    arr = np.asarray(img)
    if arr.ndim != 2:
        raise TypeError(f"an image must be a path, a LoadedImage or a 2-D array, got shape {arr.shape}")
    return arr.astype(np.float64), None


def average_reference(images, n: int, *, full_scale=None, saturation=()) -> AveragedReference:
    """The average of the first `n` of `images` (paths, LoadedImages, 2-D arrays or an ImageSeries), in float64 in
    index order (KR-052 (a); rule 5). full_scale: the sources' full scale when they carry none (float arrays);
    saturation: per source image the given saturated-pixel mask or None (the series' masks, D-81b). Raises
    ValueError, with rule, cause and fix, for n < 1, fewer than n images, sources of different sizes or different
    full scales."""
    from kdic.core.field import inputs  # noqa: PLC0415  (the field driver imports this module)
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"{RULE}: N = {n!r} is not a count of static frames; fix: give an integer N >= 1")
    items = _items(images)
    n = int(n)
    if len(items) < n:
        raise ValueError(f"{RULE}: {n} static frames are averaged, but {len(items)} image(s) were given; fix: give "
                         f"at least {n} static frames first, or a smaller N")
    src = inputs(items[:n])
    acc, scales, sat = None, [], None
    masks = tuple(saturation) + (None,) * max(0, n - len(tuple(saturation)))
    for i, obj in enumerate(items[:n]):
        data, fs = _data(obj)
        if acc is None:
            acc, source0 = np.zeros(data.shape, dtype=np.float64), data
        elif data.shape != acc.shape:
            raise ValueError(f"{RULE}: static frame {i} ({src.names[i]}) is {data.shape[1]} x {data.shape[0]} px, "
                             f"frame 0 {acc.shape[1]} x {acc.shape[0]} px; fix: average frames of one size")
        acc += data
        scales.append(fs)
        top = full_scale if full_scale is not None else fs
        here = None if top is None else data >= top
        if getattr(obj, "saturated", None) is not None:
            here = np.asarray(obj.saturated, bool) if here is None else here | np.asarray(obj.saturated, bool)
        if masks[i] is not None:
            here = np.asarray(masks[i], bool) if here is None else here | np.asarray(masks[i], bool)
        if here is not None and here.any():
            sat = here.copy() if sat is None else sat | here
    if len(set(scales)) > 1:
        raise ValueError(f"{RULE}: the static frames carry different full scales {sorted(set(map(str, scales)))}; "
                         "fix: average frames of one bit depth")
    fs = full_scale if full_scale is not None else scales[0]
    image = acc / n
    image.setflags(write=False)
    source0.setflags(write=False)
    if sat is not None:
        sat.setflags(write=False)
    note = (f"reference averaged over {n} static frames in float64 (KR-052): the reference noise model is the source "
            f"model with var_ref / {n} (plan S7b rule 5)")
    return AveragedReference(image, n, src.sha256, None if fs is None else float(fs), note, src.names, src.paths,
                             sat, source0)


def _scaled(curve: nm.VarianceCurve, n: int) -> nm.VarianceCurve:
    return dataclasses.replace(curve, variance=tuple(v / n for v in curve.variance), slope=curve.slope / n,
                               intercept=curve.intercept / n, method=f"{curve.method}, averaged over {n} frames (/ N)")


def averaged_noise(noise_model: nm.NoiseModel, n: int) -> nm.NoiseModel:
    """The noise model of a pair whose reference is the average of n frames of `noise_model`'s reference: the
    reference curve divided by n (var_ref / N; rule 5), the current curve and the autocorrelation unchanged, with
    the note naming it. n = 1 returns the model unchanged."""
    if n == 1:
        return noise_model
    note = f"reference averaged over {n} static frames: var_ref / {n} (KR-052, plan S7b rule 5)"
    return dataclasses.replace(noise_model, reference=_scaled(noise_model.reference, n),
                               notes=tuple(noise_model.notes) + (note,))


def pair_noise(noise, averaged: AveragedReference, current) -> nm.NoiseModel | None:
    """The noise argument of a pair whose reference is `averaged`: the given model (or one sigma_I) with var_ref / N;
    with no noise given, the single-image model of the first source frame and the current image (S6's estimate,
    lower confidence) with var_ref / N; None when that estimate fails (the pair then estimates from its own two
    images, S6's rule)."""
    if isinstance(noise, nm.NoiseModel):
        return averaged_noise(noise, averaged.n)
    if noise is not None:
        return averaged_noise(nm.build_noise_model(sigma=float(noise)), averaged.n)
    cur = np.asarray(current.data if isinstance(current, LoadedImage) else current, dtype=np.float64)
    try:
        model = nm.build_noise_model(reference_image=averaged.source0, current_image=cur)
    except ValueError:
        return None
    return averaged_noise(model, averaged.n)


def write_reference(store, averaged: AveragedReference) -> dict:
    """Write reference_average.tif (float64) and reference_average.json (its record) into the run folder `store`;
    returns {file name: sha256} of the two files (the caller lists them in provenance and the manifest)."""
    from kdic.io.runstore import sha256_file  # noqa: PLC0415
    from kdic.release import release_identity  # noqa: PLC0415
    root = Path(store.root)
    (root / NAME).write_bytes(averaged.encoded())
    store.write_json(RECORD, averaged.record(release_identity()))
    return {name: sha256_file(root / name) for name in (NAME, RECORD)}
