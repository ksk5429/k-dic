"""The run part of `kdic.sweep`: each member's inputs, the refusals before any run, and the member runs (plan S7b track
R1; KR-131; rule 6).

Provenance: written by the S7b track R1 builder from plans/S7B_TRACKS.md sections 1-3 (track R1, rule 6), with spec
003's contract for PREP's entry points (`specs/003-image-preprocessor/contracts/preprocess_api.md` sections 1-2)
(specification level); no third-party code. A leading underscore, so `commands.discover()` skips it; split from
`commands/sweep.py` for KR-155's 400 lines. Owner: track R1.

A member's inputs (`Plan`): its images (PREP's prepared series under a "preprocess" axis, made once per
configuration before any run), its settings (PREP's `preprocess_settings` of the grid point's), its ROI mask image and
its static images (prepared alike, KR-202). Members with equal `displacement_key` differ only in row A9 and share one
displacement run, which the first of them (its lead) makes. Every run goes through `commands._analyse_run.run` with
the sweep's `core.sweep.SweepCache` as its parts; the floor runs have their own cache, so the sharing log holds the
members' runs only.
"""
from __future__ import annotations

import dataclasses
import importlib
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kdic.commands import analyse as an
from kdic.core import accept, frame_context, pairsolve, reference
from kdic.core import sweep as core_sweep
from kdic.core.fieldtypes import raise_if_cancelled
from kdic.io.images import ImageSeries, LoadedImage, read_series
from kdic.metrology import floors
from kdic.metrology import strain as strain_api
from kdic.settings import AnalysisSettings, QOIProcessing, canonical_json

PREP_MODULE = "kdic.image.preprocess"
PREP_REFUSAL = ("image pre-filter (KR-131, FR-019): the image preprocessor (spec 003, lane PREP: "
                f"{PREP_MODULE}) is not in this build; fix: leave the preprocess axis out, or use a build with the "
                "preprocessor")
FLOOR_NOISE = ("floor noise (lead ruling 129 (b)): {cause}; fix: give floor_noise=None (the static images' own model, "
               "as k-dic noise-floor builds it), an S5 NoiseModel, or one sigma_I in grey levels >= 0")
FLOOR_NOISE_UNUSED = ("floor noise (lead ruling 131 (b) (2)): a floor noise is given but no static images, so there is "
                      "no floor run to use it; fix: give floor_images, or leave floor_noise out")


@dataclass(frozen=True, eq=False)
class Plan:
    """One member's inputs: images, settings, ROI mask image and static images (None: no floor)."""

    images: Any
    settings: AnalysisSettings
    roi: Any
    floor_images: Any


def prep():
    """Lane PREP's module (spec 003), or the refusal of a build without it."""
    try:
        return importlib.import_module(PREP_MODULE)
    except ModuleNotFoundError as exc:
        if exc.name == PREP_MODULE:
            raise ValueError(PREP_REFUSAL) from None
        raise


def _series(images) -> ImageSeries:
    if isinstance(images, ImageSeries):
        return images
    items = tuple(images)
    if all(isinstance(i, (str, Path)) for i in items):
        return read_series(items)
    if all(isinstance(i, LoadedImage) for i in items):
        return ImageSeries(items)
    raise ValueError("image pre-filter (KR-131): PREP prepares image files, LoadedImages or an ImageSeries, not "
                     "arrays; fix: give the image files")


def plans(points, images, floor_images, roi) -> list[Plan]:
    """Each member's inputs, PREP's preparation applied once per configuration, before any run, so that a refused
    configuration refuses the sweep (PREP's `PreprocessRefused` is a ValueError)."""
    if all(p.preprocess is None for p in points):
        return [Plan(images, p.settings, roi, floor_images) for p in points]
    module = prep()
    series = _series(images)
    static = None if floor_images is None else _series(floor_images)
    made: dict = {}
    out = []
    for p in points:
        key = canonical_json(p.preprocess.to_mapping())
        if key not in made:
            prepared = module.preprocess_series(series, p.preprocess, roi_mask_image=roi)
            floor = None if static is None else module.preprocess_series(static, p.preprocess)
            mask = roi if prepared is series or roi is None else getattr(prepared, "roi_mask", roi)
            made[key] = (prepared, floor, mask)
        prepared, floor, mask = made[key]
        out.append(Plan(prepared, module.preprocess_settings(p.settings, prepared), mask, floor))
    return out


def items(images):
    """The image items of a sequence or an ImageSeries."""
    return images.images if isinstance(images, ImageSeries) else images


def strain_refusals(settings: AnalysisSettings) -> tuple[str, ...]:
    """The strain API's own refusal of the member's row-A9 setting (`metrology.strain`'s settings check, the first
    step of `strain_for_result`), in its words; () for a displacement-only member or a method it takes. Asked before
    any run, never from a list of methods, so a method another lane adds needs no edit (lead ruling 51 1.4 (i))."""
    if not settings.qoi.has_strain:
        return ()
    try:
        strain_api._method(settings)
    except ValueError as exc:
        return (str(exc),)
    return ()


def refusals(members: list[Plan], noise, full_scale, out, floor_noise=None) -> list[str]:
    """Every refusal `analyse` makes before its run, per member (and for its static images), in its words, and the
    strain API's refusal of each member's row-A9 setting (`strain_refusals`); a floor noise with no static images is
    refused too (lead ruling 131 (b) (2))."""
    found = list(pairsolve.noise_refusals(noise))
    found += [FLOOR_NOISE.format(cause=w.split("; fix:")[0].removeprefix("noise: "))
              for w in pairsolve.noise_refusals(floor_noise)]
    if floor_noise is not None and all(p.floor_images is None for p in members):
        found.append(FLOOR_NOISE_UNUSED)
    for i, plan in enumerate(members):
        for what, imgs in (("images", plan.images), ("static images", plan.floor_images)):
            if imgs is None:
                continue
            scales: list = []
            words, src = an._refusals(imgs, plan.settings, plan.roi, scales)
            if not words and out is not None and src is not None:
                words = pairsolve.full_scale_refusals(src.names, scales, reference.pair_plan(
                    len(scales), plan.settings.reference), full_scale)
            found += [f"member {i} ({what}): {w}" for w in words]
        found += [f"member {i} (strain): {w}" for w in strain_refusals(plan.settings)]
    if any(p.floor_images is not None and len(tuple(items(p.floor_images))) < 2 for p in members):
        found.append("noise floor (KR-202): a noise floor needs at least two static images: the floor's reference "
                     "and one more; fix: give two or more static images")
    return found


def displacement_key(plan: Plan) -> tuple:
    """Members with equal keys differ only in row A9 and share one displacement run: the same images, ROI mask image
    and static images (the objects), the settings without row A9, and whether the PROVISIONAL k_acc applies (the
    acceptance origin, `core.accept.uses_provisional_k_acc`)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = dataclasses.replace(plan.settings, qoi=QOIProcessing(), provenance_of_choice=())
    return (id(plan.images), id(plan.roi), id(plan.floor_images), plain.to_json(),
            accept.uses_provisional_k_acc(plan.settings))


def leads(members: list[Plan]) -> list[int]:
    """Per member, the member whose run it shares: of the members with its `displacement_key`, the first that keeps
    the WG gradient covariance (S8 A-H1, `core.gradient_cov.keeps`), else the first. The shared run then holds the
    block whenever a member keeps it, and `commands.sweep` drops it for the members that do not (lead ruling 105
    (c)(4)), so each member's result is its single run's."""
    from kdic.core import gradient_cov  # noqa: PLC0415
    groups: dict = {}
    for i, plan in enumerate(members):
        groups.setdefault(displacement_key(plan), []).append(i)
    lead = {}
    for group in groups.values():
        first = next((j for j in group if gradient_cov.keeps(members[j].settings)), group[0])
        lead.update({j: first for j in group})
    return [lead[i] for i in range(len(members))]


@dataclass
class Runs:
    """The member runs: per member its lead (the member whose run it shares), and per lead its result, its floor
    result and its member folder."""

    cache: core_sweep.SweepCache = field(default_factory=core_sweep.SweepCache)
    lead: list = field(default_factory=list)
    results: dict = field(default_factory=dict)
    floors: dict = field(default_factory=dict)
    folders: dict = field(default_factory=dict)

    def served(self) -> dict[int, tuple[int, ...]]:
        """Per lead, the members its run serves."""
        return {lj: tuple(j for j, x in enumerate(self.lead) if x == lj) for lj in set(self.lead)}


def run_members(members: list[Plan], root: Path | None, kw: dict, export, progress, cancel,
                floor_noise=None) -> Runs:
    """Run each lead's displacement (into `root`/mNNN/run) and, with static images, its floor (mNNN/floor); `cancel`
    is checked before each member and inside each run. The floor run takes `kw` with the static images' own noise
    model in place of the members' noise, unless `floor_noise` is given (`floors.floor_noise`, the rule and helper of
    `floors.static_floor`; lead ruling 129 (b)), built once per set of static images."""
    from kdic.commands import _analyse_run  # noqa: PLC0415  (it imports analyse)
    runs, floor_cache, models = Runs(), core_sweep.SweepCache(), {}
    runs.lead = leads(members)
    for i, plan in enumerate(members):
        if runs.lead[i] != i:
            continue
        raise_if_cancelled(cancel)
        folder = None if root is None else root / f"m{i:03d}"
        runs.cache.begin(i)
        runs.results[i] = _analyse_run.run(
            plan.images, plan.settings, roi_mask_image=plan.roi, out=None if folder is None else folder / "run",
            export=export, progress=progress, cancel=cancel,
            context=frame_context.context_for(plan.settings, parts=runs.cache), **kw)
        if plan.floor_images is not None:        # D-64c: the static images with exactly the member's settings
            key = id(plan.floor_images)
            if key not in models:
                models[key] = floors.floor_noise(items(plan.floor_images), floor_noise)
            floor_cache.begin(i)
            runs.floors[i] = _analyse_run.run(
                plan.floor_images, plan.settings, roi_mask_image=plan.roi,
                out=None if folder is None else folder / "floor", cancel=cancel,
                context=frame_context.context_for(plan.settings, parts=floor_cache), **{**kw, "noise": models[key]})
        runs.folders[i] = folder
    return runs
