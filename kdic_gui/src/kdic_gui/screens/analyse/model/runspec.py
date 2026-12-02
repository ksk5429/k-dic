# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""What one run sends to the engine (FR-008, FR-021; D-64e; research R3).

The chosen reference is frame 0: the analysis order is `[reference] + the other frames in the member's order`, and
the reference is recorded by name and sha256. The execution profile is always "reference", the only reportable one.
The analysis profile is USER_DEFAULT_PROFILE, robust: the window is a user entry point, whose default is the robust
profile (D-167a; the engine's `kdic.robust.profile.USER_DEFAULT_PROFILE`, which a test holds equal; the window reads
the engine only through `backend`). Static images, ROI, scale, the record's metadata and the labels reach the engine
call: `kdic.check_run` first, then `kdic.run_analysis` (the facade's run-folder API, lead ruling 60 (a)), which
writes them into run_info.json, with the analysis profile. Static images never become the run's noise: they go to
the advisor and to the floor measured after the run (lead ruling 247 (e)4).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

MODES = ("single", "incremental")
USER_DEFAULT_PROFILE = "robust"    # the window's analysis profile: the user entry points' default (D-167a)
EXPORT = ("npz",)                  # the run folder's record; step 6 exports the other formats


def analysis_order(order: Sequence[int], reference: int) -> tuple[int, ...]:
    if reference not in order:
        raise ValueError(f"the reference frame {reference} is not in the series order {list(order)}")
    return (reference, *(i for i in order if i != reference))


@dataclass(frozen=True)
class RunSpec:
    images: tuple[Path, ...]
    image_sha256: tuple[str, ...]
    reference_name: str
    reference_sha256: str
    settings: object
    out: Path | None                   # None until the engine worker names the run's folder (lead ruling 95 (d))
    static_images: tuple[str, ...] = ()
    roi_mask_image: object = None
    labels: tuple[str, ...] = ()
    record: dict | None = None
    confirmed_series: object = None    # the engine's ImageSeries, in this order, when the member confirmed a mix
    roi_mask_array: object = None      # a mask ROI's image as bool, for the window's own preview only (the engine
                                       # reads the file `roi_mask_image`, so that a run can be re-created)

    def check_kwargs(self) -> dict:
        """Keyword arguments of `kdic.check_run` (contract §5): the run's own, so its [] means the run starts. A
        confirmed mix of bit depths goes as the series itself, which carries the confirmation (KR-002; audit GA-1):
        its paths, read again, would be refused as an unconfirmed mix. The analysis profile is the run's
        (USER_DEFAULT_PROFILE), so the check leaves frame 1's seed to the robust run (unit T8-ENTRY, D-167a)."""
        images = self.confirmed_series if self.confirmed_series is not None else [str(p) for p in self.images]
        return {"images": images, "settings": self.settings, "roi_mask_image": self.roi_mask_image, "out": self.out,
                "export": EXPORT, "profile": USER_DEFAULT_PROFILE}

    def run_kwargs(self, engine) -> dict:
        """Keyword arguments of `kdic.run_analysis` (contract §5, T009 (b)): the check's, the reference execution
        profile, the record, labels and interface that run_info.json keeps (they let "Re-create this run" replay it)
        and the analysis profile, the window's default (USER_DEFAULT_PROFILE, the check's own)."""
        return {**self.check_kwargs(), "execution": engine.Execution(profile="reference"), "record": self.record,
                "labels": tuple(self.labels), "interface": "gui"}


@dataclass(frozen=True)
class RunDisplay:
    """What one run's results are drawn over, taken when the run starts (review round 1, RB1): its own reference
    image at native values, that image's full scale, and its own image scale (`ScaleInput`). A later change in the
    session (another folder, another reference, another scale) never moves a finished run onto another image."""
    reference_image: object
    full_scale: int | None
    scale: object
    reference_name: str


def build_spec(engine, frames: Sequence, *, order: Sequence[int], reference: int, mode: str, settings, out,
               roi=None, scale=None, static: Sequence = (), labels: Sequence[str] = (), record: dict | None = None,
               roi_mask_image=None, confirmed_series=None, roi_mask_array=None) -> RunSpec:
    """`confirmed_series`: the engine's ImageSeries of `frames` (file order) when the member confirmed mixed bit
    depths; the spec then holds it in the analysis order."""
    if mode not in MODES:
        raise ValueError(f"reference mode {mode!r} is not in Lab Release 1.0 (single or incremental)")
    if not 0 <= reference < len(frames):
        raise ValueError(f"the reference frame {reference} is outside the series of {len(frames)} images")
    idx = analysis_order(order, reference)
    changes = {"reference": engine.Reference(mode, 0)}
    if roi is not None:
        changes["roi"] = roi
    if scale is not None:
        changes["scale"] = scale
    settings = dataclasses.replace(settings, **changes)
    ref = frames[reference]
    if confirmed_series is not None:
        confirmed_series = dataclasses.replace(confirmed_series,
                                               images=tuple(confirmed_series.images[i] for i in idx))
    return RunSpec(tuple(Path(frames[i].path) for i in idx), tuple(frames[i].sha256 for i in idx), ref.name,
                   ref.sha256, settings, None if out is None else Path(out), tuple(str(s) for s in static),
                   roi_mask_image, tuple(labels),
                   record, confirmed_series, roi_mask_array)
