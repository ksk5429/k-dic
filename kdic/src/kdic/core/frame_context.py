"""The frame loop's context: what a run passes into the per-pair and per-frame code (plan S7b section 2, I0 item 4).

Provenance: written by the S7b I0 agent from plans/S7B_TRACKS.md sections 1-2 (rules 1, 5, 6; W-R3-6) and
KDIC_ARCHITECTURE.md 6.2 (specification level); no third-party code. Written complete at I0; no track edits it, and a
field change is the lead's, announced by notes file.

`FrameContext` carries the run's seams: `parts`, the pair-part cache (`PairParts`; `NO_CACHE` makes every part; R1's
`core.sweep.SweepCache` shares parts between sweep members under rule 6's keys); `job_key`, the key of K-DIC's own
seeded routines (None: `kdic.seeds.local_job_key` of the input sha256s and the settings_id, as S7 computes it; lead
ruling 27 (a): K-DIC seeds its own routines from its own key of inputs and settings, never from the harness's job
key); `schedule`, the `core.reference_schedule.FrameSchedule` (None: made from the settings and the image count when
the run is prepared); `averaged`, R2's averaged reference (S7b-2; None in this build, which refuses
`Reference.average_n > 1` before any run); `residual_field`, whether the run folder gets residual_field.npz (KR-217's
optional per-pixel image); `saturation`, per image index the saturation mask that came with the series (PREP's
`PreprocessedSeries.saturation`, D-81b), None for an image without one; and `seed_records`, whether every given seed
position is tried after the frame's seed is chosen and documented in the result's blocks["seeding"]
(`core.seed_positions`; `k-dic analyse --seed-records`; opt-in by lead ruling 155 (d)(1), which names this field);
`profile`, the run's analysis profile ("strict" or "robust"; None: `kdic.robust.profile.DEFAULT_PROFILE`), which
gates D-166e's saturation rule and recovery of lost points (unit FIX-GATE, ruling 240 D1). `commands._analyse_run.run`
sets it from its own `profile` argument and refuses a context that names another, so the run's `profile` stays the
one way to choose; and `never_stop`, the switch of TRAIN8 unit T8-NS (D-167a; the lead's amendment of 11 Nov 2026
20:09, announced in the unit's notes): False is the strict behaviour, exactly as before T8-NS; True, in which an
ambiguous seed search after frame 1 no longer stops the run, FR-020 writes the complete run folder with
refusal.json, and an exception leaves crash.json (`core.run_record.goes_on` reads it; `core.seed_track`). The robust
profile sets it (`kdic.robust.profile.engine_context`, called by `commands._analyse_run.run`; unit MERGE3A), so a
run's profile stays the one way to choose; a context made with never_stop True asks for it as a named option.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping, Protocol, TypeVar, runtime_checkable

import numpy as np

from kdic.robust import profile as robust_profile

if TYPE_CHECKING:
    from kdic.core.reference_schedule import FrameSchedule
    from kdic.settings import AnalysisSettings

T = TypeVar("T")
KINDS = ("image_pair", "noise_tables", "guide")          # the cached parts (plan S7b rule 6)
_HEX64 = re.compile(r"[0-9a-f]{64}")


@runtime_checkable
class PairParts(Protocol):
    """A cache of the parts one pair's solver and guide are made of. `get` returns the part of `kind` (one of KINDS)
    for `inputs`, a mapping of every argument of the cached computation (rule 6), calling `make()` when it holds
    none for them."""

    def get(self, kind: str, inputs: Mapping[str, Any], make: Callable[[], T]) -> T: ...


class _NoCache:
    """The `PairParts` that caches nothing: every `get` calls `make()` (a run outside a sweep)."""

    def get(self, kind: str, inputs: Mapping[str, Any], make: Callable[[], T]) -> T:
        if kind not in KINDS:
            raise ValueError(f"unknown pair part {kind!r}; parts: {KINDS}")
        return make()

    def __repr__(self) -> str:
        return "NO_CACHE"


NO_CACHE = _NoCache()


def _masks(saturation) -> tuple[np.ndarray | None, ...]:
    out = []
    for i, m in enumerate(tuple(saturation)):
        if m is None:
            out.append(None)
            continue
        a = np.array(m, copy=True)
        if a.ndim != 2 or a.dtype != np.bool_:
            raise ValueError(f"saturation mask {i} must be a 2-D bool image or None, got {a.dtype} {a.shape}")
        a.setflags(write=False)
        out.append(a)
    return tuple(out)


@dataclass(frozen=True, eq=False)
class FrameContext:
    """The seams of one run (module docstring); frozen, its masks read-only copies."""

    parts: PairParts = NO_CACHE
    job_key: str | None = None
    schedule: FrameSchedule | None = None
    averaged: Any = None                  # R2's kdic.image.average.AveragedReference (S7b-2); None in this build
    residual_field: bool = False
    saturation: tuple[np.ndarray | None, ...] = ()
    seed_records: bool = False            # the per-position seed tries (lead ruling 155 (d)(1)); off: no try
    profile: str | None = None            # the run's profile (FIX-GATE, ruling 240 D1); None: the one default
    never_stop: bool = False              # T8-NS's switch (D-167a): False as before; the robust profile sets it

    def __post_init__(self) -> None:
        if not isinstance(self.parts, PairParts):
            raise TypeError(f"parts must be a PairParts (a get(kind, inputs, make) cache), got {self.parts!r}")
        if self.job_key is not None and not (isinstance(self.job_key, str) and _HEX64.fullmatch(self.job_key)):
            raise ValueError(f"job_key must be 64 lower-case hex characters or None, got {self.job_key!r}")
        if not isinstance(self.residual_field, bool):
            raise TypeError(f"residual_field must be a bool, got {self.residual_field!r}")
        if not isinstance(self.seed_records, bool):
            raise TypeError(f"seed_records must be a bool, got {self.seed_records!r}")
        if self.profile is not None:
            robust_profile.resolve(self.profile)           # ValueError for a name that is not a profile
        if not isinstance(self.never_stop, bool):
            raise TypeError(f"never_stop must be a bool, got {self.never_stop!r}")
        object.__setattr__(self, "saturation", _masks(self.saturation))

    def saturation_of(self, index: int) -> np.ndarray | None:
        """The series' saturation mask of image `index`, or None (no mask came with that image)."""
        return self.saturation[index] if 0 <= index < len(self.saturation) else None


def loosened(context) -> bool:
    """Whether D-166e's saturation rule and recovery of lost points apply in the run of `context`: its profile is
    the robust one (`FrameContext.profile`, None: the one default; FIX-GATE, ruling 240 D1). A stand-in context
    without the field counts as given no profile."""
    return robust_profile.is_robust(getattr(context, "profile", None))


def context_for(settings: AnalysisSettings, *, job_key=None, residual_field=False, parts=NO_CACHE,
                saturation=()) -> FrameContext:
    """The context of one run of `settings`. The schedule is made when the run is prepared, because it needs the
    image count (`core.reference_schedule.schedule`); the averaged reference is R2's (S7b-2), and this build refuses
    `Reference.average_n > 1` before any run."""
    del settings                          # the schedule and the averaged reference come from it at S7b-2 (track R2)
    return FrameContext(parts=parts, job_key=job_key, residual_field=residual_field, saturation=saturation)
