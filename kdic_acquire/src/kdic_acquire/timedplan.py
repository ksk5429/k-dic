"""The rules of a timed (continuous) programme in a run plan (X4-CONT, D-167f): N reference photos at rest, the
operator's Enter as the start mark (pressed together with the testing machine's Start; the operator runs the machine
by hand, K-DIC never drives it), then one photo every ``every_s`` seconds counted from the mark, for a count
(``n_images``) or a duration (``duration_s``).

``every_s`` is start to start on a grid fixed to the mark: photo k is due at mark + k x every_s. It is not
``interval_s``, which is a gap after a photo is saved (the improvised plan of 11 Nov 2026 used a 10 s gap and got
14.5 to 14.9 s between photos, because the camera's cycle of 4.2 to 4.8 s was added to it).

Pure functions on plain values: plan.py imports this module, so it imports nothing of the plan. The run side is
``timed``.
"""
from __future__ import annotations

import math
from typing import Any

KIND = "timed"
OPERATOR = "operator"  # plan.OPERATOR: the timed step's settle, whose answer is the start mark
REFERENCE_LABEL, TIMED_LABEL = "reference", "continuous pull"
NEEDS_EVERY = "duration_s is the length of a timed step, which needs its every_s"
SHAPE = ("a timed programme is exactly two steps: reference photos at rest (no every_s), then the timed step "
         "(every_s, settle 'operator')")
# ACQ-FIX2 2 (W1): the printed timed template carries machine_speed_mm_per_min empty and this one-line hint next to
# it; the plan reader drops the hint, so the template as printed is a plan as it stands.
SPEED_HINT_KEY = "machine_speed_hint"
SPEED_HINT = ("type the speed set on the testing machine in mm/min, for example 2 (the 11 Nov 2026 pulls); left "
              "empty, the record holds no stroke at each photo")


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def count_in(duration_s: float, every_s: float) -> int:
    """The photos planned at 0, every_s, 2 x every_s, ... that are not after ``duration_s`` (its last instant
    included: 30 s at 10 s is 4 photos)."""
    return int(math.floor(duration_s / every_s + 1e-9)) + 1


def _pace_problem(interval_s: Any, settle: Any, every_s: Any) -> str | None:
    if not _number(every_s) or every_s <= 0:
        return f"every_s is the time from one photo to the next in seconds, a positive number; got {every_s!r}"
    if interval_s:
        return ("a timed step is paced by every_s, counted from the start mark; interval_s (a gap after each saved "
                f"photo) must stay 0 in it, got {interval_s!r}")
    if settle != OPERATOR:
        return (f"the start mark of a timed step is the operator's Enter, so its settle is {OPERATOR!r}; got "
                f"{settle!r}")
    return None


def _duration_problem(duration_s: Any) -> str | None:
    if not _number(duration_s) or duration_s < 0:
        return f"duration_s is the length of the timed step in seconds, a number from 0; got {duration_s!r}"
    return None


def step_problem(n_images: Any, interval_s: Any, settle: Any, every_s: Any, duration_s: Any) -> str | None:
    """Why these values cannot be one step, or None. A step of before (no every_s, no duration_s) has none."""
    if every_s is None:
        return None if duration_s is None else NEEDS_EVERY
    problem = _pace_problem(interval_s, settle, every_s)
    if problem or duration_s is None:
        return problem
    if _duration_problem(duration_s):
        return _duration_problem(duration_s)
    if n_images != count_in(duration_s, every_s):
        return (f"duration_s {duration_s:g} s at every_s {every_s:g} s is {count_in(duration_s, every_s)} photos, "
                f"but n_images says {n_images!r}; state one of them, or make them agree")
    return None


def fill(step: dict) -> dict:
    """A step entry of a plan file, with n_images worked out where it states a duration in its place."""
    if "n_images" in step or step.get("duration_s") is None:
        return step
    every = step.get("every_s")
    problem = NEEDS_EVERY if every is None else (
        _pace_problem(step.get("interval_s", 0.0), step.get("settle", 0.0), every)
        or _duration_problem(step["duration_s"]))
    if problem:
        raise ValueError(problem)
    return dict(step, n_images=count_in(step["duration_s"], every))


def programme_problem(kind: str, timed_flags: list[bool]) -> str | None:
    """``timed_flags``: per step, whether it states every_s. Only a timed programme holds a timed step, and it holds
    exactly a reference step and then the timed step."""
    if kind != KIND:
        return ("every_s belongs to a programme of kind 'timed'; this one is "
                f"{kind!r}") if any(timed_flags) else None
    return None if timed_flags == [False, True] else f"{SHAPE}; got {len(timed_flags)} step(s)"


def speed_problem(value: Any, kind: str) -> str | None:
    """Why ``value`` cannot be the plan's machine_speed_mm_per_min, or None."""
    if value is None:
        return None
    if kind != KIND:
        return ("machine_speed_mm_per_min is the operator's statement of the testing machine's speed during a timed "
                f"programme; this programme is {kind!r}")
    if not _number(value) or value <= 0:
        return ("machine_speed_mm_per_min is the speed set on the testing machine in mm/min, a positive number; got "
                f"{value!r}")
    return None


def stroke_per_photo_mm(speed_mm_per_min: float, every_s: float) -> float:
    """The stroke between two photos that the stated speed implies: a derived value, never a measurement."""
    return speed_mm_per_min * every_s / 60.0
