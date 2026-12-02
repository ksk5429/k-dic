# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Override rules (spec 001 FR-021): only a failed block acceptance check (P10) may be overridden, by an explicit
action, and every image of that block is then labelled "exploratory, unscored". The settings read-back (FR-013), the
per-file check (FR-015), the live-view exclusion (FR-012) and the Training / lab separation (FR-006) never are.
Which checks may be overridden comes from the core's check report (`CheckReport.overridable`). Qt-free."""
from __future__ import annotations

from kdic_gui.acquire.texts import refuse

OVERRIDE_LABEL = "exploratory, unscored"
NEVER_OVERRIDDEN = (("settings read-back", "FR-013"), ("per-file check", "FR-015"),
                    ("live-view exclusion", "FR-012"), ("Training / lab separation", "FR-006"))


def explain(overridable: tuple[str, ...]) -> str:
    never = "; ".join(f"the {name} ({fr})" for name, fr in NEVER_OVERRIDDEN)
    if not overridable:
        head = ("Nothing can be overridden in this build: only a failed block acceptance check (P10) may be, and "
                "the check report lists none.")
    else:
        head = (f"May be overridden by an explicit action: {', '.join(overridable)}. Every image of the block is then "
                f"labelled \"{OVERRIDE_LABEL}\".")
    return f"{head} Never overridden: {never}."


def request_override(check_id: str, overridable: tuple[str, ...], *, confirmed: bool) -> str:
    """The check id to add to the plan's overrides, or a refusal."""
    if check_id not in overridable:
        raise refuse("R-OVERRIDE", f"'{check_id}' is not a failed block acceptance check that may be overridden"
                     + ("" if overridable else " (none may be in this build)"))
    if not confirmed:
        raise refuse("R-OVERRIDE", f"overriding '{check_id}' needs an explicit confirmation",
                     fix=f"Confirm the override; every image of the block is then labelled \"{OVERRIDE_LABEL}\".")
    return check_id
