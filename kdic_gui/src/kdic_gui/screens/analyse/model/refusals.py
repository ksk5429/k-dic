# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""How a refusal is shown (FR-018): the rule, the cause, the fix and the next step, in words, never by colour alone.

A structured engine refusal (`kdic.Refusal(rule, cause, fix, next_step, subject)`, lead ruling 2) and the GUI's own
refusals show all four parts; refusals that differ only in the file they name are shown once, with their count. A plain engine string is shown whole under "Refused by the engine", and the GUI adds no
fix text of its own (contracts/kdic_engine_api.md §4).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from kdic_gui.screens.analyse.backend import EngineUnavailable

PARTS = ("rule", "cause", "fix", "next_step")
HELD_FIX = ("Close the program that holds the file (a sync client, a backup or a virus scanner), or make the project "
            "folder writable.")     # a project file that could not be written (W4, N13, N19)


@dataclass(frozen=True)
class ShownRefusal:
    rule: str | None = None
    cause: str | None = None
    fix: str | None = None
    next_step: str | None = None
    subject: str | None = None
    whole: str | None = None          # a plain engine string, shown as it came

    @property
    def structured(self) -> bool:
        return self.whole is None

    def text(self) -> str:
        if not self.structured:
            return f"Refused by the engine: {self.whole}"
        head = "Refused" + (f" ({self.subject})" if self.subject else "")
        return (f"{head}.\nRule: {self.rule}\nCause: {self.cause}\nFix: {self.fix}\nNext step: {self.next_step}")


def own(rule: str, cause: str, fix: str, next_step: str, subject: str | None = None) -> ShownRefusal:
    """A refusal written by the GUI itself; every part must be given in words."""
    for name, value in zip(PARTS, (rule, cause, fix, next_step)):
        if not str(value).strip():
            raise ValueError(f"a refusal needs its {name} in words")
    return ShownRefusal(rule, cause, fix, next_step, subject)


def os_error(exc: BaseException) -> str:
    """An error in words: an OSError's message and the files it names as the member reads a path (str() of an
    OSError shows them in Python's quoted form, with doubled backslashes; review round 5 N20)."""
    if not isinstance(exc, OSError) or not exc.strerror or not exc.filename:
        return str(exc)
    files = f"{exc.filename} -> {exc.filename2}" if exc.filename2 else f"{exc.filename}"
    return f"{exc.strerror} ({files})"


def not_written(exc: OSError, rule: str, next_step: str, subject: str | None = None) -> ShownRefusal:
    """A project file (project.json, journal.jsonl) that could not be written: the OSError names the file (review
    rounds 3 W4 and 4 N13); the open is refused and what was open before stays."""
    return own(rule, f"K-DIC could not write to the project: {os_error(exc)}.", HELD_FIX,
               f"{next_step}; what was open before stays as it was.", subject)


def not_read(exc: OSError, what: str, subject: str | None = None) -> ShownRefusal:
    """Files of the images (a folder's listing; a record's manifest, SHA256SUMS or image list) that could not be read:
    said as a read, never as a write of the project (review round 4 N14); nothing is opened. A file or folder that is
    not there has its own fix (N20)."""
    if isinstance(exc, FileNotFoundError):
        fix = ("Choose it again where it is now: it may have been moved or renamed, or its drive is not connected "
               "(for a record with a file missing, open an intact copy, for example in raw_data).")
    else:
        fix = ("Make the folder readable for your user (its permissions, or a sync client that keeps the files online "
               "only), or open a copy you can read (for a record, an intact copy, for example in raw_data).")
    return own("images open only when K-DIC can read their files (a folder's listing; a record's manifest, SHA256SUMS "
               "and images)", f"K-DIC could not read {what}: {os_error(exc)}.", fix,
               "Open the images again; what was open before stays as it was.", subject)


def from_engine(item) -> ShownRefusal:
    if all(hasattr(item, p) for p in PARTS):
        return ShownRefusal(*(str(getattr(item, p)) for p in PARTS), getattr(item, "subject", None))
    return ShownRefusal(whole=str(item))


def unavailable(exc: EngineUnavailable) -> ShownRefusal:
    return own("every step of the analysis runs in the K-DIC engine of this build",
               f"{exc} ({exc.name} comes with lane {exc.lane}).",
               "Use a build in which this part of the engine has landed.",
               "Tell the lead which step you need; the other steps stay usable.", exc.name)


def from_exception(exc: BaseException) -> list[ShownRefusal]:
    if isinstance(exc, EngineUnavailable):
        return [unavailable(exc)]
    items = getattr(exc, "refusals", None)
    if items:
        return [from_engine(r) for r in items]
    refusal = getattr(exc, "refusal", None)
    if isinstance(refusal, ShownRefusal):
        return [refusal]
    return [from_engine(str(exc) or type(exc).__name__)]


def _named(cause: str, subject: str | None, by: str) -> str:
    """The cause with the file it names (as a whole name, not inside a word) replaced by `by`."""
    if not subject:
        return cause
    return re.sub(rf"(?<![\w.]){re.escape(subject)}(?![\w.])", lambda _m: by, cause)


def _same_key(r: ShownRefusal) -> tuple:
    """Refusals that differ only in the file they name (its name also in the cause) share this key."""
    if not r.structured:
        return ("whole", r.whole)
    return (r.rule, _named(r.cause, r.subject, "\0"), r.fix, r.next_step, r.subject is not None)


def _listing(names: list[str]) -> str:
    return ", ".join(names) if len(names) <= 6 else f"{', '.join(names[:3])} ... {', '.join(names[-2:])}"


def _group_text(group: list[ShownRefusal]) -> str:
    first, n = group[0], len(group)
    if n == 1:
        return first.text()
    if not first.structured or first.subject is None:
        return f"{first.text()}\n(The same refusal {n} times.)"
    cause = _named(first.cause, first.subject, "each file")
    return (f"Refused, {n} files the same way ({_listing([r.subject for r in group])}).\nRule: {first.rule}\n"
            f"Cause: {cause}\nFix: {first.fix}\nNext step: {first.next_step}")


def render(refusals) -> str:
    """Every refusal, numbered, each in words; identical refusals (one rule, cause, fix and next step for several
    files) once, with their count and the files (lead ruling 61 (b))."""
    groups: dict[tuple, list[ShownRefusal]] = {}
    for r in refusals:
        groups.setdefault(_same_key(r), []).append(r)
    return "\n\n".join(f"{i}. {_group_text(g)}" for i, g in enumerate(groups.values(), 1))
