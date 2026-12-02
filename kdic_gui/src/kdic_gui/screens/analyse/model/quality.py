# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Kept, marked and lost points in words (RQ7b; D-166, D-167: nothing doubtful is shown as good; TRAIN8 unit
T8-FLAGS item 6: the register's two classes).

A point of a frame is KEPT when the engine gives it a value (status converged), MARKED when it is kept and carries
a WARNING mark of the engine's register (`kdic.flag_words`: its value may be off by more than its look suggests),
and LOST when it has no value; the reason of a loss is the engine's status. An INFORMATION bit (how a value was
solved: a second try, an enlarged subset, ...) is named and counted, never counted as a mark. Nothing is judged
here: the counts are read from the engine's `valid`, `status` and `flags` as they are, the class and the words of a
bit are the register's, and a bit the register does not know (a later build's) is shown under its engine name and
counted as a warning mark, so a doubt is never hidden.
"""
from __future__ import annotations

from typing import Callable, Mapping

import numpy as np

from kdic_gui.screens.analyse import backend  # the register through the only door (lead ruling 251 (b)1)

ANY = "any warning mark"
NO_FLAGS = "This result carries no quality flags (the engine gave none), so no kept point can be marked."


def flag_label(name: str) -> str:
    """A bit in the register's words with its engine name: "glare (SATURATED)"; an unknown bit by its name alone."""
    return backend.flag_register().label(name)


def is_warning(name: str) -> bool:
    """True for a warning mark of the register, and for a bit the register does not know (never hidden)."""
    register = backend.flag_register()
    return name not in register.WORDS or name in register.warning_names()


def percent(part: int, whole: int) -> str:
    """A share in percent that never reads "0" or "100" unless it is none or all."""
    if whole <= 0 or part <= 0:
        return "0"
    if part >= whole:
        return "100"
    return f"{min(max(100.0 * part / whole, 0.1), 99.9):.1f}"


def counted(counts: Mapping[str, int]) -> str:
    """"glare (SATURATED) 30; second try (RETRY_USED) 7": the largest first, ties by name."""
    order = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return "; ".join(f"{name} {n}" for name, n in order if n)


class Quality:
    """One run's kept, marked and lost points, per frame and per bit (module docstring)."""

    def __init__(self, result, names: Mapping[int, str] | None, status_text: Callable[[int], str]) -> None:
        self.valid = np.asarray(result.valid, dtype=bool)
        self.status = np.asarray(result.status)
        flags = getattr(result, "flags", None)
        self.has_flags = flags is not None
        self.flags = (np.zeros(self.valid.shape, dtype=np.uint16) if flags is None
                      else np.asarray(flags).astype(np.uint16))
        self._status_text = status_text
        self.names = {int(bit): str(name) for bit, name in (names or {}).items()}
        used = int(np.bitwise_or.reduce(self.flags[self.valid], initial=0)) if self.valid.any() else 0
        for i in range(16):                                 # a bit the engine set but did not name is never hidden
            if used & (1 << i) and (1 << i) not in self.names:
                self.names[1 << i] = f"flag bit {i}"
        self.warning_bits = sum(bit for bit, name in self.names.items() if is_warning(name))

    @property
    def n_frames(self) -> int:
        return int(self.valid.shape[0])

    @property
    def n_points(self) -> int:
        return int(self.valid.shape[1])

    def _bit(self, name: str) -> int:
        return next(bit for bit, n in self.names.items() if n == name)

    def flagged(self, k: int, name: str | None = None) -> np.ndarray:
        """The kept points of frame k that carry `name` (either class), or (None) any warning mark."""
        bits = self.flags[k] & (self.warning_bits if name in (None, ANY) else self._bit(name))
        return self.valid[k] & (bits != 0)

    def present(self) -> list[str]:
        """The bits that some kept point of the run carries, in bit order (both classes)."""
        return [name for bit, name in sorted(self.names.items())
                if bool((self.valid & ((self.flags & bit) != 0)).any())]

    def counts(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per frame: kept without a warning mark, kept with one, lost. The three add up to the points of the run."""
        marked = (self.valid & ((self.flags & self.warning_bits) != 0)).sum(axis=1)
        kept = self.valid.sum(axis=1)
        return kept - marked, marked, self.n_points - kept

    def by_flag(self, k: int | None = None, warning: bool | None = None) -> dict[str, int]:
        """Bit label -> kept points that carry it, of frame k (None: of the whole run); `warning` True: the warning
        marks only, False: the information bits only, None: both."""
        valid, flags = (self.valid, self.flags) if k is None else (self.valid[k], self.flags[k])
        out = {flag_label(name): int((valid & ((flags & bit) != 0)).sum()) for bit, name in self.names.items()
               if warning is None or is_warning(name) == warning}
        return {name: n for name, n in out.items() if n}

    def lost_by_status(self, k: int | None = None) -> dict[str, int]:
        """The reason in the engine's words -> lost points, of frame k (None: of the whole run)."""
        valid, status = (self.valid, self.status) if k is None else (self.valid[k], self.status[k])
        codes, n = np.unique(status[~valid], return_counts=True)
        return {self._status_text(int(c)): int(m) for c, m in zip(codes, n)}

    def point_flags(self, k: int, i: int) -> list[str]:
        """The bit labels of point i in frame k (of a lost point too: they say what was seen there)."""
        value = int(self.flags[k][i])
        return [flag_label(name) for bit, name in sorted(self.names.items()) if value & bit]

    def frame_text(self, k: int, name: str | None = None) -> str:
        """The frame's kept, marked and lost points in one sentence; `name` adds the points of that one bit."""
        clean, marked, lost = (int(a[k]) for a in self.counts())
        kept, n = clean + marked, self.n_points
        text = f"This image: {kept} of {n} points kept ({percent(kept, n)} %)"
        if not self.has_flags:
            text += "; flags: none given by the engine"
        elif marked:
            text += (f", {marked} of them with a warning mark ({percent(marked, kept)} % of the kept: "
                     f"{counted(self.by_flag(k, True))})")
        else:
            text += ", none of them with a warning mark"
        told = self.by_flag(k, False) if self.has_flags else {}
        if told:
            text += f"; information, not a warning: {counted(told)}"
        text += f"; {lost} lost" + (f" ({counted(self.lost_by_status(k))})" if lost else "") + "."
        if name not in (None, ANY) and self.has_flags:
            text += f" Marked now: the {int(self.flagged(k, name).sum())} kept points with {flag_label(name)}."
        return text


def verdict(q: Quality, images: list[str]) -> str:
    """The run in one plain line: how many images carry a field, the share of the kept point results with a warning
    mark and the most frequent one, and the lost share with the most frequent reason. `images`: each frame's name."""
    clean, marked, lost = q.counts()
    kept = clean + marked
    n_f, with_field = q.n_frames, int((kept > 0).sum())
    if with_field == 0:
        return (f"No field: none of the {n_f} images has a kept point; every point is lost "
                f"({counted(q.lost_by_status())}).")
    if with_field == n_f:
        text = f"Field on all {n_f} images" if n_f > 1 else "Field on the 1 image"
    else:
        empty = [images[k] for k in range(n_f) if kept[k] == 0]
        text = f"Field on {with_field} of {n_f} images (none on {', '.join(empty)})"
    total_kept, total_marked, total = int(kept.sum()), int(marked.sum()), n_f * q.n_points
    if not q.has_flags:
        text += "; the engine gave no quality flags"
    elif total_marked:
        top = max(q.by_flag(warning=True).items(), key=lambda kv: (kv[1], kv[0]))
        text += f"; {percent(total_marked, total_kept)} % of the kept points carry a warning mark, most for {top[0]}"
    else:
        text += "; no kept point carries a warning mark"
    total_lost = int(lost.sum())
    if total_lost:
        top = max(q.lost_by_status().items(), key=lambda kv: (kv[1], kv[0]))
        text += f"; {percent(total_lost, total)} % of the points carry no value, most: {top[0]}"
    else:
        text += "; no point is lost"
    return text + "."
