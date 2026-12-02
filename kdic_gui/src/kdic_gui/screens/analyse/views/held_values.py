# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The values a refused save left out of each project's project.json, kept by the project's root (LR1.0 P7; review
rounds 5 W6, 6 W7 and 7 W8, N26).

For each root: the sections that project.json would hold had the save succeeded (name -> section value) and, for the
scale, settings and ROI, the images each was set with. They stay kept when the session's values are replaced by
another project's (an E5 project of the same images, other images in their own project), so that the member's last
value for this project comes back on its restore and goes with its next save that succeeds, and a second project's
refused save does not lose the first's.
"""
from __future__ import annotations

from typing import NamedTuple


class HeldValues:
    def __init__(self) -> None:
        self._entries: tuple = ()               # (project, values, stamps), one per root

    def _others(self, project) -> tuple:
        return tuple(e for e in self._entries if e[0].key != project.key)      # by the root resolved at open

    def entry(self, project) -> tuple[dict, dict]:
        """(values, stamps) kept for this project's root, as copies ({}, {} when none or no project)."""
        for held, values, stamps in self._entries if project is not None else ():
            if held.key == project.key:
                return dict(values), dict(stamps)
        return {}, {}

    def names(self, project) -> tuple:
        return tuple(self.entry(project)[0])

    def set(self, project, values: dict, stamps: dict) -> None:
        """What is kept for this root, replaced (none kept when `values` is empty); `project` is the object the next
        retry writes through (the newest one used for this root)."""
        kept = (project, dict(values), dict(stamps))
        self._entries = self._others(project) + ((kept,) if values else ())

    def drop(self, project) -> None:
        if project is not None:
            self._entries = self._others(project)

    def projects(self) -> tuple:
        return tuple(e[0] for e in self._entries)


class Prepared(NamedTuple):
    """One save of a project's sections: the names, their values and stamps, the sections as written, and the names
    kept from refused saves before it."""
    names: tuple
    values: dict
    stamps: dict
    sections: dict
    pending: tuple
