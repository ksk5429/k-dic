# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The verification status the report view shows (spec 002 FR-026 as amended 2026-10-30, D-109b; lead ruling 71 (b),
ruling 78 (i); T073): the citation of the verification record when one exists for this build, otherwise NO_RECORD.

The status is the engine's own: `verify_show` (contract §12) prints the software line, then the build state, which
names a record of this build as "verification record <id> matches this build", followed by the record's citation
lines. A record of another code identity is not this build's record, so it gives NO_RECORD. Lines naming an
import-name problem describe the installation, not the record, and stay in About."""
from __future__ import annotations

import re

NO_RECORD = "no verification record yet: formal verification in progress"
_MATCHED = re.compile(r"verification record \S+ matches this build")
_INSTALL_LINE = "import-name problem:"


def status_from_show(show: str) -> str:
    lines = show.splitlines()[1:]
    if not lines or not _MATCHED.match(lines[0]):
        return NO_RECORD
    return "\n".join(line for line in lines if not line.startswith(_INSTALL_LINE))


def status_text(engine) -> str:
    """The status of the engine's build; may raise the backend's EngineUnavailable."""
    return status_from_show(engine.get("verify_show")())
