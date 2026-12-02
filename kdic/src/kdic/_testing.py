"""The `KDIC_MUTANT=<id>` hook for K-DIC-side teeth (ARCH 7.10; plan review N2).

Provenance: written from KDIC_ARCHITECTURE.md 2.1 rule 7 and 7.10 (specification level); no third-party code.

A kernel that implements a mutant asks `mutant_is("T3")`. Any run with the variable set is NON-RECORD
(`kdic.io.provenance.record_status`), so a mutant result can never enter a verification record.
"""
from __future__ import annotations

import os
import re

ENV_VAR = "KDIC_MUTANT"
_ID = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def active_mutant() -> str | None:
    """The mutant id in KDIC_MUTANT, or None when it is unset or blank. A malformed id raises."""
    raw = os.environ.get(ENV_VAR, "").strip()
    if not raw:
        return None
    if not _ID.fullmatch(raw):
        raise ValueError(f"{ENV_VAR}={raw!r} is not a mutant id ([A-Za-z0-9_.-], at most 64 characters)")
    return raw


def mutant_is(mutant_id: str) -> bool:
    return active_mutant() == mutant_id
