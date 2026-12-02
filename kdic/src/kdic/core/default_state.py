"""The two states of a default-rule file (S6's k_acc, the automatic update's k_upd): PROVISIONAL or FROZEN.

Provenance: written by unit FRZ-KACC-C from its brief (sections 0 and 4, the lead's rulings on the frozen file's form);
no third-party code. It imports nothing from kdic.

A PROVISIONAL file is theory only (today's package data). A FROZEN file is named by the frozen set it belongs to: it
carries exactly the block FROZEN_AS and otherwise the keys of the PROVISIONAL file. `check` gives a file's state or
refuses it in the words the readers gave before ("... file in state PROVISIONAL", then the reason); `is_default` is
the one predicate every place that follows the default rule (the settings echo, the scope guard) reads.
"""
from __future__ import annotations

from types import MappingProxyType

PROVISIONAL = "PROVISIONAL"
FROZEN = "FROZEN"
STATES = (PROVISIONAL, FROZEN)
FROZEN_RECORD = "validation/criteria/frozen/defaults_v0.1.json"
FROZEN_AS = MappingProxyType({"set": "defaults_v0.1", "record": FROZEN_RECORD})     # the exact block (read-only)


def is_default(state) -> bool:
    """True for the state of a default rule: PROVISIONAL or FROZEN (exact words; any other value is not one)."""
    return isinstance(state, str) and state in STATES


def check(doc, path, schema: str) -> str:
    """The state of the default-rule document `doc` read from `path`, or a ValueError naming the file and the reason:
    the schema must be `schema`, the state PROVISIONAL or FROZEN, a FROZEN file must carry exactly FROZEN_AS, and a
    PROVISIONAL file no frozen_as block."""
    state = doc.get("state")
    if doc.get("schema") != schema:
        reason = f"schema {doc.get('schema')!r}"
    elif not is_default(state):
        reason = f"state {state!r}"
    elif state == FROZEN and doc.get("frozen_as") != FROZEN_AS:
        reason = f"a FROZEN file names its set as frozen_as = {dict(FROZEN_AS)}, got {doc.get('frozen_as')!r}"
    elif state == PROVISIONAL and "frozen_as" in doc:
        reason = "a PROVISIONAL file carries no frozen_as block"
    else:
        return state
    raise ValueError(f"{path} is not a {schema} file in state PROVISIONAL or FROZEN ({reason})")
