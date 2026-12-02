"""The Lab Release label and identity that the main window, every report and every export carry (D-63a, D-65b,
D-74c, D-81f; spec 002 FR-002, FR-024, FR-026; KR-201 (b)).

Provenance: written by the S7 interface builder (step I0) from DECISIONS.md D-63a and D-65b and spec 002 FR-002 and
FR-026; plan S9 part R (R3, R3b) generates the label and the status from record.json (D-74c, D-81f). No third-party
code. Owner: plan S7 track C (lead ruling 3 of plans/S7_LAB_TRACKS.md), S9 once S7 has landed it; the GUI and
ENG-3 import it and never retype the texts.

`LABEL` and `VERIFICATION_STATUS` are module attributes computed on access (`__getattr__`), so
`from kdic.release import LABEL` keeps working. Without a record nothing is hashed; with one, the code identity
is compared with the record's. The package version is `kdic.__version__` (one source); D-65b sets it to 0.1.0.devN,
a development build before the verified 0.1.0, while users see RELEASE_NAME, and plan S10 task 7 sets 0.1.0 at the
candidate. `is_lab_version` is the one rule every version test reads (lead ruling 78 (c)); kdic_gui, kdic_acquire's
defaults and the installer read the label and the name from here.
"""
from __future__ import annotations

import re

RELEASE_NAME = "K-DIC Lab Release 1.0"
DEV_LABEL = "Lab Release: formal verification in progress"                                  # D-65b
VERIFIED_LABEL = "K-DIC Lab Release 1.0: verified in {kvr_id} (run k-dic verify show for its scope)"   # D-81f
NO_RECORD_STATUS = ("unverified version: no verification record (development build); formal verification in "
                    "progress")                                                               # D-81f, KR-201 (b)
_LAB_VERSION = re.compile(r"0\.1\.0(\.dev(0|[1-9][0-9]*))?")   # lead ruling 78 (c): 0.1.0 or 0.1.0.devN


def is_lab_version(version: str) -> bool:
    """True for 0.1.0.devN (D-65b), N a non-negative integer, or for the S10 candidate's 0.1.0 (plan S10 task 7; lead
    ruling 78 (c)); no local part, no other pre-release."""
    return _LAB_VERSION.fullmatch(version) is not None


def _state() -> tuple[str, dict | None]:
    from kdic.verification import load_record, record_state  # noqa: PLC0415
    record = load_record()
    return record_state(record), record


def label() -> str:
    """The release label generated from record.json (D-74c, D-81f): the verified label for a matching record, else
    the D-65b label."""
    state, record = _state()
    return VERIFIED_LABEL.format(kvr_id=record["kvr_id"]) if state == "matched" else DEV_LABEL


def verification_status() -> str:
    """The verification status text (FR-026; KR-201 (b)): "unverified version" for no record and a mismatch."""
    from kdic.verification import IDENTITY_MISMATCH, UNVERIFIED  # noqa: PLC0415
    state, record = _state()
    if state == "matched":
        return f"verified in {record['kvr_id']} (SHA256SUMS sha256 {record.get('sha256sums_sha256')})"
    if state == "mismatch":
        return f"{UNVERIFIED}: {IDENTITY_MISMATCH}; formal verification in progress"
    return NO_RECORD_STATUS


def run_label(scope_state) -> str:
    """The label line of one run (R3, R5): the label and the run's scope state (D-81f); without a matching record,
    the label and the status."""
    if scope_state.state in ("inside", "outside"):
        return f"{label()}; {scope_state.text}"
    return f"{label()}; {verification_status()}"


def output_label(scope_state) -> str:
    """The label line of a run's outputs (unit SCOPE-LINE): `run_label` of a run inside or outside the verified scope;
    without a matching record the build's label alone."""
    return run_label(scope_state) if scope_state.state in ("inside", "outside") else label()


def output_scope(scope_state) -> dict | None:
    """The result contract's `meta.scope` block of a run's scope state; None without a matching record (no output then
    states a scope)."""
    if scope_state.state not in ("inside", "outside"):
        return None
    return {"state": scope_state.state, "text": scope_state.text, "kvr_id": scope_state.kvr_id,
            "reasons": list(scope_state.reasons), "limitations": list(scope_state.limitations)}


def release_identity() -> dict[str, str]:
    """{name, label, version, code_identity, verification}: what every export and report states (FR-024, FR-026)."""
    from kdic import __version__  # noqa: PLC0415  (kdic/__init__ imports the settings; keep this module light)
    from kdic.identity import code_identity  # noqa: PLC0415
    return {"name": RELEASE_NAME, "label": label(), "version": __version__, "code_identity": code_identity(),
            "verification": verification_status()}


def __getattr__(name: str) -> str:
    if name == "LABEL":
        return label()
    if name == "VERIFICATION_STATUS":
        return verification_status()
    raise AttributeError(f"module 'kdic.release' has no attribute {name!r}")
