"""Refuse the images held back for scoring K-DIC (lane RAW, D-64d; spec 002 FR-013): refused in the app; only the S10
harness in gate mode runs these images (D-64d, D-74).

Provenance: written from D-64d, D-63b and spec 002 Q3 (specification level); no third-party code.

The held-back images are the files of the test rows of `validation/criteria/split.json` (DIC Challenge 1.0, Star
5 and 6, the open experimental sets and the other test entries). The app ships without the register, so it
carries their sha256 values only, in `heldout_sha256.json` beside this module, made by `kdic.io.heldout_build`
from the register, the dataset SHA256SUMS and split.json (a kdic test checks the file against its sources). The
image-input layer hashes every file's bytes before any decoder runs and refuses a listed file with a plain message
that says why and when it opens. Without a readable list it refuses every image (fail closed).

Gate mode (D-74d; LAB_RELEASE_FULL item 23): only the harness runs the held-back test rows, in a gate campaign; the
GUI and the CLI keep refusing them. The switch is the variable GATE_VAR, which no command, option or window sets:
`tools/campaign_env.py` (profiles s10 and g5) writes a gate campaign file (GATE_SCHEMA: profile, a 32-hex nonce, the
run store `runs_root`) into `<KDIC_RUNS_ROOT>/gate/` and names it to the harness (KDIC_GATE_CAMPAIGN); the harness
executor sets GATE_VAR to that path only for jobs of ledger phase gate, and the K-DIC adapter hands it on to K-DIC.
Here a held-back image opens only when the variable names such a file, the file sits in the gate folder of the run
store KDIC_RUNS_ROOT names and names that store, and kdic is not the frozen installed product. Set but failing any of
these, the switch refuses every image, held back or not (a switch outside a gate campaign is never ignored). When
the campaign's command exits, campaign_env closes the file (`<name>.closed`); a closed file is refused, so the path
a campaign handed out opens nothing once it has ended. A run with it set records the campaign in its
provenance (`environment[GATE_VAR]`: profile, nonce, the file's sha256; kdic.io.provenance). KDIC_MUTANT does not
change gate mode: `teeth --kdic --gate` runs mutants on test rows, and those runs are NON-RECORD anyway.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import sys
from importlib import resources
from pathlib import Path
from typing import Mapping, NamedTuple

SCHEMA = "kdic-heldout/1"
GUARD = "refused in the app; only the S10 harness in gate mode runs these images (D-64d, D-74)"   # ruling 32 (d)
DATA_NAME = "heldout_sha256.json"
GATE_VAR = "KDIC_HELDOUT_GATE"
GATE_SCHEMA = "kdic-gate-campaign/1"
GATE_PROFILES = ("s10", "g5")
GATE_DIR = "gate"
GATE_SUFFIX, CLOSED_SUFFIX = ".json", ".closed"      # campaign_env.write_gate_file, campaign_env.retire_gate_file
RUNS_VAR = "KDIC_RUNS_ROOT"
_NONCE = re.compile(r"[0-9a-f]{32}")


class HeldOutImageError(ValueError):
    """The image is one of those held back for scoring K-DIC (D-64d)."""


class HeldOutGateError(HeldOutImageError):
    """GATE_VAR is set outside a gate campaign; no image is opened while it is (D-74d)."""


class GateCampaign(NamedTuple):
    profile: str
    nonce: str
    sha256: str           # of the gate campaign file's bytes

    def to_dict(self) -> dict:
        return dict(self._asdict())


class HeldOutListError(RuntimeError):
    """The shipped list of held-back images is missing or damaged; no image is opened without it."""


class HeldOutList(NamedTuple):
    files: Mapping[str, tuple[str, ...]]      # sha256 -> register ids
    names: Mapping[str, str]                  # register id -> dataset name
    available_from: str
    decision: str


@functools.cache
def _load() -> HeldOutList:
    try:
        doc = json.loads(resources.files("kdic.io").joinpath(DATA_NAME).read_text(encoding="utf-8"))
        if doc.get("schema") != SCHEMA:
            raise ValueError(f"schema {doc.get('schema')!r}, expected {SCHEMA!r}")
        files: dict[str, list[str]] = {}
        for vd_id, entry in doc["held_out"].items():
            for sha in entry["sha256"]:
                files.setdefault(sha, []).append(vd_id)
        names = {vd_id: entry["name"] for vd_id, entry in doc["held_out"].items()}
        return HeldOutList({k: tuple(v) for k, v in files.items()}, names, doc["available_from"], doc["decision"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise HeldOutListError(f"K-DIC cannot read its list of held-back test images ({DATA_NAME}: {exc}) and opens "
                               "no image without it; please reinstall K-DIC") from exc


def held_out_ids(sha256: str) -> tuple[str, ...]:
    """The register ids whose held-back files have this sha256 (empty when the image is open)."""
    return _load().files.get(sha256.lower(), ())


def _gate(environ: Mapping[str, str]) -> GateCampaign:
    """The gate campaign GATE_VAR names; ValueError saying why it is not one (module docstring)."""
    if getattr(sys, "frozen", False):
        raise ValueError("the installed K-DIC never runs in gate mode")
    if not environ.get(RUNS_VAR, "").strip():
        raise ValueError(f"{RUNS_VAR} is not set, so no campaign run store holds this run")
    path, store = Path(environ[GATE_VAR].strip()), Path(environ[RUNS_VAR].strip()).resolve()
    if path.name.endswith(CLOSED_SUFFIX) or path.with_name(path.name + CLOSED_SUFFIX).exists():
        raise ValueError("its campaign has ended (campaign_env closed its file)")
    if path.suffix != GATE_SUFFIX:
        raise ValueError(f"its file is not a gate campaign file (*{GATE_SUFFIX})")
    try:
        raw = path.read_bytes()
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"its file cannot be read ({type(exc).__name__}: {exc})") from exc
    if not isinstance(doc, dict) or doc.get("schema") != GATE_SCHEMA:
        raise ValueError(f"its file is not a {GATE_SCHEMA} file")
    if doc.get("profile") not in GATE_PROFILES or not _NONCE.fullmatch(str(doc.get("nonce"))):
        raise ValueError(f"its file has profile {doc.get('profile')!r} (one of {GATE_PROFILES}) or a bad nonce")
    if path.resolve().parent != store / GATE_DIR or Path(str(doc.get("runs_root"))).resolve() != store:
        raise ValueError(f"its file is not the one of the run store {RUNS_VAR} names (<run store>/{GATE_DIR}/)")
    return GateCampaign(doc["profile"], doc["nonce"], hashlib.sha256(raw).hexdigest())


def gate_campaign(environ: Mapping[str, str] | None = None) -> GateCampaign | None:
    """None without the switch; the gate campaign it names; HeldOutGateError when it is set outside one."""
    env = os.environ if environ is None else environ
    if not env.get(GATE_VAR, "").strip():
        return None
    try:
        return _gate(env)
    except ValueError as exc:
        raise HeldOutGateError(
            f"{GATE_VAR} is set outside a gate campaign: {exc}. K-DIC opens no image while it is set; only the "
            "verification harness sets it, in a gate campaign (decision D-74d). Unset it.") from exc


def check_sha256(sha256: str, name: str) -> None:
    try:
        gate = gate_campaign()
    except HeldOutGateError as exc:
        raise HeldOutGateError(f"{name}: {exc}") from exc
    ids = held_out_ids(sha256)
    if ids and gate is None:
        held = _load()
        sets = "; ".join(f"{held.names.get(i, i)}, register entry {i}" for i in ids)
        raise HeldOutImageError(
            f"{name}: K-DIC will not analyse this image in this release. It is one of the images held back to "
            f"score K-DIC fairly ({sets}), so that no setting is tuned on them: {held.available_from}. Your own "
            "images, the training project and the development images are open.")


def refuse_heldout(data: bytes, name: str) -> str:
    """The sha256 of the file's bytes, after refusing a held-back image (call before any decoder)."""
    sha = hashlib.sha256(data).hexdigest()
    check_sha256(sha, name)
    return sha
