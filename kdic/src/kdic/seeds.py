"""Seeds of every stochastic routine (ARCH 9.4 D10; plan conventions; plan review W8).

Provenance: written from the plan's formula, seed = int(sha256(job_key + routine_name)[:16], 16);
no third-party code. `seeding_key`: plan S7b track R1, from lead rulings 27 (a) and 44 (f) (specification level).

The seeding routines (`SEEDING_ROUTINES`: the ORB/AKAZE fallback's RANSAC draws, `core.seed`) take their seed from
`seeding_key`, the hash of the input images and the seeding settings: K-DIC's own key of inputs and settings, free of
the execution settings (threads, chunk, ISA, profile) and of the requested points and step (ruling 27 (a)), so runs and
sweep members that differ only there draw the same numbers and build the same guide under one guide key (KR-131).
"""
from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from kdic.settings import AnalysisSettings

SEEDING_KEY_SCHEMA = "kdic-seeding-key/1"
SEEDING_ROUTINES = ("seed_features",)          # the routines seeded from `seeding_key` (core.seed.FEATURE_ROUTINE)


def derive(key: str, routine: str) -> int:
    """seed = int(sha256(key + routine)[:16], 16): an unsigned 64-bit integer (hex digest, first 16 digits)."""
    for name, value in (("key", key), ("routine", routine)):
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a str, got {type(value).__name__}")
        if not value:
            raise ValueError(f"{name} must not be empty")
    return int(hashlib.sha256((key + routine).encode("utf-8")).hexdigest()[:16], 16)


def local_job_key(image_sha256: Sequence[str], settings_id: str) -> str:
    """The job key outside the harness: sha256 of the input hashes (in order) and the settings id."""
    payload = json.dumps({"inputs": list(image_sha256), "settings_id": settings_id},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def seeding_key(image_sha256: Sequence[str], settings: AnalysisSettings) -> str:
    """The key of the seeding routines: sha256 of the input hashes (in order) and the seeding settings
    (`settings.to_dict()["seeding"]`), nothing else of the settings and nothing of the execution. `Seeding.rescue`
    (unit T8-SEED) is left out: it acts only after the ordinary search has failed, so that search draws the same
    numbers with it and without it."""
    seeding = {k: v for k, v in settings.to_dict()["seeding"].items() if k != "rescue"}
    payload = json.dumps({"schema": SEEDING_KEY_SCHEMA, "inputs": list(image_sha256),
                          "seeding": seeding}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()
