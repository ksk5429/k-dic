# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The Acquire screens' record calls on kdic_acquire (spec 001 FR-029 to FR-032): a record's status, its recovery
checksum list and the checked copy to a second disk. `KdicAcquireBackend` (adapter.py) calls them; they live here for
KR-155's 400 lines per module.

"Is a record" is the acquisition core's own rule (`record.record_holding`, `record.is_kdic_record`), never
verify_record's looser test (audit 2, GACQ-2, GACQ-3); the core's refusals and file errors come back as the port's
refusals in words, never out of the port (GACQ-1, GACQ-4). Qt-free."""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path

from kdic_acquire import record, verify
from kdic_acquire.refusal import Refusal as CoreRefusal

from kdic_gui.acquire import port
from kdic_gui.acquire.texts import refuse
from kdic_gui.acquire_core import convert


def status(path: Path) -> port.RecordStatus:
    """verify_record's status, for a folder the acquisition core counts as a K-DIC record (a record the core would
    hold, with a K-DIC manifest or run plan). Any other folder is no record here, whatever verify_record calls it: a
    working folder holding a plan.json, or another program's run folder, is never shown as an incomplete record nor
    given recovery files (audit GACQ-3, GACQ-5)."""
    p = Path(path)
    found = convert.record_status(verify.verify_record(p))
    if found.state == "not_a_record" or kdic_record(p):
        return found
    return dataclasses.replace(found, state="not_a_record", problems=(
        f"{p.name} is not a K-DIC record by the acquisition core's rule (a K-DIC manifest, or the lock, "
        "INCOMPLETE.txt, run_end.json or SHA256SUMS of a K-DIC run; a plan.json alone is no record); nothing "
        "was written into it",))


def recover(path: Path) -> port.Recovery:
    try:
        result = record.recover_record(Path(path))
    except record.RecordInUse as exc:
        raise refuse("R-BUSY", str(exc), fix="Wait until the run that writes this record ends (or press Stop), "
                                             "then open the record again.") from None
    except CoreRefusal as r:
        raise convert.refused(r) from None
    except OSError as exc:              # a record on a share or a medium this user cannot write (audit GACQ-4)
        raise refuse("R-RECOVER", f"K-DIC could not write the recovery checksum list into {Path(path).name}: "
                                  f"{exc}") from None
    return convert.recovery(result)


def copy(raw: Path | None, path: Path, target_root: Path) -> port.CopyResult:
    """The checked copy (FR-031), refused before any file is written when the target is inside the record (it
    would change the sealed record, audit GA-02) or inside any other record (review round 1 R1-2), or, for a
    Training (simulated) record, under raw_data (`raw`: this PC's, None with no lab records folder set, D-105b;
    FR-006, audit GA-03)."""
    src, target = Path(path), Path(target_root)
    if inside(target, src):
        raise refuse("R-COPY", f"the folder chosen ({target}) is inside the record {src.name} itself; a copy "
                               "there would change the sealed record")
    around = record_around(target)
    if around is not None:
        raise refuse("R-COPY", f"the folder chosen ({target}) is inside the record {around.name} ({around}); a "
                               "copy there would change that record")
    if raw is not None and inside(target, raw):
        manifest = verify.verify_record(src).manifest
        origin = manifest.get("data_origin") if isinstance(manifest, dict) else None
        if origin != "physical":
            what = ("a Training record (simulated data)" if origin == "simulated"
                    else f"a record whose data origin is {origin or 'not stated'}")
            raise refuse("R-COPY", f"{src.name} is {what}, and the folder chosen ({target}) is under this PC's "
                                   f"lab records folder ({raw}), which holds physical records only")
    try:                                # the core's own refusals in words, never out of the port (audit GACQ-1)
        copied = record.copy_record(src, target)
    except CoreRefusal as r:
        raise convert.refused(r) from None
    return convert.copy_result(src, copied)


def record_around(target: Path) -> Path | None:
    """The record that `target` is or lies inside, by the acquisition core's own rule (`record.record_holding`, the
    rule its copy applies; audit GACQ-2): a plan.json alone, or another program's manifest.json, is no record."""
    return record.record_holding(Path(target).resolve())


def kdic_record(path: Path) -> bool:
    """`path` is itself a record by the core's rule, and a K-DIC one (the core's recovery writes into no other)."""
    p = Path(path).resolve()
    return record.record_holding(p) == p and record.is_kdic_record(p)


def inside(path: Path, folder: Path) -> bool:
    """`path` is `folder` or below it (resolved, case-insensitive as Windows paths are)."""
    p, f = (Path(os.path.normcase(Path(x).resolve())) for x in (path, folder))
    return p == f or f in p.parents
