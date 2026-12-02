"""Copying a record to a second disk (FR-031) and recovering an interrupted record (FR-029, FR-030), moved from
record.py (KR-155, at most 400 lines per module; a pure move). ``record.copy_record``, ``record.recover_record`` and
``record.RecoverResult`` still name these."""
from __future__ import annotations

import contextlib
import datetime as dt
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from . import clock as ck
from . import winfile
from .record import (INCOMPLETE, LOCK, README, SUMS, RecordInUse, files_present, is_kdic_record, refuse_inside_record,
                     sums_over_present, void_seal_note)
from .refusal import Refusal, refuse

COPY_FIX = ("Choose a folder on the second disk that is outside every record, for example E:\\K-DIC copies; the copy "
            "is made there as a new folder with the record's name.")
COPY_NEXT = "Copy again into that folder; the original record stays as it is."


def copy_record(src: Path | str, dst_root: Path | str):
    """Copy a record to a second disk and check the copy against its own SHA256SUMS (FR-031). A destination that is a
    record or lies inside one, the source included, is refused before anything is written (R-ROOT; AS-03, D-44b)."""
    from .roots import _is_within
    from .verify import verify_record

    src, dst_root = Path(src), Path(dst_root)
    if _is_within(dst_root, src):
        raise refuse("R-ROOT", f"the copy's folder {dst_root} is the record {src.name} or lies inside it; a copy "
                               "into its own record would add files to a write-once record", fix=COPY_FIX,
                     next_step=COPY_NEXT)
    try:
        refuse_inside_record(dst_root, "copy's folder")
    except Refusal as r:
        raise refuse("R-ROOT", r.cause, fix=COPY_FIX, next_step=COPY_NEXT) from None
    dst_root.mkdir(parents=True, exist_ok=True)
    target = dst_root / Path(os.path.abspath(src)).name  # '.' or '..' names the record by its folder (ACQ-SONY-3)
    shutil.copytree(src, target)  # fails if the target exists: a copy never overwrites
    return verify_record(target)


@dataclass(frozen=True)
class RecoverResult:
    path: Path
    state: str  # the verify state after recovery
    wrote: bool
    note: str


def recover_record(folder: Path | str, *, clock: ck.HostClock | None = None) -> RecoverResult:
    """K-DIC opens or closes an interrupted record (FR-029, FR-030): if it has no checksum list, write README (when
    missing), INCOMPLETE.txt and SHA256SUMS over the files present, as new files only; never make it read-only.
    A record that already has its list, a record whose writer is alive, or a folder that is no K-DIC record (CW4:
    another program's write-once record) is left as it is. The order matters (CW1): the lock is checked before the
    list, and a writer removes its lock only after its seal or mark, so a lock found free means the writer is gone or
    its list is already on disk."""
    from . import recordtexts
    from .verify import ONCE_SEALED, once_sealed, verify_record

    p = Path(folder)
    if not is_kdic_record(p):
        return RecoverResult(p, "not_a_record", False, "not a K-DIC record (no K-DIC manifest and no K-DIC run "
                                                       "plan); nothing written")
    if winfile.lock_held(p / LOCK):
        raise RecordInUse(f"{p.name}: its writer is still running (it holds {LOCK}); nothing written")
    if (p / SUMS).is_file():
        return RecoverResult(p, verify_record(p).state, False, "it already has its checksum list; nothing written")
    if not (p / INCOMPLETE).is_file() and once_sealed(p):  # AS-06: its run ended cleanly; it lost its list since
        return RecoverResult(p, verify_record(p).state, False, f"{ONCE_SEALED}; nothing written")
    busy = [rel for rel in files_present(p) if winfile.open_for_writing(p / rel)]
    if busy:
        raise RecordInUse(f"{p.name}: {', '.join(busy)} still open in another program; a run may still be writing")
    present = files_present(p)
    now = (clock or ck.HostClock()).utc_ns()
    when = dt.datetime.fromtimestamp(now / 1e9, dt.timezone.utc).isoformat(timespec="seconds")
    if not (p / README).is_file():
        _write_new(p / README, recordtexts.recovered_readme(p, when))
    if not (p / INCOMPLETE).is_file():
        body = [f"INCOMPLETE: the run did not end (killed, crashed or power cut); recovered on {when} (UTC)", "",
                "This record did not end cleanly and is never sealed.", "Files present at recovery:"]
        _write_new(p / INCOMPLETE, "\n".join(body + [f"  {rel}" for rel in present] + void_seal_note(p)) + "\n")
    _write_new(p / SUMS, sums_over_present(p))
    return RecoverResult(p, verify_record(p).state, True, "checksum list written over the files present")


def _write_new(path: Path, text: str) -> None:
    """A new file, or none: a write that fails after the file was created (a full disk) removes it, so a later
    recovery writes it whole (audit 2, ACQ-SONY-2: an empty SHA256SUMS would read as a finished list)."""
    fh = open(path, "xb")  # a file already there raises here and is never touched
    try:
        with fh:
            fh.write(text.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
    except OSError:
        with contextlib.suppress(OSError):
            os.remove(path)
        raise
