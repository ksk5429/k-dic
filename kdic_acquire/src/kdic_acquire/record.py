"""The record writer: one dated write-once folder per run (D-44b), every file created exclusively and hashed as it
is written, a start manifest, a listed ``run_end.json``, and then either a seal after a clean end (README and
SHA256SUMS, files read-only), or, for an interrupted run, ``INCOMPLETE.txt`` and then a checksum list over the files
present, never made read-only (FR-029, FR-030 and the lead's ruling of 2026-10-25; the device run-folder rules of
60's interfaces.md 1.1 section 5, implemented with the standard library). ``recover_record`` does the same for a
record whose program was killed or lost power: it is marked incomplete and gets its checksum list, never a seal.
The writer holds the lock file ``.kdic_writing`` open from the folder's creation until its seal or mark is written,
and recovery refuses while it is held (review R2, CW1); the lock is no record content and is never listed."""
from __future__ import annotations

import contextlib
import csv
import datetime as dt
import hashlib
import io
import json
import os
import stat
import threading
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from . import clock as ck
from .plan import session_problem
from .refusal import refuse
from .stream import StreamFile

MANIFEST = "manifest.json"
RUN_END = "run_end.json"
README = "README.md"
SUMS = "SHA256SUMS"
INCOMPLETE = "INCOMPLETE.txt"
SEAL_LIST_NOTE = f"{SUMS} was written by the seal before its read-only step failed"  # verify reads it (AS-09)
PLAN = "plan.json"  # the first file a run writes: a folder holding it is a record, even before its manifest
PART = ".part"
LOCK = ".kdic_writing"  # held open by the record's writer for its whole life; never record content
KDIC_MANIFESTS = ("kdic acquisition_manifest 1", "kdic bringup 1")


class RecordClosed(Exception):
    """The record is sealed or marked incomplete; nothing more is written."""


class SealError(Exception):
    """The record cannot be sealed (a file changed after its write, a missing manifest, an open stream)."""


class RecordInUse(Exception):
    """A file of the record is still open in another program (a run may still be writing it)."""


SESSION_FIX = "Give the session as letters, digits and '-' only, for example s53."
SESSION_NEXT = "Run the command again with that session (--session, or session_token in the plan)."
# AS-02: a record is written once and never gains files (D-44b), so no records folder is a record or lies in one
INSIDE_RECORD_FIX = ("Choose a records folder that is not a record and lies in none: the records root itself (for lab "
                     "hardware this PC's lab records folder, which `kdic-acquire root show` prints) or a plain "
                     "folder, never a dated record folder or a folder inside one; a record is written once and never "
                     "gains files (D-44b).")
ROOT_GONE_FIX = ("Put the folder back, or set this PC's lab records folder again with `kdic-acquire root set <absolute "
                 "folder>` (`kdic-acquire root show` prints the folder in effect).")
ROOT_GONE_NEXT = "Check again; nothing was written in the missing folder."


def folder_name(when: dt.datetime, *, devices: str, purpose: str, session: str) -> str:
    """``YYYY-MM-DD_<device>_<purpose>_<session>_HHMMSS`` (D-44b plus the time, as 53's own records do). A session
    that is not letters, digits and '-' is refused (R-ROOT): it would move the record or misname it (AS-01)."""
    if session_problem(session):
        raise refuse("R-ROOT", session_problem(session), fix=SESSION_FIX, next_step=SESSION_NEXT)
    return f"{when:%Y-%m-%d}_{devices}_{purpose}_{session}_{when:%H%M%S}"


def _is_record(folder: Path) -> bool:
    """A record of any program that seals with SHA256SUMS, or a K-DIC record: its manifest, or one being written or
    cut (its lock, INCOMPLETE.txt or run_end.json). A plan.json alone is not counted: a plan file kept beside the
    records folder is no record, and a K-DIC record holds its lock from before its plan.json is written."""
    if any((folder / n).is_file() for n in (SUMS, LOCK, INCOMPLETE, RUN_END)):
        return True
    m = _load_json(folder / MANIFEST) if (folder / MANIFEST).is_file() else None
    return isinstance(m, dict) and m.get("format") in KDIC_MANIFESTS


def _resolved(path: Path | str) -> Path:
    try:
        return Path(path).resolve()
    except OSError:
        return Path(os.path.abspath(path))


def record_holding(path: Path | str) -> Path | None:
    """The record that ``path`` is or lies inside, or None (AS-02, AS-03). Aliases are seen through (resolve)."""
    p = _resolved(path)
    return next((f for f in (p, *p.parents) if _is_record(f)), None)


def refuse_inside_record(path: Path | str, what: str) -> None:
    """R-ROOT when ``path`` (a records folder, or a copy's destination) is a record or lies inside one."""
    holder = record_holding(path)
    if holder is not None:
        where = "is the record" if holder == _resolved(path) else "lies inside the record"
        raise refuse("R-ROOT", f"the {what} {path} {where} {holder.name}; writing there would add files to a "
                               "write-once record", fix=INSIDE_RECORD_FIX)


def _refuse_name(name: str) -> None:
    """The new folder is one plain name directly under the root (AS-01): never a path, a drive, '.' or '..'."""
    if (not name or name.strip(". ") != name or any(c in name for c in '\\/:*?"<>|')
            or any(ord(c) < 32 for c in name)):
        raise refuse("R-ROOT", f"the record folder name {name!r} is not one plain folder name, so the record would "
                               "not be a new folder directly under the records folder", fix=SESSION_FIX,
                     next_step=SESSION_NEXT)


def csv_line(values: list) -> bytes:
    """One CSV row as UTF-8 bytes, for the record's append-only CSV files."""
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerow(values)
    return out.getvalue().encode("utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def files_present(folder: Path) -> list[str]:
    """The record's files: every file under the folder except the writer's lock."""
    return sorted(rel for rel in (p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
                  if rel != LOCK)


def void_seal_note(folder: Path) -> list[str]:
    """INCOMPLETE.txt lines for a README left by a seal that did not finish (review STOP r1, W1; SC-007): the README
    is write-once and says sealed, so the mark says that line does not hold. Empty when no README claims a seal."""
    try:
        text = (folder / README).read_text(encoding="utf-8")
    except OSError:
        return []
    if not any(line.startswith("- State: **sealed**") for line in text.splitlines()):
        return []
    return ["", f"{README} says 'State: sealed', but its seal did not finish: that line does not hold. This record "
                "is incomplete."]


def sums_over_present(folder: Path) -> str:
    """SHA256SUMS text over every file present except the list itself (FR-029: "over the files actually present")."""
    return "".join(f"{sha256_file(folder / rel)}  {rel}\n" for rel in files_present(folder) if rel != SUMS)


@dataclass(frozen=True)
class Written:
    rel: str
    sha256: str
    size: int
    written: ck.Bracket
    durable: ck.Bracket


@dataclass(frozen=True)
class SealResult:
    path: Path
    n_files: int
    checksums_ok: bool


def _root_gone(root: Path) -> Exception:
    return refuse("R-ROOT", f"the records folder {root} does not exist on this PC any more (it did when it was "
                            "checked); a lab-hardware record never creates its records folder, only its own dated "
                            "folder inside it", fix=ROOT_GONE_FIX, next_step=ROOT_GONE_NEXT)


class RecordWriter:
    def __init__(self, root: Path | str, name: str, *, clock: ck.HostClock, create_root: bool = True) -> None:
        """``create_root``: make a missing records folder (the training folder on first use). A lab-hardware record
        passes False (W-C2 class): its folder is made inside an existing root with a plain mkdir, never with parents,
        so a root removed after its last check, even between this check and that mkdir, stays removed (R-ROOT)."""
        root = Path(root)
        _refuse_name(name)
        refuse_inside_record(root, "records folder")  # every writer, the bring-ups too (AS-02)
        if create_root:
            root.mkdir(parents=True, exist_ok=True)
        elif not root.is_dir():
            raise _root_gone(root)
        self.clock = clock
        for n in range(1, 1000):
            candidate = root / (name if n == 1 else f"{name}-{n}")
            try:
                os.mkdir(candidate)
            except FileExistsError:
                continue
            except (FileNotFoundError, NotADirectoryError):
                if create_root:
                    raise
                raise _root_gone(root) from None
            self.path = candidate
            break
        else:
            raise FileExistsError(f"no free record folder name for {name} under {root}")
        # CW1: held until the seal or the mark is written, so recovery never writes into a live record
        self._lock_fh = open(self.path / LOCK, "xb")
        self._lock_fh.write(f"kdic-acquire record writer, process {os.getpid()}; removed when the record is sealed "
                            "or marked incomplete\n".encode("utf-8"))
        self._lock_fh.flush()
        self._files: dict[str, tuple[str, int]] = {}
        self._open: dict[str, StreamFile] = {}
        self._lock = threading.Lock()
        self.closed = False
        self.list_error: str | None = None  # why an interrupted record's checksum list was left to recovery

    # ---- writing -------------------------------------------------------------------------------------------
    def _target(self, rel: str) -> Path:
        if self.closed:
            raise RecordClosed(f"{self.path.name} is closed; {rel} was not written")
        pure = PurePosixPath(rel.replace("\\", "/"))
        if pure.is_absolute() or ".." in pure.parts or not pure.parts or ":" in rel:
            raise ValueError(f"a record path is relative and stays inside the record: {rel!r}")
        target = self.path.joinpath(*pure.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def _register(self, rel: str, sha: str, size: int, stream: StreamFile | None = None) -> None:
        key = PurePosixPath(rel.replace("\\", "/")).as_posix()
        with self._lock:
            if key in self._files:
                raise FileExistsError(f"{key} was already written in this record")
            self._files[key] = (sha, size)
            if stream is not None:
                self._open.pop(key, None)

    def write_bytes(self, rel: str, data: bytes) -> str:
        target = self._target(rel)
        with open(target, "xb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        sha = hashlib.sha256(data).hexdigest()
        self._register(rel, sha, len(data))
        return sha

    def write_text(self, rel: str, text: str) -> str:
        return self.write_bytes(rel, text.encode("utf-8"))

    def write_json(self, rel: str, obj: Any) -> str:
        return self.write_text(rel, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")

    def write_durable(self, rel: str, data: bytes) -> Written:
        """Write ``<rel>.part``, fsync, then rename: "written" and "durable" are recorded apart (R-H9b)."""
        target = self._target(rel)
        part = target.with_name(target.name + PART)

        def _write() -> None:
            with open(part, "xb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())

        written = ck.bracket(self.clock, _write)
        if target.exists():
            raise FileExistsError(f"{rel} already exists in the record")
        durable = ck.bracket(self.clock, os.rename, part, target)
        sha = hashlib.sha256(data).hexdigest()
        self._register(rel, sha, len(data))
        return Written(PurePosixPath(rel).as_posix(), sha, len(data), written, durable)

    def open_stream(self, rel: str) -> StreamFile:
        target = self._target(rel)
        stream = StreamFile(self, PurePosixPath(rel.replace("\\", "/")).as_posix(), open(target, "xb"))
        with self._lock:
            self._open[stream.rel] = stream
        return stream

    def has(self, rel: str) -> bool:
        with self._lock:
            return PurePosixPath(rel).as_posix() in self._files

    def files(self) -> dict[str, tuple[str, int]]:
        with self._lock:
            return dict(self._files)

    # ---- ending --------------------------------------------------------------------------------------------
    def _read_only(self) -> None:
        for rel in files_present(self.path):
            os.chmod(self.path / rel, stat.S_IREAD)

    def _release(self) -> None:
        """Close and remove the lock once the seal or the mark is on disk. A lock that cannot be removed (another
        program holds it) stays behind; it is no record content, and verify and recovery ignore it."""
        if not self._lock_fh.closed:
            self._lock_fh.close()
        with contextlib.suppress(OSError):
            os.remove(self.path / LOCK)

    def _write_list(self, text: str) -> None:  # SHA256SUMS or none: a cut list is removed for recovery (ACQ-SONY-2)
        try:
            self.write_text(SUMS, text)
        except OSError as exc:
            if not isinstance(exc, FileExistsError):  # a list already there is never touched
                with contextlib.suppress(OSError):
                    os.remove(self.path / SUMS)
            raise

    def seal(self, readme_text: str) -> SealResult:
        """Seal after a clean end: check every file against its write-time hash, write README and SHA256SUMS."""
        if self.closed:
            raise RecordClosed(f"{self.path.name} is already closed")
        with self._lock:
            open_streams = sorted(self._open)
        if open_streams:
            raise SealError(f"open files: {', '.join(open_streams)}")
        missing = [n for n in (MANIFEST, RUN_END) if not self.has(n)]
        if missing:
            raise SealError(f"a sealed record needs {' and '.join(missing)}")
        for rel, (sha, _size) in self.files().items():
            if sha256_file(self.path / rel) != sha:
                raise SealError(f"{rel} changed after it was written; the record is not sealed")
        stray = set(files_present(self.path)) - set(self.files())
        if stray:
            raise SealError(f"files not written by the record writer: {', '.join(sorted(stray))}")
        self.write_text(README, readme_text)
        lines = [f"{sha}  {rel}" for rel, (sha, _s) in sorted(self.files().items())]
        self._write_list("\n".join(lines) + "\n")
        self._read_only()  # AS-09: an OSError here leaves the writer open, so the run's end can mark it incomplete
        self.closed = True
        self._release()
        return SealResult(self.path, len(lines), True)

    def mark_incomplete(self, reason: str, readme_text: str) -> Path:
        """Mark an interrupted run: README, INCOMPLETE.txt with the write-time hashes, then the checksum list over the
        files present. Never read-only: only a clean end seals (FR-029, FR-030)."""
        if self.closed:
            raise RecordClosed(f"{self.path.name} is already closed")
        try:
            with self._lock:
                streams = list(self._open.values())
            for s in streams:  # W2: each is closed though one fails; a failed one reads as not completed below
                with contextlib.suppress(OSError):
                    s.close()
            if not self.has(README):
                self.write_text(README, readme_text)
            listed = self.files()
            stray = sorted(set(files_present(self.path)) - set(listed))
            body = [f"INCOMPLETE: {reason}", "", "This record did not end cleanly and is never sealed.",
                    "Files written so far (sha256 at write time):"]
            body += [f"{sha}  {rel}" for rel, (sha, _s) in sorted(listed.items())]
            body += void_seal_note(self.path)
            if stray:
                body += ["", "Files on disk that were not completed (not durable):"] + [f"  {s}" for s in stray]
            seal_list = self.has(SUMS)  # AS-09: a seal whose read-only step failed wrote its list first
            if seal_list:
                body += ["", f"{SEAL_LIST_NOTE}: it lists every file of this record except this one (write-once: "
                             "it is not written again)."]
            self.write_text(INCOMPLETE, "\n".join(body) + "\n")  # first, so a cut below still reads incomplete
            try:
                if not seal_list:
                    self._write_list(sums_over_present(self.path))
            except OSError as exc:  # a file held by another program: recovery writes the list later (CW1)
                self.list_error = (f"the checksum list was not written ({type(exc).__name__}: {exc}); run "
                                   "'kdic-acquire recover' on this record")
            self.closed = True
        finally:  # whatever was written, the writer is done: recovery may complete the record from here
            self._release()
        return self.path


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def is_kdic_record(folder: Path | str) -> bool:
    """A K-DIC record (CW4): its manifest has a K-DIC format, or, with no readable manifest (a cut before or while
    it was written), its plan.json parses as a K-DIC run plan. Any other folder belongs to someone else."""
    p = Path(folder)
    m = _load_json(p / MANIFEST)
    if m is not None:
        return isinstance(m, dict) and m.get("format") in KDIC_MANIFESTS
    from .plan import RunPlan

    unstated = {"build_label": "", "release_label": ""}  # judged by its form: no labels are read, no child starts
    try:
        RunPlan.from_dict({**unstated, **json.loads((p / PLAN).read_text(encoding="utf-8"))})
    except Exception:  # noqa: BLE001 (any failure to parse means: not a K-DIC plan)
        return False
    return True


def __getattr__(name: str) -> Any:
    """``copy_record``, ``recover_record`` and ``RecoverResult`` live in recovery.py (the 400-line limit); they are
    still found here, where the CLI, the GUI and the tests import them."""
    if name in ("copy_record", "recover_record", "RecoverResult"):
        from . import recovery
        return getattr(recovery, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
