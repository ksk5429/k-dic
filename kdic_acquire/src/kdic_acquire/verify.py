"""Verify a record: sealed, incomplete, damaged, or not a record. An unclean end never reads as sealed (SC-007),
and one changed byte anywhere is found (SC-008). Sealed means: SHA256SUMS matches every file, run_end says clean,
no INCOMPLETE.txt, and every file is read-only. An interrupted record carries INCOMPLETE.txt and, once closed or
recovered, its checksum list (FR-029, FR-030); it reads incomplete, or damaged when a listed file changed."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from . import winfile
from .recordtexts import NOT_CALIBRATED  # noqa: F401  (public: D-74a's label for kdic_gui's record view)
from .record import (INCOMPLETE, KDIC_MANIFESTS, LOCK, MANIFEST, PART, PLAN, README, RUN_END, SEAL_LIST_NOTE, SUMS,
                     files_present, sha256_file)
from .tiehealth import tie_file_missing  # noqa: F401  (public: a DAQ record's missing tie file, for kdic_gui's view)

BRINGUP_FORMAT = KDIC_MANIFESTS[1]  # "kdic bringup 1": SA2, settings list, card check and the NI bring-ups


@dataclass
class VerifyReport:
    path: Path
    state: str  # sealed | incomplete | damaged | not_a_record
    problems: list[str] = field(default_factory=list)
    n_files: int = 0
    manifest: dict | None = None
    run_end: dict | None = None

    @property
    def checksums_ok(self) -> bool:
        return self.state == "sealed"

    def images(self) -> dict:
        """Counts of images received from the camera, safely saved, and lost (spec story 2, scenario 4)."""
        rows = (self.run_end or {}).get("images", [])
        return {"received": sum(1 for r in rows if r.get("transferred")),
                "saved": sum(1 for r in rows if r.get("status") == "saved"),
                "lost": sum(1 for r in rows if r.get("status") == "lost"),
                "rejected": sum(1 for r in rows if r.get("status") == "rejected")}

    @property
    def end_reason(self) -> str | None:
        """run_end's end reason ("programme completed", "stopped by the operator", or why it was interrupted)."""
        return (self.run_end or {}).get("end_reason")

    @property
    def steps_not_taken(self) -> list[dict]:
        """The planned steps not taken (a Stop after a full step, D-68a); empty for records written before D-68."""
        return list((self.run_end or {}).get("steps_not_taken", []))

    def to_dict(self) -> dict:
        return {"path": str(self.path), "state": self.state, "problems": list(self.problems),
                "n_files": self.n_files, "checksums_ok": self.checksums_ok, "images": self.images(),
                "end_reason": self.end_reason, "steps_not_taken": self.steps_not_taken,
                "data_origin": (self.manifest or {}).get("data_origin"),
                "build_label": ((self.manifest or {}).get("producer") or {}).get("build", {}).get("label")}


def _load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _parse_sums(text: str) -> tuple[dict[str, str], list[str]]:
    listed, bad = {}, []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        sha, sep, rel = line.partition("  ")
        if not sep or len(sha) != 64:
            bad.append(f"SHA256SUMS line {n} is not '<sha256>  <path>'")
            continue
        listed[rel] = sha
    return listed, bad


def _sums_problems(p: Path) -> tuple[list[str], dict[str, str]]:
    """Compare SHA256SUMS with the files on disk: missing, unlisted and changed files."""
    listed, problems = _parse_sums((p / SUMS).read_text(encoding="utf-8"))
    on_disk = set(files_present(p)) - {SUMS}  # the writer's lock is no record content (CW1)
    for rel in sorted(set(listed) - on_disk):
        problems.append(f"{rel}: listed in {SUMS} but missing")
    for rel in sorted(on_disk - set(listed)):
        problems.append(f"{rel}: on disk but not listed in {SUMS}")
    for rel in sorted(set(listed) & on_disk):
        if sha256_file(p / rel) != listed[rel]:
            problems.append(f"{rel}: sha256 differs from {SUMS} (the file changed)")
    return problems, listed


def once_sealed(p: Path) -> bool:
    """A record whose seal finished, whatever it lost since (AS-06): README says sealed, run_end says clean and any
    file is read-only. The seal makes files read-only only after SHA256SUMS is durable, so a seal cut before its
    list leaves every file writable; a tool that changed a file left that one writable (review r1, W1). A bring-up
    record's README has no 'State:' line: its README present stands for it (audit 2, ACQ-SONY-1)."""
    try:
        sealed_line = any(line.startswith("- State: **sealed**")
                          for line in (p / README).read_text(encoding="utf-8").splitlines())
    except OSError:
        return False
    sealed_line = sealed_line or (_load(p / MANIFEST) or {}).get("format") == BRINGUP_FORMAT
    return (sealed_line and (_load(p / RUN_END) or {}).get("clean") is True
            and any(not os.access(p / rel, os.W_OK) for rel in files_present(p)))


ONCE_SEALED = (f"the record was sealed (its seal wrote README, {RUN_END} says clean, its files were made read-only), "
               f"but its {SUMS} is missing: a changed file can no longer be found; restore {SUMS} from a copy of the record "
               "(nothing is written into a sealed record)")


def verify_record(path: Path | str) -> VerifyReport:
    p = Path(path)
    has_manifest = (p / MANIFEST).is_file()
    if not any((p / n).is_file() for n in (MANIFEST, PLAN, INCOMPLETE)):
        return VerifyReport(p, "not_a_record", [f"no {MANIFEST}: not a K-DIC acquisition record"])
    rep = VerifyReport(p, "incomplete", manifest=_load(p / MANIFEST), run_end=_load(p / RUN_END))
    if not has_manifest:
        rep.problems.append(f"no {MANIFEST}: the run stopped before its start manifest was written")
    has_sums, has_inc = (p / SUMS).is_file(), (p / INCOMPLETE).is_file()
    if (p / LOCK).is_file() and not has_sums:
        rep.problems.append(f"a run is still writing this record (its writer holds {LOCK})" if winfile.lock_held(
            p / LOCK) else f"its writer stopped without ending it (killed, crashed or power cut; {LOCK} left)")
    if has_inc:
        # an interrupted record: marked incomplete; its checksum list, when written, is checked (FR-029, FR-030)
        mark = (p / INCOMPLETE).read_text(encoding="utf-8")
        first = mark.splitlines()[:1]
        rep.problems.append(first[0] if first else "marked incomplete")
        if has_sums:
            bad, listed = _sums_problems(p)
            if SEAL_LIST_NOTE in mark:  # AS-09: the seal's list predates the mark, which names this itself
                bad = [b for b in bad if b != f"{INCOMPLETE}: on disk but not listed in {SUMS}"]
            rep.n_files = len(listed)
            if bad:
                rep.state = "damaged"
                rep.problems += bad
        else:
            rep.problems.append(f"no {SUMS} yet: run 'kdic-acquire recover' to write it over the files present")
        return rep
    if not has_sums:
        if once_sealed(p):
            rep.state = "damaged"
            rep.problems.append(ONCE_SEALED)
            return rep
        if rep.run_end is None:
            rep.problems.append(f"no {RUN_END}: the run did not end (killed, crashed or still running)")
        rep.problems.append(f"no {SUMS}: the record was never sealed")
        return rep
    bad, listed = _sums_problems(p)
    rep.problems += bad
    for rel in (MANIFEST, RUN_END):
        if rel not in listed:
            rep.problems.append(f"{rel} is not listed in {SUMS}")
    if rep.run_end is None or rep.run_end.get("clean") is not True:
        rep.problems.append(f"{RUN_END} does not say clean: true, yet {SUMS} exists")
    rep.n_files = len(listed)
    if rep.problems:
        rep.state = "damaged"
        return rep
    writable = [rel for rel in files_present(p) if os.access(p / rel, os.W_OK)]
    if writable:
        # G2: a seal that stopped after SHA256SUMS and before the files were made read-only did not finish; Gv2: a
        # content-only copy (zip, some sync tools) drops the read-only attribute too, with every checksum matching
        rep.problems.append(f"{len(writable)} files are writable (for example {writable[0]}): the seal did not finish, "
                            "or the record was copied without its read-only attributes (a content-only copy; "
                            "'kdic-acquire copy' keeps them)")
        return rep
    rep.state = "sealed"
    return rep


# ------------------------------------------------------------------ each image's note (spec 002 T017; ruling 60 (f))
SIDECAR_FORMAT = "kdic frame_sidecar 2"


@dataclass(frozen=True)
class ImageNote:
    """One image of a record checked against its own note (contract kdic_acquire_api.md §3): its file identity (the
    sha256 now against the one its note recorded), its "safely on disk" mark and whether it is a measurement image.
    `reason` is None for an image that passed, else why it fails, in words."""

    file_name: str
    sha256_recorded: str | None
    sha256_now: str | None
    durable: bool
    measurement: bool
    labels: tuple[str, ...] = ()
    reason: str | None = None


def _sidecar(p: Path, rel: str | None) -> dict | None:
    doc = _load((p / rel).with_suffix(".json")) if rel and not rel.endswith(PART) else None
    return doc if doc is not None and doc.get("format") == SIDECAR_FORMAT else None


def _rows_from_sidecars(p: Path) -> list[dict]:
    """A run that never ended has no run_end.json: each image safely saved has its sidecar, and a `.part` file is an
    image received but never made durable."""
    rows = []
    for side_path in sorted(p.glob("camera/**/*.json")):
        side = _load(side_path)
        if side is None or side.get("format") != SIDECAR_FORMAT:
            continue
        image = side.get("image") or {}
        rows.append({"frame_index": image.get("frame_index"), "transferred": True, "durable": True,
                     "file_name": side_path.with_name(image.get("file_name", "")).relative_to(p).as_posix(),
                     "sha256": image.get("sha256"), "status": "saved" if side.get("measurement") else "rejected"})
    for part in sorted(p.glob(f"camera/**/*{PART}")):
        rows.append({"file_name": part.relative_to(p).as_posix(), "transferred": True, "durable": False,
                     "sha256": None, "status": "lost"})
    return rows


def _reason(row: dict, recorded: str | None, now: str | None, exists: bool) -> str | None:
    why = row.get("reason")
    if row.get("status") == "lost" or not row.get("durable"):
        if row.get("transferred"):
            return "received, but never made durable (not safely on disk)" + (f": {why}" if why else "")
        return "lost: never received from the camera" + (f" ({why})" if why else "")
    if row.get("status") == "rejected":
        return "not a measurement image (refused by the per-file check)" + (f": {why}" if why else "")
    if not exists:
        return "the image file is missing"
    if recorded is None:
        return "its note records no sha256, so its identity cannot be checked"
    if now != recorded:
        return "its sha256 differs from its note (the file changed)"
    return None


def image_notes(path: Path | str) -> tuple[ImageNote, ...]:
    """Each image of the record at `path` checked against its note, read-only; () for a folder that is not a record.
    The rows are run_end.json's, or a never-ended run's sidecars and `.part` files."""
    p = Path(path)
    if not any((p / n).is_file() for n in (MANIFEST, PLAN, INCOMPLETE)):
        return ()
    run_end = _load(p / RUN_END)
    rows = run_end.get("images", []) if isinstance(run_end, dict) else _rows_from_sidecars(p)
    notes = []
    for row in rows:
        rel = row.get("file_name")
        target = p / rel if rel else None
        exists = target is not None and target.is_file()
        side = _sidecar(p, rel)
        recorded = row.get("sha256") or ((side or {}).get("image") or {}).get("sha256")
        now = sha256_file(target) if exists and not rel.endswith(PART) else None
        measurement = bool(side.get("measurement")) if side else row.get("status") == "saved"
        notes.append(ImageNote(rel or f"frame {row.get('frame_index')} (no file: {row.get('status', 'lost')})",
                               recorded, now, bool(row.get("durable")), measurement,
                               tuple(str(x) for x in (side or {}).get("labels", ())),
                               _reason(row, recorded, now, exists)))
    return tuple(notes)
