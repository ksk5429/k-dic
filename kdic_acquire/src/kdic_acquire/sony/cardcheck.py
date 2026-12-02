"""D-70b: did the a7 II also keep a copy of a record's images on its own card? Answered from the card itself.

PC Remote hands each shot over from the camera's memory, and the PTP operations K-DIC may send never read the card,
so the protocol does not show a card copy. After a bring-up or a run, the operator moves the camera's card to the
PC's card reader; this check reads it there through the file system (never through the camera, never writing to the
card), finds each image of the record by its camera file name (``DSC0nnnn.ARW``), and compares size and sha256 with
the file the PC received. Only a file with the same name, size and sha256 counts as a copy: one that carries an
image's name but other bytes (an older or reused card, a reset file number) is reported as such, never as a copy.
A copy kept under another name is not looked for, so a "no" says only that no file of these names is on the card
(review r2, G9). The images a run kept under ``camera/rejected/`` were released by the camera too and are checked
with the others (G10).
The record names the card it read (volume label, file system, capacity and drive type; the volume serial in
manifest.json), so that with two cards in use (D-70b) a later reader can tell which card was checked. The answer
goes into a new dated write-once raw_data record (D-44b): ``<date>_a7ii_card-check_<session>_<HHMMSS>``; the checked
record is only read.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .. import __version__
from .. import clock as ck
from ..record import INCOMPLETE, SUMS, folder_name, sha256_file
from ..roots import _not_a_lab_record as not_a_lab_record
from ..roots import lab_record_writer
from ..verify import _sums_problems as sums_problems
from ..verify import verify_record


@dataclass(frozen=True)
class CardResult:
    path: Path
    state: str
    answer: str
    n_images: int
    n_found: int
    n_identical: int
    card: dict | None = None  # the volume read (label, file system, capacity, drive type)
    n_unread: int = 0  # images not checked: their notes could not be read (n_images counts the checked ones)
    n_nameless: int = 0  # images not checked: their notes give no usable camera file name or sha256 (CR3-1)


def images_of(record: Path, unread: list[dict] | None = None, nameless: list[dict] | None = None) -> list[dict]:
    """The record's images with their camera file names: SA2 release notes and run sidecars (``camera/*.json``),
    then a run's rejected images (``camera/rejected/*.json``), which the camera released too (review r2, G10). A note
    that cannot be read (empty or cut by a power cut) is skipped and named in ``unread`` (audit 2, ACQ-SONY-4). A note
    read but with no usable camera file name ('not available' or empty) or no sha256 is skipped and named in
    ``nameless`` (review round 3, CR3-1): its image cannot be looked for on the card, so it was not checked."""
    out, cam = [], record / "camera"
    for p in sorted(cam.glob("*.json")) + sorted(cam.glob("rejected/*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            img = d.get("image", d)  # a run sidecar keeps them under "image", an SA2 release note at the top
            name, sha = img.get("camera_file_name"), img.get("sha256")
        except (OSError, ValueError, AttributeError) as exc:  # AttributeError: JSON that is not an object
            if unread is not None:
                unread.append({"note": p.relative_to(cam).as_posix(), "reason": f"{type(exc).__name__}: {exc}"})
            continue
        if name and sha and name != "not available":
            out.append({"note": p.relative_to(cam).as_posix(), "file": img.get("file_name") or img.get("file"),
                        "camera_file_name": name, "sha256": sha, "size_bytes": img.get("size_bytes"),
                        "rejected": p.parent != cam})
        elif nameless is not None:
            why = [] if name and name != "not available" else [f"camera file name {name!r}" if name else
                                                                "no camera file name"]
            nameless.append({"note": p.relative_to(cam).as_posix(), "reason": ", ".join(why + ([] if sha else
                                                                                                 ["no sha256"]))})
    return out


def _index(card: Path) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {}
    for p in card.rglob("*"):
        if p.is_file():
            found.setdefault(p.name.upper(), []).append(p)
    return found


def compare(images: list[dict], card: Path) -> list[dict]:
    index = _index(card)
    rows = []
    for im in images:
        hits = []
        for p in index.get(im["camera_file_name"].upper(), []):
            size = p.stat().st_size
            same = size == im["size_bytes"] and sha256_file(p) == im["sha256"]
            hits.append({"card_path": str(p), "size_bytes": size, "identical": same})
        rows.append(dict(im, on_card=bool(hits), identical=any(h["identical"] for h in hits), card_files=hits))
    return rows


DRIVE_TYPES = {0: "unknown", 1: "no root directory", 2: "removable", 3: "fixed", 4: "network", 5: "CD-ROM",
               6: "RAM disk"}  # GetDriveTypeW


def volume_info(folder: Path | str) -> dict:
    """The volume a folder is on, from the file system only (Windows GetVolumeInformationW and GetDriveTypeW, the
    capacity from shutil.disk_usage): label, file system, capacity, drive type, volume serial. Nothing is written."""
    root = Path(folder).anchor
    out = {"read": False, "root": root, "label": None, "file_system": None, "capacity_bytes": None,
           "drive_type": None, "volume_serial": None}
    try:
        out["capacity_bytes"] = shutil.disk_usage(root or folder).total
    except OSError:
        pass
    if sys.platform != "win32" or not root:
        return out
    import ctypes
    k = ctypes.windll.kernel32
    label, fs = ctypes.create_unicode_buffer(261), ctypes.create_unicode_buffer(261)
    serial, max_len, flags = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32()
    if not k.GetVolumeInformationW(ctypes.c_wchar_p(root), label, 261, ctypes.byref(serial), ctypes.byref(max_len),
                                   ctypes.byref(flags), fs, 261):
        return out
    out.update(read=True, label=label.value, file_system=fs.value, volume_serial=f"0x{serial.value:08X}",
               drive_type=DRIVE_TYPES.get(k.GetDriveTypeW(ctypes.c_wchar_p(root)), "unknown"))
    return out


def _files(n: int) -> str:
    return f"{n} file of the same name holds" if n == 1 else f"{n} files of the same name hold"


def _answer(rows: list[dict]) -> str:
    """Only identical files (name, size and sha256) count as copies (D-70b)."""
    n = len(rows)
    if not n:
        return "no images with a camera file name in the record"
    same = sum(r["identical"] for r in rows)
    other = sum(r["on_card"] and not r["identical"] for r in rows)
    if same == n:
        return "yes: the camera kept a copy of every image on its card"
    if same:
        return f"partly: {same} of {n} images identical on the card" + (f"; {_files(other)} other bytes" if other
                                                                          else "")
    if other:
        return f"no copy shown: {_files(other)} other bytes, none identical"
    return "no: no file with these camera file names is on the card (a copy under another name is not looked for)"


NO_NAME = "no usable camera file name or sha256"


def _why_not_checked(k: int, m: int) -> list[tuple[str, int]]:
    """Why images were not checked, one clause per kind with its count: k notes that could not be read, m notes with
    no usable camera file name or sha256 (review round 3, CR3-1)."""
    return ([(f"{k} image note{'s' if k > 1 else ''} could not be read", k)] if k else []) + (
        [(f"{m} image note{'s give' if m > 1 else ' gives'} {NO_NAME}", m)] if m else [])


def _so(n: int) -> str:
    return f"so {'their images were' if n > 1 else 'its image was'} not checked"


def _answer_with_unread(rows: list[dict], unread: list[dict], nameless: list[dict] = ()) -> str:
    """An image whose note could not be read (review round 1, CW1), or gives no usable camera file name or sha256
    (review round 3, CR3-1), was not checked, so the answer counts it and is never 'yes': 'partly: n of m images
    checked, ...; k image notes could not be read, ...'."""
    n, k, m = len(rows), len(unread), len(nameless)
    same, other = sum(r["identical"] for r in rows), sum(r["on_card"] and not r["identical"] for r in rows)
    head = (f"partly: {n} of {n + k + m} images checked, {same} identical on the card" if n
            else f"not answered: none of the {k + m} images checked")
    head += f"; {_files(other)} other bytes" if other else ""
    notes = [x for x in (unread, nameless) if x]
    return head + "".join(f"; {why}, {_so(c)}: " + ", ".join(u["note"] for u in xs)
                          for (why, c), xs in zip(_why_not_checked(k, m), notes))


def _card_line(v: dict) -> list[str]:
    if not v.get("read"):
        return [f"- Card read: not identified (the volume of `{v.get('root')}` could not be read)"]
    gb = "capacity not read" if v.get("capacity_bytes") is None else f"{v['capacity_bytes'] / 1e9:.1f} GB"
    lines = [f"- Card read: label `{v.get('label') or 'none'}`, {v.get('file_system')}, {gb}, {v.get('drive_type')} "
             f"drive at `{v.get('root')}` (its volume serial is in manifest.json)"]
    if v.get("drive_type") != "removable":
        lines.append(f"- Note: the folder read is on a {v.get('drive_type')} drive, not a removable card in the PC's "
                     "reader; the answer is about that folder only")
    return lines


def card_check(record: Path | str, card: Path | str, *, root: Path | str, session: str = "s53",
               clock: ck.HostClock | None = None, now_local: Callable[[], dt.datetime] | None = None,
               command: str | None = None, read_volume: Callable[[Path], dict] = volume_info,
               root_note: dict | None = None, root_policy: object = None) -> CardResult:
    rec, card_dir = Path(record), Path(card)
    if not rec.is_absolute() and not rec.exists():
        rec = Path(root) / rec
    rep = verify_record(rec)
    state = rep.state
    if state == "damaged":  # a damaged record is a K-DIC record: say what verify found (audit 2, ACQ-SONY-5)
        found = rep.problems
        if (rec / INCOMPLETE).is_file() and (rec / SUMS).is_file():  # quote what changed, not the mark's line (G4)
            changed = set(sums_problems(rec)[0])
            found = [q for q in rep.problems if q in changed] or rep.problems
        n = len(found) - 1
        more = f" (and {n} more problem{'s' if n > 1 else ''})" if n else ""
        raise ValueError(f"{rec} is a damaged K-DIC record, so it is not checked against a card: {found[0]}"
                         f"{more}; `kdic-acquire verify` lists what changed")
    if state not in ("sealed", "incomplete"):
        raise ValueError(f"{rec} is not a K-DIC record")
    if not card_dir.is_dir():
        raise ValueError(f"the card folder {card_dir} does not exist; put the camera's card in the PC's reader")
    unread: list[dict] = []
    nameless: list[dict] = []
    rows = compare(images_of(rec, unread, nameless), card_dir)
    answer = _answer_with_unread(rows, unread, nameless) if unread or nameless else _answer(rows)
    volume = read_volume(card_dir)
    clock = clock or ck.HostClock()
    when = (now_local or dt.datetime.now)()
    # D-2's rule (lead rulings 227 LD 28 and 229 (h)): no device is opened here, so the data origin is the checked
    # record's (a training or simulated record by roots' own rule) and the clock's kind; a simulated card check goes
    # where roots sends a simulated record, or is refused under the lab records folder
    origin = "simulated" if clock.simulated or not_a_lab_record(rec) else "physical"
    w = lab_record_writer(root, folder_name(when, devices="a7ii", purpose="card-check", session=session), clock=clock,
                          policy=root_policy, data_origin=origin)  # checked again by the policy, never created
    w.write_json("manifest.json", {"format": "kdic bringup 1", "bringup": "a7 II card copy check (D-70b)",
                                   "record": w.path.name, "created_local": when.isoformat(timespec="seconds"),
                                   "data_origin": origin, "checked_record": rec.name,
                                   "checked_record_state": state, "card_folder": str(card_dir), "card": volume,
                                   "command": command,
                                   "software": {"kdic_acquire": __version__},
                                   **({"records_root": root_note} if root_note is not None else {})})  # W-G2
    w.write_json("results.json", {"answer": answer, "images": rows, "notes_not_read": unread,
                                  "notes_not_checked": nameless,  # read, but no usable camera file name (CR3-1)
                                  "rule": "read the card through the PC's card reader only; nothing on the card or "
                                          "in the checked record is written"})
    w.write_json("run_end.json", {"format": "kdic run_end 1", "clean": True, "end_reason": "checked",
                                  "t_end": {"host_mono_ns": clock.now_ns(), "host_utc_ns": clock.utc_ns()}})
    n_found, n_same = sum(r["on_card"] for r in rows), sum(r["identical"] for r in rows)
    n_rej = sum(r["rejected"] for r in rows)
    rejected = f" ({n_rej} of them rejected by the per-file check, kept under camera/rejected/)" if n_rej else ""
    k, m = len(unread), len(nameless)  # their images are in the record too, unchecked (CR2-1, CR3-1)
    not_read = "".join(f"; {why}, {_so(c)}" for why, c in _why_not_checked(k, m))
    lines = [f"# {w.path.name}", "", f"Card copy check of `{rec.name}` (D-70b): **{answer}**.", "",
             f"- Card folder read (through the PC's card reader, read only): `{card_dir}`", *_card_line(volume),
             f"- Images in the record: {len(rows) + k + m}{rejected}{not_read}; found on the card by camera file name: "
             f"{n_found}; "
             f"identical to the transferred file (size and sha256): {n_same}",
             "- Copies are looked for by camera file name only; a copy under another name is not looked for",
             f"- Command: `{command or 'kdic_acquire.sony.cardcheck.card_check() called from Python'}`", ""]
    lines += [f"- {r['camera_file_name']}{' (rejected image)' if r['rejected'] else ''}: " + (
              "not on the card" if not r["on_card"] else
              "on the card, identical" if r["identical"] else "on the card, different bytes") for r in rows]
    w.seal("\n".join(lines) + "\n")
    return CardResult(w.path, "sealed", answer, len(rows), n_found, n_same, volume, k, m)
