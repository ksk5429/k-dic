"""Where records go: lab-hardware records only under this PC's lab records folder (D-105b, amending D-44a; FR-033), a
training root outside it for simulated devices (FR-006); temporary, install and cloud-synced folders are refused
(FR-033). Paths are compared after removing Win32 prefixes and by file identity, so an alias of a folder is that
folder (review R1, C1 and C2).

The lab records folder is set once per PC by ``kdic-acquire root set <absolute folder>``, the only writer of the
machine-level file %PROGRAMDATA%\\K-DIC\\lab_records_root.txt. Without that file the lab PC's F:\\RESEARCH\\raw_data is
the folder when it exists there; on a PC with neither, lab-hardware records are refused until a folder is set.
KDIC_NO_LAB_DEFAULT=1 in the environment removes that lab PC default (the setting file still counts), so it can only
add refusals; the test suites set it, so their child processes never take the lab PC's folder."""
from __future__ import annotations

import contextlib
import dataclasses
import os
import re
import socket
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import clock as ck
from .record import KDIC_MANIFESTS, MANIFEST, PLAN, RecordWriter, _is_record, _load_json, refuse_inside_record
from .refusal import Refusal, refuse

DEFAULT_RAW_DATA = Path("F:/RESEARCH/raw_data")
NO_LAB_DEFAULT = "KDIC_NO_LAB_DEFAULT"  # =1 removes DEFAULT_RAW_DATA only, so it can only add refusals (lead ruling 102)
_CLOUD_NAMES = ("onedrive", "dropbox", "google drive", "googledrive", "icloud drive", "iclouddrive", "box sync")
SETTING_NAME = "lab_records_root.txt"
SET_ROOT_FIX = ("Choose this PC's lab records folder and set it once with `kdic-acquire root set <absolute folder>`: "
                "an existing folder on a local data disk, for example C:\\K-DIC_records on the laptop "
                "(F:\\RESEARCH\\raw_data on the lab PC). `kdic-acquire root show` prints the folder in effect. "
                "Training works without it (D-105b, FR-033).")
SET_ROOT_NEXT = "Run `kdic-acquire root show`; when it names a usable folder, check again."
NEW_ROOT_FIX = ("Give `kdic-acquire root set` the full path of an existing folder on a local data disk that is not "
                "inside the K-DIC install folder, a temporary or cloud-synced folder, a record or the training folder, "
                "and does not hold the training folder; create it first if needed (for example C:\\K-DIC_records).")
NEW_ROOT_NEXT = "Run `kdic-acquire root set` again with that folder; nothing was written."
ROOT_ADMIN_FIX = ("Run `kdic-acquire root set` once from an administrator PowerShell, or ask the PC's administrator to "
                  "run it; the folder is then set for every user of this PC.")
SCAN_LIMIT = 20_000  # folders `root set` looks through for training records (W-G1): a records folder, never a drive
SETTING_KIND, DEFAULT_KIND, NONE_KIND, EXPLICIT_KIND = "setting file", "this PC's default", "none", "explicit"


def setting_file() -> Path | None:
    """The machine-level file that names this PC's lab records folder (D-105b): %PROGRAMDATA%\\K-DIC\\
    lab_records_root.txt. One file per PC for every user, outside the install folder and every record."""
    base = os.environ.get("PROGRAMDATA") or os.environ.get("ALLUSERSPROFILE")
    return Path(base) / "K-DIC" / SETTING_NAME if base else None


def configured_lab_root() -> tuple[Path | None, str]:
    """This PC's lab records folder and where it comes from, or None and why there is none. Never a fallback: the
    setting file when it exists (even when it is wrong, so the refusal names it), else the lab PC's raw_data when this
    PC has it, else none."""
    return _configured()[:2]


def _configured() -> tuple[Path | None, str, str]:
    """``configured_lab_root`` with the kind of its source: the setting file, this PC's default or none (W-G2)."""
    f = setting_file()
    if f is not None and f.exists():
        try:
            lines = [ln.strip() for ln in f.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        except (OSError, UnicodeError) as exc:
            return None, f"the setting file {f} cannot be read ({type(exc).__name__}: {exc})", SETTING_KIND
        if len(lines) != 1:
            return None, f"the setting file {f} does not name one folder", SETTING_KIND
        return plain(lines[0]), f"the setting file {f} (written by kdic-acquire root set)", SETTING_KIND
    if os.environ.get(NO_LAB_DEFAULT) == "1":
        return None, (f"no lab records folder is set on this PC (no setting file {f}; the lab PC's default "
                      f"{DEFAULT_RAW_DATA} is switched off by {NO_LAB_DEFAULT}=1)"), NONE_KIND
    if DEFAULT_RAW_DATA.is_dir():
        return (DEFAULT_RAW_DATA, (f"the lab PC's folder {DEFAULT_RAW_DATA}, found on this PC (D-44a; no setting "
                                   f"file {f})"), DEFAULT_KIND)
    return None, f"no lab records folder is set on this PC (no setting file {f}, and no {DEFAULT_RAW_DATA})", NONE_KIND


def set_lab_root(folder: Path | str, policy: "RootPolicy") -> tuple[Path, Path]:
    """``kdic-acquire root set``: check ``folder`` by every rule (R-ROOT otherwise, nothing written), then write it as
    this PC's lab records folder. Returns the folder and the setting file."""
    root = policy.check_new_lab_root(folder)
    f = setting_file()
    if f is None:
        raise refuse("R-ROOT", "this PC names no ProgramData folder (PROGRAMDATA is not set), so the lab records "
                               "folder has nowhere to be kept", fix=NEW_ROOT_FIX, next_step=NEW_ROOT_NEXT)
    tmp = f.with_name(f.name + ".new")
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(str(root) + "\n", encoding="utf-8")
        os.replace(tmp, f)
    except OSError as exc:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise refuse("R-ROOT", f"the setting file {f} cannot be written ({type(exc).__name__}: {exc}); nothing was "
                               "set", fix=ROOT_ADMIN_FIX, next_step=NEW_ROOT_NEXT) from None
    return root, f


def lab_record_writer(root: Path | str, name: str, *, clock: ck.HostClock, policy: RootPolicy | None,
                      data_origin: str = "physical") -> RecordWriter:
    """The writer of a bring-up's lab-hardware record. With the caller's policy (every kdic-acquire command passes
    its own) the root is resolved and checked again just before the writer, after the device opened (item 2), and the
    writer never creates it (the W-C2 class): a root removed in those seconds is refused (R-ROOT), never made again.
    Without a policy (a call from Python) the writer is as before.

    A simulated bring-up (``data_origin`` "simulated") is not a lab-hardware record (D-2, lead ruling 227 LD 28): it
    goes where a simulated record goes, by the policy's training rule (the training folder, or a given folder outside
    the lab records folder), and is refused under the lab records folder (R-TRAIN); without a policy it is refused
    under this PC's lab records folder by the same rule."""
    if data_origin != "physical":
        if policy is not None:
            return RecordWriter(policy.resolve("training", root, data_origin), name, clock=clock, create_root=False)
        lab = configured_lab_root()[0]
        if lab is not None and _is_within(plain(root), lab):
            raise refuse("R-TRAIN", f"a {data_origin} bring-up may not go under the lab records folder {lab}")
        return RecordWriter(root, name, clock=clock)
    if policy is None:
        return RecordWriter(root, name, clock=clock)
    return RecordWriter(policy.resolve("lab", root, "physical"), name, clock=clock, create_root=False)


def _not_a_lab_record(folder: Path) -> str | None:
    """What makes the record ``folder`` a training or simulated one, from its manifest (its mode and data origin) or,
    cut before its manifest, from its plan.json; None for a lab-hardware record or one of another program."""
    m = _load_json(folder / MANIFEST)
    if isinstance(m, dict) and m.get("format") in KDIC_MANIFESTS:
        if m.get("mode") == "training" or m.get("data_origin") == "simulated":
            return f"a {m.get('mode') or 'bring-up'} record with data origin {m.get('data_origin')}"
        return None
    p = _load_json(folder / PLAN)
    if isinstance(p, dict) and p.get("mode") == "training":
        return "a training record (cut before its manifest; its plan.json says training)"
    return None


def training_record_under(folder: Path) -> tuple[Path, str] | None:
    """The first training or simulated record found in ``folder``'s tree (records are not looked into), with what it
    is, or None. R-ROOT when the tree holds more than SCAN_LIMIT folders (W-G1)."""
    for n, (here, dirs, _files) in enumerate(os.walk(folder), start=1):
        if n > SCAN_LIMIT:
            raise refuse("R-ROOT", f"{folder} holds more than {SCAN_LIMIT} folders, too many to look through for "
                                   "training records; a lab records folder holds records only",
                         fix=NEW_ROOT_FIX, next_step=NEW_ROOT_NEXT)
        if _is_record(Path(here)):
            dirs[:] = []
            what = _not_a_lab_record(Path(here))
            if what:
                return Path(here), what
    return None


def _default_training_root() -> Path:
    return Path.home() / "Documents" / "K-DIC" / "training"


def _install_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _local_names() -> set[str]:
    names = {"localhost", "127.0.0.1", "::1", socket.gethostname().lower()}
    if os.environ.get("COMPUTERNAME"):
        names.add(os.environ["COMPUTERNAME"].lower())
    return names


def plain(path: Path | str) -> Path:
    r"""The ordinary form of a path: no ``\\?\`` or ``\\.\`` prefix, and an administrative share of this PC
    (``\\localhost\F$\...``) written as its drive (review R1, C2). Other paths are returned as they are."""
    s = str(path)
    if os.name != "nt":
        return Path(s)
    s = s.replace("/", "\\")
    low = s.lower()
    if low.startswith("\\\\?\\unc\\"):
        s = "\\\\" + s[8:]
    elif low.startswith(("\\\\?\\volume{", "\\\\?\\globalroot\\", "\\\\.\\volume{", "\\\\.\\globalroot\\")):
        pass  # Gv1: without the prefix these are relative paths; they stay absolute (file identity compares them)
    elif low.startswith(("\\\\?\\", "\\\\.\\")):
        s = s[4:]
    m = re.match(r"^\\\\([^\\]+)\\([A-Za-z])\$(\\.*)?$", s)
    if m and m.group(1).lower() in _local_names():
        s = f"{m.group(2).upper()}:" + (m.group(3) or "\\")
    return Path(s)


def _identity(path: Path) -> tuple[int, int] | None:
    st = os.stat(path)
    return (st.st_dev, st.st_ino) if st.st_ino else None


def _is_within(path: Path | str, parent: Path | str) -> bool:
    """True when ``path`` is ``parent`` or lies under it: by the resolved names, and by file identity (volume and
    file id) of each existing ancestor, so that junctions, short names, ``subst`` drives and other aliases of the
    same folder are found too."""
    p, q = plain(path), plain(parent)
    try:
        rp, rq = p.resolve(), q.resolve()
    except OSError:
        rp, rq = p.absolute(), q.absolute()
    if rp == rq or rq in rp.parents:
        return True
    try:
        target = _identity(rq)
    except OSError:
        return False
    if target is None:
        return False
    for anc in (rp, *rp.parents):
        try:
            if _identity(anc) == target:
                return True
        except OSError:
            continue
    return False


@dataclass(frozen=True)
class RootPolicy:
    """``raw_data_root`` is this PC's lab records folder (the name is kept from D-44a), or None when none is set;
    ``root_source`` says where it comes from, or why there is none (D-105b)."""
    raw_data_root: Path | None
    training_root: Path
    temp_dirs: tuple[Path, ...] = ()
    install_dir: Path | None = None
    cloud_dirs: tuple[Path, ...] = ()
    root_source: str = "given by the caller"
    root_kind: str = EXPLICIT_KIND  # setting file, this PC's default, none, or explicit (a policy given by the caller)

    @classmethod
    def default(cls) -> "RootPolicy":
        temps = {Path(tempfile.gettempdir())}
        temps |= {Path(os.environ[k]) for k in ("TEMP", "TMP") if os.environ.get(k)}
        clouds = tuple(Path(os.environ[k]) for k in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")
                       if os.environ.get(k))
        lab, source, kind = _configured()
        return cls(lab, _default_training_root(), tuple(sorted(temps)), _install_dir(), clouds, source, kind)

    def reread(self) -> RootPolicy:
        """This policy with this PC's lab records folder as the setting file (or the lab PC's default) names it now,
        as `kdic-acquire root show` would read it: after a `root set`, from the console or the window."""
        lab, source, kind = _configured()
        return dataclasses.replace(self, raw_data_root=lab, root_source=source, root_kind=kind)

    def lab_root(self) -> Path:
        """This PC's lab records folder, or R-ROOT naming `kdic-acquire root set` when none is set (D-105b)."""
        if self.raw_data_root is None:
            raise refuse("R-ROOT", self.root_source, fix=SET_ROOT_FIX, next_step=SET_ROOT_NEXT)
        return self.raw_data_root

    def resolve_before_open(self, plan: Any) -> Path:
        """Q15 (W-C1): the records root the plan's mode needs, resolved and checked before any device opens: a real
        camera's open already writes to the body (the a7 II's handshake writes PriorityMode), so a refused root (R-ROOT;
        R-TRAIN for a training folder under the lab records folder) leaves every device untouched. Whether the devices
        match the mode (R-TRAIN) is the opened devices' own identities' to say: ``Acquisition.check`` resolves the
        root again with them."""
        return self.resolve(plan.mode, plan.records_root, "physical" if plan.mode == "lab" else "simulated")

    def root_note(self, folder: Path | str, *, given: bool) -> dict:
        """Where a lab-hardware record's folder comes from, for the record's own manifest (W-G2, D-44a provenance): the
        folder, whether the run named it (``given``), this PC's lab records folder and its source, so that a copy in
        raw_data still says which PC folder it was written under."""
        return {"folder": str(folder), "folder_given": "explicit" if given else "this PC's lab records folder",
                "lab_records_folder": None if self.raw_data_root is None else str(self.raw_data_root),
                "lab_records_folder_source": self.root_kind, "lab_records_folder_source_detail": self.root_source}

    def check_new_lab_root(self, folder: Path | str) -> Path:
        """The rules for a lab records folder before `kdic-acquire root set` keeps it (D-105b): a full path of an
        existing folder, not inside the install, a temporary or cloud-synced folder, never a record or inside one,
        never the training folder, inside it or holding it, and holding no training or simulated record (W-G1: an
        explicit training folder is known by its records). R-ROOT otherwise."""
        def no(cause: str) -> Refusal:
            return refuse("R-ROOT", cause, fix=NEW_ROOT_FIX, next_step=NEW_ROOT_NEXT)
        p = plain(folder)
        if not p.is_absolute():
            raise no(f"{folder} is not a full path; the lab records folder must not depend on the current folder")
        p = Path(os.path.normpath(p))
        try:
            self._check_safe(p)
            refuse_inside_record(p, "lab records folder")
        except Refusal as r:
            raise no(r.cause) from None
        if _is_within(p, self.training_root):
            raise no(f"{p} is the training folder {self.training_root} or lies inside it; lab and training records "
                     "never mix (FR-006)")
        if _is_within(self.training_root, p):
            raise no(f"{p} holds the training folder {self.training_root}; training records would then lie under "
                     "the lab records folder (FR-006)")
        if not p.is_dir():
            raise no(f"the folder {p} does not exist on this PC")
        found = training_record_under(p)
        if found is not None:
            raise no(f"{p} holds {found[1]}: {found[0]}; training and simulated records never lie under the lab "
                     "records folder (FR-006), so keep the training folder beside it (for example C:\\K-DIC_demo "
                     "beside C:\\K-DIC_records)")
        return p

    def _check_safe(self, root: Path) -> None:
        for t in self.temp_dirs:
            if _is_within(root, t):
                raise refuse("R-ROOT", f"{root} is inside the temporary folder {t}")
        if self.install_dir is not None and _is_within(root, self.install_dir):
            raise refuse("R-ROOT", f"{root} is inside the K-DIC install folder")
        for c in self.cloud_dirs:
            if _is_within(root, c):
                raise refuse("R-ROOT", f"{root} is inside the cloud-synced folder {c}")
        if any(part.lower() in _CLOUD_NAMES for part in root.parts):
            raise refuse("R-ROOT", f"{root} looks like a cloud-synced folder")

    def resolve(self, mode: str, root: Path | str | None, data_origin: str) -> Path:
        """The records root for this run, or a refusal (R-TRAIN, R-ROOT)."""
        if mode == "lab" and data_origin != "physical":
            raise refuse("R-TRAIN", "Lab hardware mode was chosen with a simulated device")
        if mode == "training" and data_origin == "physical":
            raise refuse("R-TRAIN", "Training mode was chosen with a real device")
        lab = self.lab_root() if mode == "lab" else self.raw_data_root  # D-105b: none set, no lab record
        if mode == "lab" and not lab.is_absolute():
            raise refuse("R-ROOT", f"the lab records folder {lab} ({self.root_source}) is not a full path",
                         fix=SET_ROOT_FIX, next_step=SET_ROOT_NEXT)
        chosen = plain(root) if root is not None else (lab if mode == "lab" else self.training_root)
        if not chosen.is_absolute():  # Gv1: a relative folder depends on the current directory; never permanent
            raise refuse("R-ROOT", f"{chosen} is not a full path; give the records folder as a full path such as "
                                   "F:\\RESEARCH\\raw_data")
        if mode == "training" and lab is not None and _is_within(chosen, lab):
            raise refuse("R-TRAIN", f"training records may not go under the lab records folder {lab}")
        self._check_safe(chosen)
        refuse_inside_record(chosen, "records folder")  # AS-02: never a record, never inside one (D-44b)
        if mode == "lab" and not _is_within(chosen, lab):
            # FR-033 (D-105b): lab-hardware records go only under this PC's lab records folder
            raise refuse("R-ROOT", f"{chosen} is outside this PC's lab records folder {lab} ({self.root_source}); "
                                   "lab-hardware records go only under it")
        if mode == "lab" and _is_within(chosen, self.training_root):
            raise refuse("R-ROOT", f"{chosen} is inside the training folder {self.training_root}")
        if mode == "lab" and not chosen.is_dir():
            if chosen == lab:
                raise refuse("R-ROOT", f"the lab records folder {chosen} ({self.root_source}) does not exist on this "
                                       "PC", fix=SET_ROOT_FIX, next_step=SET_ROOT_NEXT)
            raise refuse("R-ROOT", f"the records folder {chosen} does not exist on this PC")
        return chosen
