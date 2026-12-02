"""The About text: version, the Lab Release label, the code identities, the contact and credit, the Qt/PySide6
LGPL notice and, in a frozen build, every bundled third-party part with its licence and LibRaw's notice (L1).

Qt-free at import. The engine's lines are `kdic.api.verify_show()` (what `k-dic verify show` prints, the engine
named kdic in its first line); the GUI's
identity is the same `code_identity` computed over the kdic_gui package, and the acquisition core's over the
kdic_acquire package (lead ruling 29 (d)). A frozen bundle carries
`kdic_build.json` (written by packaging/build_release.py) next to the bundled packages.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from kdic_gui import LABEL, __version__, display_name

ACQUIRE_PACKAGE = "kdic_acquire"

COPYRIGHT = "Copyright (c) 2026 Kyeong-Sun Kim. K-DIC is licensed under the BSD-3-Clause licence."
# The one source of the contact and the credit (D-67b, D-67c); packaging/pkgtools/record.py reads them from here.
CONTACT = "the issue page of the K-DIC repository on GitHub"
CREDIT = "Developed with Claude Opus 5.5 (Ultracode)"
BUILD_RECORD = "kdic_build.json"


def gui_root() -> Path:
    return Path(__file__).resolve().parent


def gui_identity() -> str:
    from kdic.identity import code_identity  # noqa: PLC0415
    return code_identity(gui_root())


def acquire_root() -> Path | None:
    """The kdic_acquire package folder, found without importing it; None in a build without the acquisition core."""
    spec = importlib.util.find_spec(ACQUIRE_PACKAGE)
    return Path(spec.origin).resolve().parent if spec is not None and spec.origin else None


def acquire_identity() -> str | None:
    """The acquisition core's code identity, the same code_identity the build record carries (lead ruling 29 (d))."""
    root = acquire_root()
    if root is None:
        return None
    from kdic.identity import code_identity  # noqa: PLC0415
    return code_identity(root)


def acquire_line() -> str:
    """The acquisition core this build contains: its version and code identity (lead ruling 29 (d), audit PL-4),
    then the same version as the producer each record names (audit GA-16: R-CORE's next step sends the user here).
    Without the core: why not, when kdic_acquire does not import (GA-16), or "not in this build" when only its
    package folder is missing."""
    from kdic_gui import acquire_core  # noqa: PLC0415 - the one door to kdic_acquire
    version = acquire_core.core_version()
    if version is None:
        return "kdic_acquire: not in this build (no camera or DAQ can be used; the Analyse and Help tabs work)"
    identity = acquire_identity()
    if identity is None:
        return "kdic_acquire: not in this build"
    return (f"kdic_acquire {version}, code identity {identity}\n"
            f"kdic_acquire {version} (the acquisition core; each record names it as its producer)")


ENGINE_PREFIX = "K-DIC "


def engine_lines() -> str:
    """verify show's text, its first line naming the engine by its package, kdic, as the next lines name kdic_gui and
    kdic_acquire: D-65b gives the engine the app's version, so "K-DIC <version>" would read as the build's name, which
    the title, banner and About never show alone (RG1)."""
    from kdic.api import verify_show  # noqa: PLC0415
    first, newline, rest = verify_show().partition("\n")
    if first.startswith(ENGINE_PREFIX):
        first = "kdic " + first[len(ENGINE_PREFIX):]
    return first + newline + rest


def build_record_path() -> Path | None:
    base = getattr(sys, "_MEIPASS", None)
    if not getattr(sys, "frozen", False) or base is None:
        return None
    path = Path(base) / BUILD_RECORD
    return path if path.is_file() else None


def build_record() -> dict | None:
    path = build_record_path()
    return None if path is None else json.loads(path.read_text(encoding="utf-8"))


def build_line() -> str:
    record = build_record()
    if record is None:
        return "build: source tree (not a release build)"
    dirty = " + local changes" if record.get("git_dirty") else ""
    return f"build {record['build_id']} ({record['built_utc']}, commit {record['git_commit']}{dirty})"


def qt_versions() -> tuple[str, str]:
    import PySide6  # noqa: PLC0415
    from PySide6.QtCore import qVersion  # noqa: PLC0415
    return qVersion(), PySide6.__version__


def qt_notice() -> str:
    qt, pyside = qt_versions()
    return (f"This program uses Qt {qt} and PySide6/Shiboken6 {pyside}, Copyright (C) The Qt Company Ltd. and "
            "other contributors, under the GNU Lesser General Public License version 3 (LGPL-3.0-only). They "
            "are dynamically linked: their libraries are separate, replaceable files in the _internal\\PySide6 "
            "and _internal\\shiboken6 folders, and you may replace them with modified versions. The licence "
            "texts, this notice and the offer of the corresponding source code are in the THIRD_PARTY_LICENSES "
            "folder next to kdic-gui.exe.")


LICENCE_FOLDER = "THIRD_PARTY_LICENSES"
LICENCE_INDEX = "licences.json"
OWN_DISTRIBUTIONS = ("pykdic", "pykdic-gui", "kdic-acquire")
LIBRAW_NOTICE = "LIBRAW_NOTICE.txt"


def licence_folder() -> Path | None:
    """The THIRD_PARTY_LICENSES folder next to kdic-gui.exe in a frozen build; None in a source tree."""
    if not getattr(sys, "frozen", False):
        return None
    return Path(sys.executable).resolve().parent / LICENCE_FOLDER


def libraw_lines(folder: Path, rawpy: dict) -> list[str]:
    """LibRaw's notice inside rawpy (LGPL-2.1-only, dynamically linked) with its written offer (lead ruling 61 (a))."""
    names = [f for f in rawpy.get("files", []) if Path(f).name == LIBRAW_NOTICE]
    path = folder / names[0] if names else None
    if path is None or not path.is_file():
        return [f"LibRaw's notice ({LIBRAW_NOTICE}) is missing from this build's {LICENCE_FOLDER} folder; LibRaw is "
                "inside rawpy under the GNU Lesser General Public License version 2.1 (LGPL-2.1-only)."]
    return path.read_text(encoding="utf-8").strip().splitlines()


def third_party_lines() -> list[str]:
    """Every bundled third-party part with its version and licence, from the licence index packaging writes from
    its licence map (packaging/licences/licence_map.toml, pkgtools.licences; L1, FR-003), then LibRaw's notice."""
    folder = licence_folder()
    if folder is None:
        return [f"Third-party parts: a release build lists each one here with its licence, from the {LICENCE_FOLDER} "
                "folder next to kdic-gui.exe; this is a source tree."]
    index = folder / LICENCE_INDEX
    if not index.is_file():
        return [f"Third-party parts: this build's licence index ({LICENCE_FOLDER}\\{LICENCE_INDEX}) is missing, so "
                "they cannot be listed here."]
    entries = [e for e in json.loads(index.read_text(encoding="utf-8"))["entries"]
               if e["name"] not in OWN_DISTRIBUTIONS]
    lines = [f"Third-party parts in this build (their licence texts are in the {LICENCE_FOLDER} folder next to "
             "kdic-gui.exe):"]
    lines += [f"  {e['name']} {e['version']}: {e['spdx']}" for e in entries]
    rawpy = next((e for e in entries if e["name"] == "rawpy"), None)
    return lines + ([""] + libraw_lines(folder, rawpy) if rawpy is not None else [])


def about_text() -> str:
    return "\n".join([
        f"{display_name()} (kdic-gui)",
        LABEL,
        "",
        engine_lines(),
        f"kdic_gui {__version__}, code identity {gui_identity()}",
        acquire_line(),
        build_line(),
        "",
        COPYRIGHT,
        f"Contact: {CONTACT}",
        CREDIT,
        "",
        qt_notice(),
        "",
        *third_party_lines(),
    ])
