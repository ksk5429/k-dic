# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The last folder the member opened (LR1.0 P7); the next folder or file dialog of the Analyse screen starts there. A
remembered folder that no longer exists is not offered.

Lead ruling 100 (a)(2): it is kept by plain file I/O, in one small JSON file, last_folder.json, in the member's K-DIC
settings folder (`settings_dir`: %APPDATA%\\K-DIC, where QSettings kept kdic-gui.ini; KDIC_GUI_SETTINGS names another),
and an open writes it on the engine worker (`remember`). PySide holds the GIL through QSettings, so a QSettings call
stalls the window's thread from any thread (GUI-RELEASE-A round 5's review, B1). The value earlier builds kept with
QSettings (kdic-gui.ini, key analyse/last_folder) is read once, as a fallback, when no JSON value is kept; a dialog
asks for it (`last_folder`), never an open. Lead ruling 111 (b): the Analyse screen reads it on the engine worker as
it starts (`prefetch`), so the session's first dialog builds no QSettings on the window's thread.
"""
from __future__ import annotations

import contextlib
import json
import os
import threading
from pathlib import Path

ORGANISATION, APPLICATION, KEY = "K-DIC", "kdic-gui", "analyse/last_folder"
FILE = "last_folder.json"
_LOCK = threading.Lock()
_known: dict[Path, str] = {}        # the value of each settings file once read or written in this process


def settings_dir() -> Path:
    if os.environ.get("KDIC_GUI_SETTINGS"):
        return Path(os.environ["KDIC_GUI_SETTINGS"])
    roaming = os.environ.get("APPDATA")
    return (Path(roaming) if roaming else Path.home() / "AppData" / "Roaming") / ORGANISATION


def _from_json(path: Path) -> str:
    try:
        value = json.loads(path.read_text(encoding="utf-8")).get("last_folder")
    except (OSError, ValueError, AttributeError):      # none yet, unreadable, or not an object
        return ""
    return value if isinstance(value, str) else ""


def _from_ini() -> str:
    """The value earlier builds kept with QSettings ("" when none)."""
    from PySide6.QtCore import QSettings  # noqa: PLC0415 - only for the one fallback read
    value = QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, ORGANISATION, APPLICATION).value(
        KEY, "", type=str)
    return value or ""


def _value() -> str:
    path = settings_dir() / FILE
    with _LOCK:
        if path in _known:
            return _known[path]
    value = _from_json(path) or _from_ini()
    with _LOCK:
        return _known.setdefault(path, value)


def prefetch() -> str:
    """On the engine worker as the Analyse screen starts (lead ruling 111 (b)): the value read once, the JSON file
    before the INI of earlier builds (R13), and kept, so that no dialog builds a QSettings on the window's thread."""
    return _value()


def last_folder() -> str:
    value = _value()
    return value if value and Path(value).is_dir() else ""


def remember(folder) -> None:
    """`folder` as the last folder (called on the engine worker), written atomically. A file that cannot be written
    keeps the value for this session only: the dialogs start there, and a later session starts where the file says."""
    path, value = settings_dir() / FILE, str(Path(folder))
    with _LOCK:
        _known[path] = value
    tmp = path.with_name(f"{FILE}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({"last_folder": value}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        with contextlib.suppress(OSError):      # the last folder is a convenience: an open never fails on it
            tmp.unlink(missing_ok=True)
