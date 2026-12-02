# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Which acquisition core the Acquire screens use: an injected one (tests), the dev-only fake switch, the adapter on
kdic_acquire, or none.

Whenever kdic_acquire imports, frozen build or source checkout, the screens get the adapter
`kdic_gui.acquire_core` (spec 002 T018). Only a build without kdic_acquire (or one whose kdic_acquire fails to
load) gets `UnavailableBackend`, whose every device call is refused in words (R-CORE) and whose screen says so. The
dev-only switch `KDIC_GUI_FAKE_ACQUIRE=1` loads `kdic_gui/tests/fakes/acquire_backend.py` by path from a source
checkout; a frozen build ignores it (and does not bundle the tests). Qt-free.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

from kdic_gui.acquire.texts import refuse

FAKE_SWITCH = "KDIC_GUI_FAKE_ACQUIRE"
_FAKE_FILE = Path(__file__).resolve().parents[3] / "tests" / "fakes" / "acquire_backend.py"
NOT_IN_BUILD = "the acquisition core (kdic_acquire) is not in this build"


class UnavailableBackend:
    """The port without a core: refuses every call with R-CORE (never fakes a device)."""

    name = "no acquisition core in this build"
    dev_only = False
    core_missing = True

    def __init__(self, reason: str = NOT_IN_BUILD) -> None:
        self.reason = reason

    def _refuse(self, *_args, **_kw):
        raise refuse("R-CORE", f"{self.reason}, so no camera or DAQ can be listed, checked or used")

    devices = identify = checklist = check = live_frame = probe = run = answer_operator = _refuse
    record_status = image_notes = recover = copy_record = records_root = lab_root_lines = set_lab_root = _refuse

    @staticmethod
    def root_console() -> bool:
        return False  # without the core there is no kdic-acquire command either


def _load_fake():
    spec = importlib.util.spec_from_file_location("kdic_gui_dev_fake_acquire", _FAKE_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.dev_backend()


def _load_core():
    """The adapter on kdic_acquire, or UnavailableBackend with the reason when this build lacks it."""
    from kdic_gui import acquire_core  # noqa: PLC0415 (kdic_acquire is imported only when it is used)
    missing = acquire_core.core_missing()
    if missing is not None:
        return UnavailableBackend(missing)
    try:
        return acquire_core.make_backend()
    except ImportError as exc:  # kdic_acquire is there but one of its modules is not
        return UnavailableBackend(f"the acquisition core (kdic_acquire) could not be loaded "
                                  f"({type(exc).__name__}: {exc})")


def resolve_backend(backend=None, *, env=None, frozen: bool | None = None):
    """The backend to use: `backend` if given; the dev fake when the switch is on in a source checkout; else the
    adapter on kdic_acquire, or UnavailableBackend in a build without it."""
    if backend is not None:
        return backend
    env = os.environ if env is None else env
    frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    if env.get(FAKE_SWITCH) == "1" and not frozen and _FAKE_FILE.is_file():
        return _load_fake()
    return _load_core()
