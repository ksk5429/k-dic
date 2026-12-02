# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The hand-off "Analyse this record": Acquire sends a sealed record's path, Analyse receives it.

Contract `specs/002-lab-release-analysis/contracts/gui_shell_and_worker.md` §2. Qt-free and engine-free (rule B11:
an acquisition screen may import this module). The sender calls from the GUI thread; the Analyse screen's callback
verifies and opens the record. `request_analysis` returns False when nothing is subscribed (an acquisition-only
build), and the sender's button then reads "Analysis arrives with the Lab Release" (DESIGN_UX.md:187).
"""
from __future__ import annotations

import sys
import threading
import traceback
from pathlib import Path
from typing import Callable

_lock = threading.Lock()
_subscribers: list[Callable[[Path], None]] = []


def subscribe(callback: Callable[[Path], None]) -> Callable[[], None]:
    """Receive every request; returns a function that unsubscribes (safe to call twice)."""
    with _lock:
        _subscribers.append(callback)

    def unsubscribe() -> None:
        with _lock:
            if callback in _subscribers:
                _subscribers.remove(callback)

    return unsubscribe


def request_analysis(record_path: str | Path) -> bool:
    """Send a record to every subscriber; False when nothing is subscribed. A failing subscriber is reported on
    stderr and does not stop the others."""
    path = Path(record_path)
    with _lock:
        receivers = list(_subscribers)
    for callback in receivers:
        try:
            callback(path)
        except Exception:  # noqa: BLE001 - one receiver's failure must not hide the record from the others
            traceback.print_exc(file=sys.stderr)
    return bool(receivers)
