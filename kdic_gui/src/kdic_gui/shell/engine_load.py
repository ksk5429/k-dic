# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The window shows before the engine loads (lead ruling 96 (c), GUI-THREAD).

`import kdic` (numba, llvmlite, the kernels' modules) took 3.4-3.8 s on a quiet PC and 7-22 s under load, on the
window's thread before the window was shown (GUI-FIRSTRUN). `EngineLoad` waits for the window's first paint, then
imports the engine on a thread of its own while the window stays painted and responsive, and says `loaded` (on the
window's thread) when it has: the screens are then built, and their own imports of the engine find it loaded. An
import that fails is not hidden: the screens are built anyway, and the Analyse tab says why it could not start, as
before.

`kdic` alone is light (its public names load from `kdic.api` on first use), so the thread imports what the screens'
engine uses: `kdic.api` (numpy, scipy, numba, llvmlite, the kernels' modules) and `kdic_acquire.verify`. Importing
only `kdic` left 1408 modules to the window's thread when the screens were built, 7-32 s on a cold start with the
window not answering (GUI-THREAD take-over, 2026-11-01).
"""
from __future__ import annotations

import importlib
import threading

from PySide6.QtCore import QEvent, QObject, QTimer, Signal

ENGINE_MODULES = ("kdic", "kdic.api", "kdic_acquire.verify")     # in this order; a missing one is said
FALLBACK_MS = 2000          # a window that is never painted (started minimized) still loads the engine


class EngineLoad(QObject):
    loaded = Signal()                   # on the window's thread, once the imports have ended (`error` says how)
    _ended = Signal(object)             # from the loading thread; queued to this object's (the window's) thread

    def __init__(self, window, modules: tuple[str, ...] = ENGINE_MODULES, fallback_ms: int = FALLBACK_MS) -> None:
        super().__init__(window)
        self._window, self._modules, self._started = window, tuple(modules), False
        self.error: BaseException | None = None
        self.thread_name: str | None = None
        self._ended.connect(self._end)
        window.installEventFilter(self)
        QTimer.singleShot(fallback_ms, self.start)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt's name
        if obj is self._window and event.type() == QEvent.Type.Paint and not self._started:
            QTimer.singleShot(0, self.start)    # after this paint has ended
        return False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._window.removeEventFilter(self)
        threading.Thread(target=self._load, name="kdic-engine-load", daemon=True).start()

    def _load(self) -> None:
        self.thread_name = threading.current_thread().name
        first = None
        for name in self._modules:         # each one tried: a missing optional part leaves the others loaded
            try:
                importlib.import_module(name)
            except Exception as exc:  # noqa: BLE001 - said by the screen that needs it
                first = first or exc
        self._ended.emit(first)

    def _end(self, error) -> None:
        self.error = error
        self.loaded.emit()
