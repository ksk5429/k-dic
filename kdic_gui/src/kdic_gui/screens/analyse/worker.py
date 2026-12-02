# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The engine worker: one thread, one job at a time, first in first out, cooperative cancel (spike C4).

Contract `contracts/gui_shell_and_worker.md` §3. Every engine call that may run numba kernels goes through it. A
job's call receives `cancel=` (the handle's `threading.Event`) and `progress=` only when its signature accepts them.
Cancel sets the event; the engine stops between blocks and raises its `Cancelled` (named with
`set_cancelled_exceptions`), and the worker emits `cancelled`. `QThread.terminate` is never called: a job that does not
stop leaves its folder incomplete, never complete (FR-019, SC-007). Signals are emitted from the worker thread and
reach GUI-thread receivers by Qt's queued connection.
"""
from __future__ import annotations

import inspect
import itertools
import queue
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from PySide6.QtCore import QObject, QThread, Signal

_STOP = object()


@dataclass(frozen=True)
class Job:
    kind: str
    call: Callable[..., object]
    kwargs: dict = field(default_factory=dict)
    label: str = ""


@dataclass(eq=False)
class JobHandle:
    id: int
    job: Job
    cancel: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None    # what the call raised, set before `failed` (a refusal keeps its parts)


def _accepts(call: Callable, name: str) -> bool:
    try:
        params = inspect.signature(call).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == name or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


class _Thread(QThread):
    def __init__(self, owner: "EngineWorker") -> None:
        super().__init__()
        self._owner = owner

    def run(self) -> None:  # the worker thread's loop
        self._owner._loop()


class EngineWorker(QObject):
    submitted = Signal(object)            # JobHandle
    progress = Signal(object, object)     # JobHandle, the engine's progress object
    finished = Signal(object, object)     # JobHandle, the call's return value
    cancelled = Signal(object)            # JobHandle
    failed = Signal(object, str)          # JobHandle, the reason in words

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._queue: queue.Queue = queue.Queue()
        self._ids = itertools.count(1)
        self._cancelled_types: tuple[type[BaseException], ...] = ()
        self._current: JobHandle | None = None
        self._lock = threading.Lock()
        self._closed = False
        # The engine's load (unit T8-RESP2, lead ruling 255 (c)): the screen that owns this worker names its engine
        # (`backend.Engine`); its `load` runs first on the worker thread, before any job and never on the GUI
        # thread, so a first run finds the engine's modules imported. A worker without such an owner loads nothing.
        self._load = getattr(getattr(parent, "engine", None), "load", None)
        self.loaded = threading.Event()               # set when the load has ended, well or not
        self.load_error: BaseException | None = None  # what the load raised; the job that needs it raises it again
        self._thread = _Thread(self)
        self._thread.start()

    def set_cancelled_exceptions(self, types: tuple[type[BaseException], ...]) -> None:
        self._cancelled_types = tuple(types)

    @property
    def busy(self) -> bool:
        return self._current is not None or not self._queue.empty()

    @property
    def closed(self) -> bool:
        """Shut down (the window closes): `submit` raises RuntimeError from now on."""
        return self._closed

    def submit(self, job: Job) -> JobHandle:
        if self._closed:
            raise RuntimeError("the engine worker is shut down; no job can be submitted")
        handle = JobHandle(next(self._ids), job)
        self._queue.put(handle)
        self.submitted.emit(handle)
        return handle

    def cancel(self, handle: JobHandle) -> None:
        handle.cancel.set()

    def cancel_all(self) -> None:
        with self._lock:
            if self._current is not None:
                self._current.cancel.set()
        for handle in list(self._queue.queue):
            if isinstance(handle, JobHandle):
                handle.cancel.set()

    def shutdown(self, timeout_s: float = 2.0) -> bool:
        """Cancel the running and queued jobs, stop the thread, wait at most `timeout_s`; False if a job is still
        running (it is left to stop by itself, never terminated)."""
        if not self._closed:
            self._closed = True
            self.cancel_all()
            self._queue.put(_STOP)
        return self._thread.wait(int(timeout_s * 1000))

    def wait_stopped(self, timeout_s: float) -> bool:
        return self._thread.wait(int(timeout_s * 1000))

    # ------------------------------------------------------------ the worker thread
    def _load_engine(self) -> None:
        try:
            if callable(self._load):
                self._load()
        except Exception as exc:  # noqa: BLE001 - kept, not hidden: the job that imports the same module says it
            self.load_error = exc
        finally:
            self.loaded.set()

    def _loop(self) -> None:
        self._load_engine()
        while True:
            handle = self._queue.get()
            if handle is _STOP:
                return
            if handle.cancel.is_set():
                self.cancelled.emit(handle)
                continue
            with self._lock:
                self._current = handle
            try:
                self._run(handle)
            finally:
                with self._lock:
                    self._current = None

    def _run(self, handle: JobHandle) -> None:
        job = handle.job
        kwargs = dict(job.kwargs)
        if _accepts(job.call, "cancel"):
            kwargs["cancel"] = handle.cancel
        if _accepts(job.call, "progress"):
            kwargs["progress"] = lambda p, h=handle: self.progress.emit(h, p)
        try:
            value: Any = job.call(**kwargs)
        except self._cancelled_types or ():
            self.cancelled.emit(handle)
        except Exception as exc:  # noqa: BLE001 - every failure reaches the screen in words (FR-020)
            handle.error = exc
            self.failed.emit(handle, f"{type(exc).__name__}: {exc}" if not str(exc) else str(exc))
        else:
            self.finished.emit(handle, value)
