# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The Acquire screens' worker: one QThread, one job at a time (a run or a probe image), so that the window never
waits on a camera (spec 002 SC-010). Stop is cooperative: it sets the run's `threading.Event` and the core finishes or
discards the image in progress; after at least one complete programme step the record is sealed (a clean end, the
lead's ruling of 2026-10-25), within the first step it stays incomplete (spec 001 FR-020, FR-030); the thread is
never terminated. Events reach the GUI thread through Qt's queued connections. On Windows each job runs in a COM
apartment of its own thread, as a device route through COM needs (the a7 II's WPD route; review R1 W1)."""
from __future__ import annotations

import gc
import sys
import threading
from contextlib import contextmanager
from typing import Iterator

from PySide6.QtCore import QCoreApplication, QObject, QThread, Signal, Slot

from kdic_gui.acquire.port import AcquireRefused

COINIT_APARTMENTTHREADED = 0x2  # what comtypes gives the main thread of `kdic-acquire run` (the bench's route)
# When the program quits, how long the worker waits for a job its Stop has reached (audit GA-01): longer than an a7 II
# image can take (a 20 s transfer budget plus a 30 s shutter, a7ii.py) and a settle, so that the run ends as the
# operator's Stop and the backend closes the devices (PriorityMode 0 on the a7 II) before the process exits.
QUIT_WAIT_S = 120.0


@contextmanager
def _com_apartment() -> Iterator[None]:
    """A single-threaded COM apartment for the job's thread, ended on the same thread when the job ends. A thread the
    worker starts has none, and the a7 II's WPD route creates COM objects on the thread that runs the job (its probe's
    PortableDeviceManager, its open's PortableDevice). Ended only when this call began it (S_OK) or counted it
    (S_FALSE); a thread already in another apartment (RPC_E_CHANGED_MODE) keeps its own. Before it ends, objects the
    job left in reference cycles (a closed camera keeps its COM pointers) are collected while the apartment exists."""
    if sys.platform != "win32":
        yield
        return
    import ctypes  # noqa: PLC0415 - Windows only
    ole32 = ctypes.WinDLL("ole32")
    ole32.CoInitializeEx.argtypes, ole32.CoInitializeEx.restype = (ctypes.c_void_p, ctypes.c_ulong), ctypes.c_long
    ole32.CoUninitialize.argtypes, ole32.CoUninitialize.restype = (), None
    began = ole32.CoInitializeEx(None, COINIT_APARTMENTTHREADED) >= 0
    try:
        yield
    finally:
        if began:
            gc.collect()
            ole32.CoUninitialize()


class _Runner(QObject):
    event = Signal(object)
    finished = Signal(object)
    probed = Signal(object)
    refused = Signal(object)
    failed = Signal(str)
    probe_refused = Signal(object)
    probe_failed = Signal(str)

    def __init__(self, backend) -> None:
        super().__init__()
        self.backend = backend

    def _job(self, kind: str, plan, stop, actions) -> tuple[Signal, object]:
        """The job and the signal that reports it; an exception is released here, before the job's apartment ends.
        A probe's refusal or error has signals of its own, for the Live view step (audit GA-05)."""
        run = kind == "run"
        try:
            if run:
                return self.finished, self.backend.run(plan, self.event.emit, stop, actions)
            return self.probed, self.backend.probe(plan)
        except AcquireRefused as exc:
            return (self.refused if run else self.probe_refused), exc.refusal
        except Exception as exc:  # noqa: BLE001 - every failure is shown in words, never swallowed
            notes = "".join(f" {n}" for n in getattr(exc, "__notes__", ()))  # the camera's line (audit GA-06)
            return (self.failed if run else self.probe_failed), f"{type(exc).__name__}: {exc}{notes}"

    @Slot(str, object, object, object)
    def work(self, kind: str, plan, stop, actions) -> None:
        with _com_apartment():
            signal, value = self._job(kind, plan, stop, actions)
        signal.emit(value)


class AcquireWorker(QObject):
    event = Signal(object)  # RunEvent
    finished = Signal(object)  # RunResult
    probed = Signal(object)  # ProbeResult
    refused = Signal(object)  # Refusal of a run
    failed = Signal(str)  # a run's error
    probe_refused = Signal(object)  # Refusal of a probe image
    probe_failed = Signal(str)  # a probe image's error
    busy_changed = Signal(bool)  # True when a job starts, False when it ends (the screen locks its steps)
    _go = Signal(str, object, object, object)

    def __init__(self, backend, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._thread = QThread()
        self._thread.setObjectName("kdic_acquire_worker")
        self._runner = _Runner(backend)
        self._runner.moveToThread(self._thread)
        self._go.connect(self._runner.work)
        self._runner.event.connect(self.event)
        for sig in ("finished", "probed", "refused", "failed", "probe_refused", "probe_failed"):
            getattr(self._runner, sig).connect(self._ended)
            getattr(self._runner, sig).connect(getattr(self, sig))
        self._stop: threading.Event | None = None
        self.busy = False
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._quit)

    def _quit(self) -> None:
        """The program quits (the window closed): the job's Stop is set and the process waits for the job to end,
        so that no thread is left running when Python exits (audit GA-01)."""
        if self.busy:
            print("k-dic: stopping the acquisition before exit (the image in progress finishes or is discarded)",
                  file=sys.stderr)
        if not self.shutdown(QUIT_WAIT_S):
            print(f"k-dic: the acquisition did not stop within {QUIT_WAIT_S:.0f} s; its record stays incomplete",
                  file=sys.stderr)

    def _ended(self, *_args) -> None:
        """A job ended: the thread ends too, so no idle thread outlives the screen (it restarts for the next job)."""
        self.busy = False
        self._thread.quit()
        self.busy_changed.emit(False)

    def _submit(self, kind: str, plan: dict, actions: tuple) -> bool:
        if self.busy:
            return False
        if self._thread.isRunning():  # the previous job's thread is still leaving its event loop
            self._thread.wait(2000)
        if not self._thread.isRunning():
            self._thread.start()
        self._stop = threading.Event()
        self.busy = True
        self.busy_changed.emit(True)
        self._go.emit(kind, plan, self._stop, tuple(actions))
        return True

    def start(self, plan: dict, actions: tuple = ()) -> bool:
        """Start a run; False when a job is already running (one at a time)."""
        return self._submit("run", plan, actions)

    def probe(self, plan: dict) -> bool:
        return self._submit("probe", plan, ())

    def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()

    def shutdown(self, timeout_s: float = 2.0) -> bool:
        """Stop the job, end the thread, wait at most `timeout_s`; True when the thread has ended."""
        self.stop()
        if not self._thread.isRunning():
            return True
        self._thread.quit()
        return bool(self._thread.wait(int(timeout_s * 1000)))
