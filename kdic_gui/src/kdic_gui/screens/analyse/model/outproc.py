# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Calls in a child process, for work that would hold the window's GIL (SC-010; lead ruling 97 (d)(1)).

An export's writers (the engine's CSV, NPZ and HDF5, and the CSV in the shown units) run Python code that holds the GIL
for most of a few seconds; under load the window's thread then waited 0.110-0.188 s late in an export (T056). Run in a
child process they cannot hold the window process's GIL at all. The child (multiprocessing, spawn: the frozen launchers
call freeze_support) is started at the first call and kept for the next ones, since loading the engine's facade there
takes several seconds; it ends with the window's process (daemon, and its pipe closes). A call waits for the child's
"ready" first: on Windows the child's end of the pipe stays open in this process until the child has taken it, so a
child that dies before then would leave a write waiting forever; it is said in words instead.

The arguments go as one small pickle (protocol 5) whose array data travel out of band, as raw buffers through the
pipe, so no single call of the window's process grows with the number of points: the pickle holds no array bytes
(`HEADER_BUDGET`), and each buffer is written with the GIL released. Pickle is safe here: both ends are this program,
joined by a private pipe that only the child it started holds.
"""
from __future__ import annotations

import multiprocessing
import pickle
import threading

HEADER_BUDGET = 256 * 1024      # bytes: the pickle made in the window's process holds no array data
READY = b"ready"


def dumps(obj) -> tuple[bytes, list]:
    """(the pickle, its out-of-band buffers): a contiguous array's bytes are a buffer, never in the pickle."""
    buffers: list = []
    return pickle.dumps(obj, protocol=5, buffer_callback=buffers.append), buffers


def _send(conn, obj) -> None:
    header, buffers = dumps(obj)
    conn.send_bytes(len(buffers).to_bytes(8, "little"))
    conn.send_bytes(header)
    for b in buffers:
        conn.send_bytes(b.raw())


def _recv(conn):
    n = int.from_bytes(conn.recv_bytes(), "little")
    header = conn.recv_bytes()
    return pickle.loads(header, buffers=[conn.recv_bytes() for _ in range(n)])


def portable(exc: BaseException) -> BaseException:
    """`exc` when it survives a pickle round trip, else a RuntimeError with its words."""
    try:
        pickle.loads(pickle.dumps(exc))
        return exc
    except Exception:  # noqa: BLE001 - any failure to round-trip falls back to the words
        return RuntimeError(f"{type(exc).__name__}: {exc}")


def _serve(conn) -> None:
    """The child: "ready" once it holds its end of the pipe, then one answer per call, until the pipe closes."""
    conn.send_bytes(READY)
    while True:
        try:
            fn, args = _recv(conn)
        except (EOFError, OSError):
            return
        try:
            answer = ("ok", fn(*args))
        except BaseException as exc:  # noqa: BLE001 - every failure goes back to the window's process
            answer = ("error", portable(exc))
        _send(conn, answer)


class Child:
    """One child process, started at the first call; a call that finds it gone starts a new one."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc = self._conn = None

    def _start(self) -> None:
        ctx = multiprocessing.get_context("spawn")
        mine, theirs = ctx.Pipe()
        proc = ctx.Process(target=_serve, args=(theirs,), name="kdic-gui-child", daemon=True)
        proc.start()
        theirs.close()
        try:
            while not mine.poll(0.2):       # the child takes its end of the pipe, then says so
                if not proc.is_alive():
                    raise EOFError
            said = mine.recv_bytes()
        except (EOFError, OSError):
            mine.close()
            proc.join(10)
            raise RuntimeError(f"the export's own process ended as it started (exit code {proc.exitcode})") from None
        if said != READY:
            mine.close()
            raise RuntimeError("the export's own process did not start as expected")
        self._proc, self._conn = proc, mine

    def call(self, fn, *args):
        """`fn(*args)` in the child (`fn` a module-level function, found by name there): its value, or its exception
        raised here. A child that ends without an answer is a RuntimeError naming its exit code."""
        with self._lock:
            if self._proc is None or not self._proc.is_alive():
                self._start()
            try:
                _send(self._conn, (fn, args))
                status, value = _recv(self._conn)
            except (EOFError, OSError) as exc:
                proc, self._proc = self._proc, None
                self._conn.close()
                proc.join(10)
                raise RuntimeError(f"the export's own process ended without an answer (exit code {proc.exitcode})"
                                   ) from exc
        if status == "error":
            raise value
        return value

    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None and self._proc.is_alive() else None


CHILD = Child()
