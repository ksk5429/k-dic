"""Host clocks, brackets and timers.

One host clock: QueryPerformanceCounter through ``time.perf_counter_ns`` (clock id ``host_mono``, integer ns).
UTC (``host_utc``) is for dating only and comes from GetSystemTimePreciseAsFileTime on Windows, because on
Python 3.12 ``time.time`` ticks at 15.6 ms. Every device call is bracketed on the thread that makes it: both
stamps are kept, never a mid-point (R_DAQ section 3.3; CONTRACTS_V2 section 1). A change of the PC's wall clock
never reorders events, because ordering uses ``host_mono`` only (FR-026).

``VirtualClock`` is a discrete-event clock for tests and fast simulations: sleeping advances it and fires the
timers that fall due, in time order.
"""
from __future__ import annotations

import ctypes
import hashlib
import heapq
import itertools
import os
import platform
import socket
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

CLOCK_HOST = "host_mono"
CLOCK_UTC = "host_utc"
_FILETIME_TO_UNIX_100NS = 116_444_736_000_000_000
_SPIN_NS = 2_000_000

TimerFn = Callable[[int], "int | None"]  # called with now_ns; returns the next due time in ns, or None to stop


def _precise_utc_ns() -> int:
    if sys.platform == "win32":
        ft = ctypes.c_ulonglong(0)
        ctypes.windll.kernel32.GetSystemTimePreciseAsFileTime(ctypes.byref(ft))
        return (ft.value - _FILETIME_TO_UNIX_100NS) * 100
    return time.time_ns()


class Timer:
    """A repeating timer; ``error`` keeps an exception raised by its function (the timer then stops)."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.error: BaseException | None = None
        self.alive = True
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def stop(self, join_s: float = 5.0) -> None:
        self._stop.set()
        self.alive = False
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(join_s)


class HostClock:
    """The real host clock (QPC, integer ns)."""

    clock_id = CLOCK_HOST
    simulated = False

    def now_ns(self) -> int:
        return time.perf_counter_ns()

    def utc_ns(self) -> int:
        return _precise_utc_ns()

    def sleep_ns(self, ns: int) -> None:
        """Sleep ``ns``; the last 2 ms spin on QPC, because Windows timer waits can overshoot by up to 15.6 ms."""
        if ns <= 0:
            return
        target = time.perf_counter_ns() + ns
        coarse = ns - _SPIN_NS
        if coarse > 0:
            threading.Event().wait(coarse / 1e9)
        while time.perf_counter_ns() < target:
            pass

    def wait(self, event: threading.Event, seconds: float) -> bool:
        """Wait up to ``seconds`` for ``event``; True when it was set (a stop request)."""
        return event.wait(max(0.0, seconds))

    def start_timer(self, name: str, first_due_ns: int, fn: TimerFn) -> Timer:
        timer = Timer(name)

        def loop() -> None:
            due: int | None = first_due_ns
            try:
                while due is not None and not timer._stop.is_set():
                    delay = (due - self.now_ns()) / 1e9
                    if delay > 0 and timer._stop.wait(delay):
                        break
                    due = fn(self.now_ns())
            except BaseException as exc:  # kept for the run to report; never lost
                timer.error = exc
            finally:
                timer.alive = False

        timer._thread = threading.Thread(target=loop, name=f"kdic-timer-{name}", daemon=True)
        timer._thread.start()
        return timer


class VirtualClock(HostClock):
    """Discrete-event host clock. ``sleep_ns`` advances time and fires due timers in order (thread-safe)."""

    simulated = True

    def __init__(self, start_ns: int = 1_000_000_000_000, utc_start_ns: int = 1_793_000_000 * 10**9) -> None:
        self._now = int(start_ns)
        self._utc_offset = int(utc_start_ns) - int(start_ns)
        self._lock = threading.RLock()
        self._heap: list[tuple[int, int, Timer, TimerFn]] = []
        self._seq = itertools.count()

    def now_ns(self) -> int:
        with self._lock:
            return self._now

    def utc_ns(self) -> int:
        with self._lock:
            return self._now + self._utc_offset

    def advance_ns(self, ns: int) -> None:
        self.sleep_ns(ns)

    def sleep_ns(self, ns: int) -> None:
        with self._lock:
            target = self._now + max(0, int(ns))
            while self._heap and self._heap[0][0] <= target:
                due, _, timer, fn = heapq.heappop(self._heap)
                if not timer.alive:
                    continue
                self._now = max(self._now, due)
                try:
                    nxt = fn(self._now)
                except BaseException as exc:
                    timer.error, timer.alive = exc, False
                    continue
                if nxt is None:
                    timer.alive = False
                elif timer.alive:
                    heapq.heappush(self._heap, (max(int(nxt), self._now), next(self._seq), timer, fn))
            self._now = max(self._now, target)

    def wait(self, event: threading.Event, seconds: float) -> bool:
        if event.is_set():
            return True
        self.sleep_ns(int(seconds * 1e9))
        return event.is_set()

    def start_timer(self, name: str, first_due_ns: int, fn: TimerFn) -> Timer:
        timer = Timer(name)
        with self._lock:
            heapq.heappush(self._heap, (int(first_due_ns), next(self._seq), timer, fn))
        return timer


@dataclass(frozen=True)
class Bracket:
    lo: int
    hi: int
    thread_id: int
    result: Any = None

    def entry(self, event: str) -> dict:
        """TimingEntry v2 of a host bracket: value = lo, basis measured, never a mid-point."""
        return timing_entry(event, CLOCK_HOST, self.lo, lo=self.lo, hi=self.hi)


class BracketedError(Exception):
    """An action failed inside its bracket; the stamps are kept (``lo``, ``hi``) and the cause is chained."""

    def __init__(self, lo: int, hi: int, thread_id: int) -> None:
        super().__init__(f"action failed between {lo} and {hi} ns on {CLOCK_HOST}")
        self.lo, self.hi, self.thread_id = lo, hi, thread_id


def bracket(clock: HostClock, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Bracket:
    """Stamp ``clock`` just before and just after ``fn`` on the calling thread."""
    tid = threading.get_ident()
    lo = clock.now_ns()
    try:
        result = fn(*args, **kwargs)
    except BaseException as exc:
        hi = clock.now_ns()
        raise BracketedError(lo, hi, tid) from exc
    hi = clock.now_ns()
    return Bracket(lo, hi, tid, result)


def timing_entry(event: str, clock_id: str, value: int, *, lo: int | None = None, hi: int | None = None,
                 unit: str = "ns", basis: str = "measured", sigma: int | None = None) -> dict:
    """One TimingEntry v2 (CONTRACTS_V2 section 1): integers in their unit, lo <= value <= hi."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"timing value of {event!r} must be an int, got {type(value).__name__}")
    entry: dict = {"event": event, "clock": clock_id, "value": value, "unit": unit, "basis": basis, "sigma": sigma}
    if lo is not None or hi is not None:
        if lo is None or hi is None or not lo <= value <= hi:
            raise ValueError(f"timing entry {event!r}: need lo <= value <= hi, got {lo}, {value}, {hi}")
        entry.update(lo=lo, hi=hi)
    return entry


def not_provided(event: str, reason: str) -> dict:
    """A time K-DIC does not hold, with its reason; never 0, never a guess (FR-025)."""
    if not reason or not reason.strip():
        raise ValueError("a time that is not provided needs its reason")
    return {"event": event, "value": "not provided", "reason": reason}


def host_id() -> str:
    """A stable host identity without the host name in the record (12 hex digits of its sha256)."""
    return hashlib.sha256(socket.gethostname().encode("utf-8")).hexdigest()[:12]


def utc_pair(clock: HostClock) -> dict:
    lo = clock.now_ns()
    utc = clock.utc_ns()
    hi = clock.now_ns()
    return {"t_pre_ns": lo, "utc_ns": utc, "t_post_ns": hi}


def host_clock_record(clock: HostClock, role: str) -> dict:
    """KDIC_EVENTS_v1 ``host_clock`` record (start and end of every process role)."""
    info = time.get_clock_info("perf_counter")
    pair = utc_pair(clock)
    # QPC counts from boot on Windows, so UTC minus QPC, in whole seconds, names the boot.
    boot_id = int((pair["utc_ns"] - pair["t_pre_ns"]) // 1_000_000_000)
    return {
        "kind": "host_clock", "clock_id": CLOCK_HOST, "simulated_clock": bool(clock.simulated),
        "qpc_hz": int(round(1.0 / info.resolution)) if info.resolution > 0 else 0,
        "resolution_ns": int(round(info.resolution * 1e9)),
        "host_id": host_id(), "boot_id": boot_id, "utc_pair": pair,
        "process": {"pid": os.getpid(), "role": role, "python": platform.python_version(),
                    "os": platform.platform(terse=True)},
    }
