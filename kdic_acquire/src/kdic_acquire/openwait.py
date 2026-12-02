"""The camera waited for at the OPEN of a run (ACQ-FIX 6; X5-DROP Q9, the lead's decision of 12 Nov 2026).

On 11 Nov 2026 both camera drop-outs came as ``kdic-acquire run`` opened its devices: the body was off (power save),
the open refused R-DEVICE and no record was made. ``run`` now waits for the camera at the open as a run waits for a
camera that drops out in the series (``dropout``): the plan's ``camera_reconnect_wait_s`` (120 s when the plan does
not say; 0: no wait, the refusal comes at once as before), a try every ``dropout.RETRY_S`` seconds, and the same
plain sentences as the events ``dropout.EVENTS`` (the first answer and what to check, "still waiting" every
``dropout.SAY_EVERY`` tries, the camera back). No record exists before the open, so the wait is told on the console.

Waited for: the camera not found or its session not opened (R-DEVICE: Windows does not list the body, or cannot
open it), which comes before any operation is sent to the body. Not waited for, refused at once as before: two
bodies listed (R-DEVICE too, with ``cameras_found``: unplugging one is the fix, not waiting; ACQ-FIX2 5), a body
that answers with an error or stops answering after its open began (a retry would repeat its handshake), a session
another program holds (R-LOCK: close that program), any other refusal or error, a DAQ that does not open, Ctrl+C
in the open itself. Ctrl+C during the wait ends it as the operator's Stop does (R-STOP, never a traceback; ACQ-FIX2
4); on the command line the first sentence says so (``CTRL_C``). A camera that does not answer within the wait is
refused as before, with the wait and the tries added.
"""
from __future__ import annotations

import threading
from typing import Any, Callable

from . import clock as ck
from .dropout import DEFAULT_WAIT_S, RETRY_S, SAY_EVERY, _words
from .refusal import Refusal, refuse
from .run import RunEvent

WAITED = ("R-DEVICE",)
CTRL_C = "Ctrl+C ends the wait."  # the command line's way to stop the wait (the window has its Stop button)


def _away(exc: Exception) -> bool:
    """Whether the camera's open failed because the camera is away (off, asleep, unplugged): not found."""
    return isinstance(exc, Refusal) and exc.rule_id in WAITED and "cameras_found" not in exc.details


def _not_back(r: Refusal, wait_s: float, tries: int) -> Refusal:
    said = f"; the camera did not answer within {wait_s:g} s of waiting ({tries} tries)"
    return Refusal(r.rule_id, r.cause + said, r.fix, r.next, dict(r.details, waited_s=wait_s, tries=tries))


def _ended(clock: ck.HostClock, stop: threading.Event, seconds: float) -> bool:
    """The wait before the next try; True when it was ended: ``stop`` set, or Ctrl+C (ACQ-FIX2 4)."""
    try:
        return clock.wait(stop, seconds)
    except KeyboardInterrupt:
        return True


def wait_for(opener: Callable[[], Any], clock: ck.HostClock, wait_s: float, emit: Callable[..., None], *,
             stop: threading.Event | None = None, how_to_stop: str = "") -> Any:
    """``opener()`` (the camera's open), tried again while the camera is away, for at most ``wait_s`` seconds.
    ``emit(kind, **data)`` gets the operator's sentences; ``stop`` set or Ctrl+C ends the wait (R-STOP).
    ``how_to_stop``: said after the first sentence (the command line's ``CTRL_C``)."""
    stop = stop or threading.Event()
    t0, tries = clock.now_ns(), 0
    deadline = t0 + round(wait_s * 1e9)
    while True:
        tries, started = tries + 1, clock.now_ns()
        try:
            camera = opener()
            break
        except Exception as exc:  # Ctrl+C (not an Exception) is an interrupt, never a failed try
            if wait_s <= 0 or not _away(exc):
                raise
            last, now = _words(exc), clock.now_ns()
            if tries == 1:  # what to check: the refusal's own fix (the camera's connect text, Power Save named)
                check = exc.fix
                emit("camera_dropout", wait_s=wait_s,
                     text=f"THE CAMERA DOES NOT ANSWER as the run opens it: {last}. The run waits up to {wait_s:g} s "
                          f"for it and tries again every {RETRY_S:g} s; no record exists yet. Check now: {check} Do "
                          "not close K-DIC." + (f" {how_to_stop}" if how_to_stop else ""))
            if now >= deadline:
                raise _not_back(exc, wait_s, tries) from None
            if tries % SAY_EVERY == 0:
                emit("camera_waiting", text=f"still waiting for the camera: {(now - t0) / 1e9:.0f} s of {wait_s:g} s; "
                                            f"the last answer: {last}")
            if _ended(clock, stop, min(RETRY_S, (deadline - now) / 1e9)):
                raise refuse("R-STOP", f"the run was stopped while it waited for the camera at the open ({tries} "
                                       f"tries; the last answer: {last}); no record was made") from None
    if tries > 1:
        emit("camera_back", tries=tries, away_ns=started - t0,
             text=f"the camera answers after {(started - t0) / 1e9:.1f} s ({tries} tries); the run goes on with its "
                  "check")
    return camera


def waiter(plan: Any, clock: ck.HostClock, on_event: Callable[[RunEvent], None]) -> Callable[[Callable[[], Any]], Any]:
    """The ``camera_open`` of ``devopen.open_devices`` for a run: the plan's wait, the events to ``on_event``."""
    wait = DEFAULT_WAIT_S if plan.camera_reconnect_wait_s is None else float(plan.camera_reconnect_wait_s)

    def emit(kind: str, **data: Any) -> None:
        on_event(RunEvent(kind, clock.now_ns(), data))
    return lambda opener: wait_for(opener, clock, wait, emit, how_to_stop=CTRL_C)
