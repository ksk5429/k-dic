# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The camera drop-outs in the window (ACQ-GUI c; X5-DROP; ACQ-FIX 6 did the command line).

The open of a run on the worker thread waits for a camera that is away as `kdic-acquire run` does (``openwait``):
the plan's camera_reconnect_wait_s (120 s unset, 0 = refused at once), a try every 2 s, the core's sentences as the
run's events (the window's Stop ends the wait, R-STOP; it names no Ctrl+C). Waited for: a camera not found or not
opened (R-DEVICE), and a camera this PC does not list (the a7 II off or asleep: its probe says no_device, which the
window refused at once before), so the operator can wake it. Everything else is refused at once, as before.

The plan step's Check runs on the GUI thread and never waits: a camera that is away is refused at once, its refusal
marked ``camera_away`` with the plan's wait, so that Acquire can start the run that waits for it. A drop-out's
missed photos (``missed``) go into the window's end message. Qt-free."""
from __future__ import annotations

import threading
from typing import Any, Callable

from kdic_acquire import dropout, openwait
from kdic_acquire.refusal import Refusal
from kdic_acquire.refusal import refuse as core_refuse
from kdic_acquire.run import RunEvent

NOT_LISTED = "no_device"  # the availability state of a camera the PC does not list (registry probe)


def wait_s(plan: Any) -> float:
    return dropout.DEFAULT_WAIT_S if plan.camera_reconnect_wait_s is None else float(plan.camera_reconnect_wait_s)


def _away(exc: BaseException) -> bool:
    """As `openwait`: a camera not found or not opened, never two bodies (R-DEVICE with cameras_found)."""
    return isinstance(exc, Refusal) and exc.rule_id in openwait.WAITED and "cameras_found" not in exc.details


def _once(availability: Callable[[Any], Any], info: Any, opener: Callable[[], Any]) -> Callable[[], Any]:
    """One try of the camera's open; a camera the PC does not list is refused as one not found (R-DEVICE)."""
    def attempt() -> Any:
        a = availability(info)
        if a.state == NOT_LISTED:
            raise core_refuse("R-DEVICE", a.message, fix=a.fix)
        return opener()
    return attempt


def camera_open(availability: Callable[[Any], Any], info: Any, plan: Any, clock: Any, *,
                on_event: Callable[[Any], None] | None = None,
                stop: threading.Event | None = None) -> Callable[[Callable[[], Any]], Any]:
    """The ``camera_open`` of ``run.open_devices``. With ``on_event`` (a run): waited for, the sentences as core
    RunEvents to ``on_event``, ``stop`` ends the wait. Without (the Check): refused at once, a camera away marked."""
    wait = wait_s(plan)

    def opened(opener: Callable[[], Any]) -> Any:
        attempt = _once(availability, info, opener)
        if on_event is None:
            try:
                return attempt()
            except Refusal as r:
                if not _away(r):
                    raise
                raise Refusal(r.rule_id, r.cause, r.fix, r.next, dict(r.details, camera_away=True,
                                                                     wait_s=wait)) from None

        def emit(kind: str, **data: Any) -> None:
            on_event(RunEvent(kind, clock.now_ns(), data))
        return openwait.wait_for(attempt, clock, wait, emit, stop=stop)
    return opened


def missed(images: list[dict]) -> tuple[dict, ...]:
    """The photos a run recorded as missed in a camera drop-out: frame, step and the record's reason."""
    return tuple({"frame_index": r["frame_index"], "step": r.get("step_label"), "reason": r.get("reason")}
                 for r in images if "missed" in r)
