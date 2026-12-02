# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""How a device session of the adapter ends, in words: the camera's line when it was not given back its buttons
(PriorityMode 0, audit GA-06), the notes the core adds to an error, and the fix of a device that stopped answering
(the camera's own, audit GA-14). Qt-free; no device is touched here."""
from __future__ import annotations

import dataclasses
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from kdic_acquire.refusal import CAMERA_CONNECT_FIX

from kdic_gui.acquire import port


def camera_note(camera: Any) -> str | None:
    """The camera's line when PriorityMode 0 could not be sent or was not answered OK at the session's end, as
    `kdic-acquire run` prints it (bench 2026-10-26); None when the body was told or nothing was taken."""
    note = getattr(camera, "priority_release", None)
    return f"camera: {note['text']}" if isinstance(note, dict) and not note.get("released") else None


def lost_fix(exc: BaseException, infos: tuple) -> str | None:
    """The camera's own fix when the device that stopped answering is the camera: the only device of `infos`, or the
    one the error names; None gives R-DEVICE's catalogue fix (the 6212's cable)."""
    text = str(exc)
    cams = [i for i in infos if i.kind == "camera"]
    daqs = [i for i in infos if i.kind == "daq"]
    named = any(i.model in text for i in cams) and not any(i.model in text for i in daqs)
    return CAMERA_CONNECT_FIX if cams and (not daqs or named) else None


def notes(exc: BaseException) -> str:
    """An error's notes (the core adds the camera's line as one: run.open_devices, A7iiCamera.close)."""
    return "".join(f" {n}" for n in getattr(exc, "__notes__", ()))


def with_cause(exc: port.AcquireRefused, extra: str) -> port.AcquireRefused:
    if not extra or extra.strip() in exc.refusal.cause:
        return exc
    return port.AcquireRefused(dataclasses.replace(exc.refusal, cause=f"{exc.refusal.cause}{extra}"))


@contextmanager
def closed_after(close: Callable[[], None], camera: Any) -> Iterator[None]:
    """Run `close` after the block; a refusal or an error that ends the block keeps the camera's release line."""
    try:
        yield
    except port.AcquireRefused as exc:
        close()
        note = camera_note(camera)
        raise with_cause(exc, f" {note}" if note else "") from None
    except BaseException as exc:
        close()
        note = camera_note(camera)
        if note and note not in getattr(exc, "__notes__", ()):
            exc.add_note(note)
        raise
    close()
