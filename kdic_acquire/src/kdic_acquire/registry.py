"""Backend discovery on one entry-point group, ``kdic_acquire.backends`` (D-59a; MUTATION14 section 0.1 item 5).

Each entry point is a zero-argument callable returning a ``BackendInfo``. A plug-in that fails to load is reported by
``discovery_problems()`` and left out; it never stops the others. Models not in this build are listed so the GUI can
show them as "not in this build" (FR-007).
"""
from __future__ import annotations

import importlib.metadata as md
import threading

from .devices import BackendInfo, NotInBuild

ENTRY_POINT_GROUP = "kdic_acquire.backends"

NOT_IN_BUILD = (
    NotInBuild("camera", "Canon EOS R7", "session 56's capture tool; not part of Lab Release 1.0 (D-48c)"),
    NotInBuild("camera", "machine-vision cameras", "after a purchase (HW-1)"),
    NotInBuild("daq", "HBM QuantumX", "later (D-48b)"),
    NotInBuild("motion", "DJI RS 2 gimbal telemetry", "a later, separate spec; motion is session 60's (D-50c)"),
)

_lock = threading.Lock()
_extra: dict[str, BackendInfo] = {}
_problems: list[str] = []


def discover() -> list[BackendInfo]:
    """Every backend found by entry point, plus any registered at run time (tests, GUI previews)."""
    found: dict[str, BackendInfo] = {}
    problems: list[str] = []
    for ep in md.entry_points(group=ENTRY_POINT_GROUP):
        try:
            info = ep.load()()
            if not isinstance(info, BackendInfo):
                raise TypeError(f"returned {type(info).__name__}, not BackendInfo")
            if info.backend_id != ep.name:
                raise ValueError(f"entry point name {ep.name!r} differs from backend id {info.backend_id!r}")
            found[info.backend_id] = info
        except Exception as exc:  # a broken plug-in is reported, never fatal to the others
            problems.append(f"{ep.name} ({ep.value}): {type(exc).__name__}: {exc}")
    with _lock:
        found.update(_extra)
        _problems[:] = problems
    return sorted(found.values(), key=lambda b: (b.kind, b.backend_id))


def discovery_problems() -> list[str]:
    discover()
    with _lock:
        return list(_problems)


def backends(kind: str | None = None) -> list[BackendInfo]:
    return [b for b in discover() if kind is None or b.kind == kind]


def get(backend_id: str) -> BackendInfo:
    for b in discover():
        if b.backend_id == backend_id:
            return b
    raise KeyError(f"no backend {backend_id!r}; known: {', '.join(b.backend_id for b in discover())}")


def register(info: BackendInfo) -> None:
    with _lock:
        _extra[info.backend_id] = info


def unregister(backend_id: str) -> None:
    with _lock:
        _extra.pop(backend_id, None)


def not_in_build() -> tuple[NotInBuild, ...]:
    return NOT_IN_BUILD
