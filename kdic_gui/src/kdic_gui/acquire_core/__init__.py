# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The acquisition core behind the Acquire screens: the adapter from `kdic_gui.acquire.port` to kdic_acquire's public
API (spec 002 T018; contract kdic_acquire_api.md §3a), in `adapter` and `convert`.

The one kdic_gui package that imports kdic_acquire beyond `kdic_acquire.verify` (the screens reach the core through
the port only, rule B11). `core_missing()` says whether this build has kdic_acquire, so that
`kdic_gui.acquire.backend` falls back to UnavailableBackend only in a build without it. Qt-free; importing this
package imports nothing of kdic_acquire."""
from __future__ import annotations

import importlib


def core_missing() -> str | None:
    """None when kdic_acquire imports in this build; otherwise why not, in words."""
    try:
        importlib.import_module("kdic_acquire")
    except ImportError as exc:
        return f"the acquisition core (kdic_acquire) is not in this build ({type(exc).__name__}: {exc})"
    return None


def core_version() -> str | None:
    """kdic_acquire's version (each record's producer, audit GA-16), or None in a build without it."""
    if core_missing() is not None:
        return None
    import kdic_acquire  # noqa: PLC0415
    return kdic_acquire.__version__


def make_backend(**kw):
    """The port on kdic_acquire (`adapter.KdicAcquireBackend`); kw: root_policy, clock (tests)."""
    from kdic_gui.acquire_core.adapter import KdicAcquireBackend  # noqa: PLC0415
    return KdicAcquireBackend(**kw)


DEVICE_PACKAGES = ("nidaqmx", "comtypes")  # the NI USB-6212's and the a7 II's (WPD) Python packages


def describe() -> dict:
    """What the Acquire tab gets in this build, found without touching a device (`kdic-gui --smoke`, T018): the
    backend the screens get, kdic_acquire's version, its plug-ins and any that failed to load, and the device
    packages, imported (nidaqmx reads its own version from its metadata at import; no driver DLL is loaded)."""
    import importlib.metadata as md  # noqa: PLC0415

    from kdic_gui.acquire.backend import resolve_backend  # noqa: PLC0415
    out: dict = {"screens_get": type(resolve_backend(env={})).__name__}
    missing = core_missing()
    if missing is not None:
        return {**out, "missing": missing}
    from kdic_acquire import registry  # noqa: PLC0415
    out.update(kdic_acquire=md.version("kdic-acquire"), backends=sorted(b.backend_id for b in registry.discover()),
               problems=registry.discovery_problems())
    for name in DEVICE_PACKAGES:
        try:  # the import is the check; the version is the one the module states (comtypes never reads metadata)
            out[name] = str(getattr(importlib.import_module(name), "__version__", None) or md.version(name))
        except ImportError as exc:  # PackageNotFoundError too: nidaqmx reads its metadata at import
            out[name] = f"missing ({type(exc).__name__}: {exc})"
    return out
