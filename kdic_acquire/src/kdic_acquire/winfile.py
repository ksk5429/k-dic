"""Windows file-handle probes for records (review R2, CW1). A probe never disturbs a writer: it shares read and
delete, so the writer's own reads, renames and deletes go on while a probe is open. ``open_for_writing`` asks for
read access and denies only writers, so it fails when another handle may write the file (or denies readers).
``lock_held`` asks for delete access with full sharing, so it fails when a holder denies deletion, as the writer's
lock file, opened with Python's ``open`` (share read and write, not delete), does. Off Windows both report False.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

GENERIC_READ = 0x80000000
DELETE = 0x00010000
SHARE_READ, SHARE_WRITE, SHARE_DELETE = 0x1, 0x2, 0x4
PROBE_ACCESS, PROBE_SHARE = GENERIC_READ, SHARE_READ | SHARE_DELETE
LOCK_ACCESS, LOCK_SHARE = DELETE, SHARE_READ | SHARE_WRITE | SHARE_DELETE
OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL = 3, 0x80
ERROR_SHARING_VIOLATION = 32


def _k32():
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                wintypes.DWORD, wintypes.HANDLE)
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    return k32, ctypes


@contextmanager
def held(path: Path | str, access: int, share: int) -> Iterator[None]:
    """Hold one handle on an existing file for the time of the block (OSError with the Windows error otherwise)."""
    k32, ctypes = _k32()
    handle = k32.CreateFileW(str(path), access, share, None, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        err = ctypes.get_last_error()
        raise OSError(None, ctypes.FormatError(err), str(path), err)
    try:
        yield
    finally:
        k32.CloseHandle(handle)


def _refused(path: Path | str, access: int, share: int) -> bool:
    if os.name != "nt":
        return False
    try:
        with held(path, access, share):
            return False
    except OSError as exc:
        return exc.winerror == ERROR_SHARING_VIOLATION


def open_for_writing(path: Path | str) -> bool:
    """True when another handle may write the file (it may still be being written)."""
    return _refused(path, PROBE_ACCESS, PROBE_SHARE)


def lock_held(path: Path | str) -> bool:
    """True when a live writer holds this lock file open."""
    return _refused(path, LOCK_ACCESS, LOCK_SHARE)
