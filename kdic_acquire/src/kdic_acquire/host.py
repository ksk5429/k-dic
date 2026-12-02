"""What the PC has: free disk on the records drive and the power state (FR-003, FR-019). Read-only."""
from __future__ import annotations

import ctypes
import shutil
import sys
from pathlib import Path


def disk_free(path: Path | str) -> int:
    """Free bytes on the drive of ``path`` (the nearest existing folder above it)."""
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    return int(shutil.disk_usage(p).free)


class _PowerStatus(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]


def power_state() -> dict:
    """The PC's power line and battery (Windows GetSystemPowerStatus); "unknown" where not available."""
    if sys.platform != "win32":
        return {"ac_line": "unknown", "battery_pct": None}
    st = _PowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
        return {"ac_line": "unknown", "battery_pct": None}
    line = {0: "offline", 1: "online"}.get(st.ACLineStatus, "unknown")
    pct = None if st.BatteryLifePercent == 255 else int(st.BatteryLifePercent)
    return {"ac_line": line, "battery_pct": pct}
