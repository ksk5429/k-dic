"""The NI USB-6212's USB id as Windows lists it (session 66's kit review N2, checked by the lead on the lab PC,
2026-10-29). The 6212 first enumerates as its USB firmware loader, VID_3923&PID_7269; after the firmware load the
running device is VID_3923&PID_7339 ("USB-6212"), its instance id ending in the serial number. A bring-up record reads
the running id from the Windows device list of present USB devices (an enumeration by the configuration manager; no
device is opened), or names the device by nidaqmx's product type when the list does not show it. Only the bare
VID and PID are kept: no serial number reaches a record's README or this module's words."""
from __future__ import annotations

import re
from typing import Callable

LOADER_ID = "VID_3923&PID_7269"   # the 6212's USB firmware loader, before its firmware is loaded
RUNNING_ID = "VID_3923&PID_7339"  # the running USB-6212, after the firmware load
_NI_ID = re.compile(r"^USB\\(VID_3923&PID_[0-9A-F]{4})(?:[&\\]|$)", re.IGNORECASE)
_PRESENT_USB = 0x1 | 0x100  # CM_GETIDLIST_FILTER_ENUMERATOR | CM_GETIDLIST_FILTER_PRESENT
LIST_SOURCE = "the Windows device list of present USB devices"


def present_usb_ids() -> list[str]:
    """The instance ids of the USB devices Windows lists as present (CfgMgr32; an enumeration, nothing opened)."""
    import ctypes
    from ctypes import wintypes

    try:
        cfg = ctypes.WinDLL("cfgmgr32")
    except (AttributeError, OSError) as exc:  # not Windows, or no configuration manager
        raise OSError(f"no Windows configuration manager ({exc})") from None
    size = wintypes.ULONG()
    rc = cfg.CM_Get_Device_ID_List_SizeW(ctypes.byref(size), ctypes.c_wchar_p("USB"), wintypes.ULONG(_PRESENT_USB))
    if rc != 0:
        raise OSError(f"CM_Get_Device_ID_List_SizeW returned {rc}")
    buf = ctypes.create_unicode_buffer(size.value + 1)
    rc = cfg.CM_Get_Device_ID_ListW(ctypes.c_wchar_p("USB"), buf, wintypes.ULONG(size.value),
                                    wintypes.ULONG(_PRESENT_USB))
    if rc != 0:  # 26 (CR_BUFFER_SMALL): a device arrived between the two calls
        raise OSError(f"CM_Get_Device_ID_ListW returned {rc}")
    return [s for s in buf[: size.value].split("\0") if s]


def read(product_type: str, lister: Callable[[], list[str]] | None = None) -> dict:
    """The running 6212's USB id from the device list, or None with the source saying why and naming nidaqmx's
    product type. ``lister`` stands in for :func:`present_usb_ids` (tests)."""
    try:
        ids = (lister or present_usb_ids)()
    except OSError as exc:
        return {"usb_id": None, "product_type": product_type,
                "source": f"nidaqmx's product type {product_type}; {LIST_SOURCE} was not read ({exc})"}
    seen = sorted({m.group(1).upper() for m in map(_NI_ID.match, ids) if m})
    if RUNNING_ID in seen:
        return {"usb_id": RUNNING_ID, "product_type": product_type, "source": LIST_SOURCE}
    shows = f"shows only the NI ids {', '.join(seen)}" if seen else "shows no NI USB device"
    return {"usb_id": None, "product_type": product_type,
            "source": f"nidaqmx's product type {product_type}; {LIST_SOURCE} {shows}"}


def readme_words(reading: dict) -> str:
    """The README's device words: what was read, then both ids the 6212 is listed as."""
    got = (f"USB id {reading['usb_id']} (read from {reading['source']})" if reading["usb_id"]
           else f"USB id not read ({reading['source']})")
    return (f"{got}; the NI USB-6212 is listed as {LOADER_ID} (its USB firmware loader) until its firmware is "
            f"loaded, then as {RUNNING_ID} (the running device)")
