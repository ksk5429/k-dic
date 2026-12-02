"""The author's approvals for driving outputs on real lab hardware (lane hardware rule; review R1, B2).

An approval is never a run-plan field or a device option: a plan file is ordinary user input. Only the lead edits
this table, after the author decides, naming the decision (for example ``"ni_usb6212": "D-64b"``), and an entry lands
only after the device's supervised bring-up has passed. Settings writes on a camera have their own key,
``<backend id>_settings`` (``sony_a7ii_settings``), so releases and writes land apart. ``tests/test_sa2_bringup.py``
(its first test) names the passing record of the a7 II entries; ``tests/test_approval_d69c.py`` fails if the DAQ's
D-69c entry appears before its own bring-up passes (D-77b).
"""
from __future__ import annotations

from types import MappingProxyType

REAL_DEVICE_OUTPUTS = MappingProxyType({  # backend id -> the author's decision id
    # D-69b (2026-10-26): shutter releases on the real a7 II. Landed by D-77a after the supervised SA2 bring-up passed
    # at the bench (the SA2 bring-up record and its first series).
    "sony_a7ii": "D-69b",
    # D-70a (2026-10-26): settings writes on the real a7 II (settable properties, allowed values, the plan's own
    # settings, each read back); landed by D-77a, its D-70c condition met by the same SA2 record.
    "sony_a7ii_settings": "D-70a",
    # Not "ni_usb6212" (D-69c, DO writes on port1/line0 for the clock tie): it stays out until the tie bring-up passes
    # (D-77b; at the bench the tie wiring did not reach ai7).
})


def real_device_outputs(backend_id: str) -> str | None:
    """The author's decision that allows outputs on this backend's real device, or None."""
    return REAL_DEVICE_OUTPUTS.get(backend_id)
