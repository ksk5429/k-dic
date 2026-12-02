"""The a7 II connected again after a drop-out (X5-DROP, D-167f), and what its operator is told about power.

``reconnect`` is ``A7iiCamera.reconnect``: the link that was cut is closed (nothing is sent on a lost link; a link
that still answers is first sent PriorityMode 0, as at the end of a session), the body is found again by
its hardware id through the camera's own ``reopen`` (so every operation still passes K-DIC's PTP guard, with the same
settings writes allowed and no other), GetDeviceInfo must name the same body (model and serial number; the serial
number is compared, never written into a text), and the Sony handshake and the settle rule are run again. Nothing
else is sent: no setting is written again, so a body that came back with other settings is refused by the gate before
the next photo (R-PLAN), as on any photo. While Windows does not list the body the open refuses (R-DEVICE), as it did
on 11 Nov 2026; the run's wait (``kdic_acquire.dropout``) tries again.

The facts in ``NOTES`` are the lab's own bench notes of 23 Oct 2026 (camera_lab/CAMERA_CONTROL_OPTIONS.md): in PC
Remote the body used about 32 to 40 % of its battery per hour, and it does not charge over USB while it is on. The
return of the real body after power save, a battery change or a cable put back is not yet confirmed at the bench
(this unit was built on the recorded fake transport only).
"""
from __future__ import annotations

import contextlib
from typing import Any

from ..refusal import refuse
from . import ptp

NOTES = {
    "power": ("the body does not charge over USB while it is switched on, and in PC Remote it used about 32 to 40 % "
              "of its battery per hour at the bench (23 Oct 2026), so use a full battery or the mains adapter for a "
              "long series; set Power Save Start Time (the body's Setup menu) long, for example 30 min, so that the "
              "body does not switch itself off between photos"),
    "dropout": ("the camera is switched on (its Power Save Start Time may have switched it off: wake it, or switch "
                "it off and on); "
                "its battery is not empty (the body does not charge over USB while it is on); the USB cable is "
                "seated at both ends; MENU > Setup > USB Connection is PC Remote; no other program uses the camera"),
    "drain_pct_per_hour": (32, 40),
    "battery_floor_pct": 10,  # a release is refused below it (R-POWER)
}
OTHER_BODY_FIX = ("Connect the camera body this run started with (switch any other body off or unplug it); the run "
                  "keeps trying until its wait is over.")


def reconnect(cam: Any) -> None:
    """Open ``cam``'s link again and make it ready for the next photo; raises (a Refusal or DeviceLost) while that is
    not possible, leaving the camera not ready and its old link closed."""
    if cam.reopen is None:
        raise refuse("R-CAP", f"{cam.identity.model}: this connection was handed to K-DIC ready-made and cannot be "
                              "opened again")
    if cam._priority_taken and not cam.link_lost and cam._release_priority()["released"]:
        cam._priority_taken = False  # a link that still answers was sent PriorityMode 0, as at a session's end
    with contextlib.suppress(Exception):  # the link that was cut: usually gone already
        cam.t.close()
    cam.ready, cam.link_lost = False, True  # until the new link answers, a close() sends nothing
    cam.t = cam.reopen()  # R-DEVICE while Windows does not list the body, R-LOCK for a hung session
    info = ptp.parse_device_info(cam._tx("GetDeviceInfo after a drop-out", ptp.GET_DEVICE_INFO, read=True).data)
    same = all(info[key] == cam.device_info[key] for key in ("Manufacturer", "Model", "SerialNumber"))
    if not same:
        with contextlib.suppress(Exception):
            cam.t.close()
        cam.link_lost = True
        raise refuse("R-DEVICE", "the camera body that answered is not the one this run started with (its model or "
                                 "serial number differs); one record holds the photos of one body",
                     fix=OTHER_BODY_FIX)
    cam._priority_taken, cam.priority_release = False, None  # a new session: its own handshake and its own end
    cam.open_session()
