"""The Sony a7 II (ILCE-7M2) camera plug-in: PC Remote PTP over the stock WPD driver (D-41, D-45).

The flow is 53's camera-lab route that delivered whole uncompressed ARWs on the lab's body (capture_once,
2026-10-23): open, GetDeviceInfo, the Sony handshake (its only settings write is PriorityMode 0xD25A = 1), the settle
rule (ISO, shutter and F-number non-zero and two consecutive 0x9209 reads equal), then per image: the camera memory
must be empty (0xD215 < 0x8000), one release (0x9207 D2C1 = 2, D2C2 = 2, D2C2 = 1, D2C1 = 1; no fallback release),
0xD215 polled until >= 0x8000, GetObjectInfo and GetObject on 0xFFFFC001. Every PTP operation and every poll is
bracketed on host_mono. Nothing on the card is deleted, no firmware is touched. The file is identified by its camera
file name, size and sha256, never by the handle 0xFFFFC001.

Settings writes (author D-70a, spec 001 FR-013a): ``write_settings`` writes only the settings a plan names, only where
the camera declares the property settable and only to values it lists as allowed, each read back (``sony.writes``);
any refused write or differing read-back refuses the run before its first image. Every connection to the real body
passes ``sony.guard.GuardedTransport``, which sends nothing else (never a delete, format, firmware or storage
operation, another property or another value).

Releases and settings writes on the real body need the author's go-ahead in ``kdic_acquire.approvals`` (D-69b for
releases, D-70a for writes; landed after SA2 passed at the bench, D-77); it is never a plan or device option.
Every capability stays UNVERIFIED until the lead enters the SA2 record as its evidence. ``identify`` (``kdic-acquire
check``, FR-009) only reads GetDeviceInfo: no handshake, so no PriorityMode write.

Bench fixes (2026-10-26). ``close`` (at the end of every session, and when opening fails after the handshake) first
sends PriorityMode 0xD25A = 0 (libgphoto2's 'Camera' value) where the link still answers; whether this frees the
body's buttons is to be confirmed at the bench. After a lost link nothing is sent, and ``priority_release`` and the
error say to switch the camera off and on. A WPD session
that Windows reports hung (E_WPD_DEVICE_IS_HUNG; Windows Photos held it at the bench) is refused R-LOCK while the
session opens, and ends a run as the device lost, both with the hang named and its fix.
"""
from __future__ import annotations

import struct
from typing import Any, Callable

from .. import __version__, approvals
from .. import clock as ck
from ..devices import (Availability, BackendInfo, Capability, Capture, ChecklistItem, DeviceIdentity, DeviceLost,
                       FileCheck, Reading, Status)
from ..refusal import (CAMERA_CONNECT_FIX, CAMERA_CONTROL_LOST, CAMERA_HUNG_FIX, CAMERA_MEMORY_FIX, CAMERA_OUTPUT_FIX,
                       refuse)
from . import arw, interval, ptp, relink
from .wpd import E_WPD_DEVICE_IS_HUNG, hung_cause

BACKEND_ID = "sony_a7ii"
MODEL = "Sony a7 II (ILCE-7M2)"
HARDWARE_ID = "vid_054c&pid_0a6a"
OBJECT_BUDGET_S = 20.0  # plus the shutter time, as capture_once
SETTLE_S, POLL_S = 6.0, 0.1
CYCLE = (4.4, "planning value: 4.35-4.40 s per RAW measured at 1/20 s over USB (DESIGN_UX J1); not yet measured "
              "on this set-up")
BYTES_PER_ARW = 49_100_000  # 49,033,728-49,078,784 B measured on the lab's body (A7II_PYTHON_USB)
CHECKLIST = (
    ChecklistItem("raw_type", "RAW File Type: Uncompressed (no PTP property; the first ARW proves it)",
                  "MENU > Camera Settings > RAW File Type (Help Guide p. 86)"),
    ChecklistItem("steadyshot", "SteadyShot: Off on a tripod (no PTP property)",
                  "MENU > Camera Settings > SteadyShot (Help Guide pp. 158-160)"),
    ChecklistItem("long_exposure_nr", "Long Exposure NR: Off (it drops RAW to 12 bits; the first ARW proves it)",
                  "MENU > Camera Settings > Long Exposure NR (Help Guide pp. 160-161)"),
)
ABILITIES = ("settings_readback:0x9209", "settings_write:0x9205", "release:s1_s2_pc_remote", "transfer:getobject",
             "time_stamp:command_issued", "time_stamp:ready_observed", "time_stamp:transfer_end",
             "file:arw_uncompressed_14bit", "per_file_check")
POWER_UNKNOWN = ("the camera battery level could not be read (0xD218 not known), so the 10 % battery check was not "
                 "made")  # audit 2, ACQ-SONY-6: an unknown level is said, never read as 0 %
SETTINGS_APPROVAL = f"{BACKEND_ID}_settings"  # kdic_acquire.approvals key for settings writes (D-70a)
PRIORITY_0 = "PriorityMode 0xD25A = 0 (libgphoto2's 'Camera' value)"  # sent at the end of a session (bench fix b)


def probe(lister: Callable[[], list[str]] | None = None) -> Availability:
    """From the WPD device list only, matched by hardware id; no device is opened (FR-003)."""
    try:
        from . import wpd
        ids = (lister or wpd.list_device_ids)()
    except ImportError as exc:
        return Availability("package_missing", f"{MODEL}: the WPD route is not in this build ({exc})")
    except Exception as exc:  # the WPD service itself did not answer
        return Availability("error", f"{MODEL}: the Windows device list could not be read ({exc})")
    if any(HARDWARE_ID in i.lower() for i in ids):
        return Availability("ready", f"{MODEL} found ({HARDWARE_ID.upper()})")
    return Availability("no_device", f"{MODEL}: not connected", fix=CAMERA_CONNECT_FIX)


class A7iiCamera:
    reconnect = relink.reconnect  # X5-DROP: the link opened again after a drop-out; the same body is required
    operator_notes = relink.NOTES  # what the operator is told about the body's power (pre-flight, drop-out)

    def __init__(self, clock: ck.HostClock, *, transport: Any = None, full_raster: tuple[int, int] = arw.FULL_RASTER,
                 handshake: bool = True, writes: tuple[str, ...] = ()) -> None:
        self.clock, self.full_raster, self.ready = clock, tuple(full_raster), False
        self.reopen = None  # X5-DROP: how this link is opened again after a drop-out; None for a link handed in
        if transport is None:  # the real body: found by its hardware id, every operation through the guard, which
            # lets a settings write through only for ``writes`` (a run's camera_writes; none by default)
            from . import wpd
            from .guard import GuardedTransport
            codes = frozenset(ptp.SETTINGS[n].code for n in writes if n in ptp.SETTINGS)
            self.reopen = lambda: GuardedTransport(wpd.open_by_hardware_id(HARDWARE_ID), clock, writes=codes)
            transport = self.reopen()
        self.t = transport
        self.spans: list[dict] = []
        self.link_lost, self._priority_taken = False, False  # the last operation's link; the handshake's 0xD25A = 1
        self.priority_release: dict | None = None  # set once by release_priority (close)
        try:
            info = ptp.parse_device_info(self._tx("GetDeviceInfo", ptp.GET_DEVICE_INFO, read=True).data)
            self.device_info = info  # holds the serial number: it goes into records only, never into a listing
            self.identity = DeviceIdentity("camera", BACKEND_ID, MODEL, info["SerialNumber"] or "not available",
                                           firmware=info["DeviceVersion"] or "not available",
                                           driver="WPD MTP pass-through (stock WUDFWpdMtp)",
                                           simulated=bool(getattr(transport, "simulated", False)), token="a7ii",
                                           extra={"manufacturer": info["Manufacturer"], "model_string": info["Model"]})
            if handshake:
                self.open_session()
        except BaseException as exc:  # PriorityMode 0 where the link answers, and the connection closed
            self.close(exc)
            raise

    def open_session(self) -> None:
        """The Sony handshake (its only settings write: PriorityMode 0xD25A = 1, which PC Remote control needs) and
        the settle rule; after it the camera reads its settings and releases. ``identify`` never calls it."""
        self._handshake()
        self._props, self._bracket = self._settled()
        self.ready = True

    def _require_ready(self) -> None:
        if not self.ready:
            raise refuse("R-STATE", f"{MODEL} was opened to identify it only (no handshake); open it for a run")

    # ---- transport -----------------------------------------------------------------------------------------
    def _tx(self, name: str, opcode: int, params: tuple = (), data_out: bytes | None = None,
            read: bool = False) -> ptp.Reply:
        try:
            b = ck.bracket(self.clock, self.t.transaction, opcode, params, data_out, read)
        except ck.BracketedError as exc:
            cause = exc.__cause__
            if isinstance(cause, (ConnectionError, OSError)):
                self.link_lost = True
                raise self._lost(name, cause) from cause
            raise
        self.link_lost = False
        self.last = b
        self.spans.append(b.entry(name))
        return b.result

    def _lost(self, name: str, cause: BaseException) -> Exception:
        """A failed WPD call. A hung session is named with its fix: refused (R-LOCK) while the session opens, the
        device lost in a run (an image may be under way); any other failure is the device lost."""
        if getattr(cause, "hresult", None) == E_WPD_DEVICE_IS_HUNG:
            text = f"{MODEL}: {hung_cause(name)}"
            return refuse("R-LOCK", text, fix=CAMERA_HUNG_FIX) if not self.ready else DeviceLost(
                f"{text}. Fix: {CAMERA_HUNG_FIX}")
        return DeviceLost(f"{MODEL} stopped answering during {name}: {cause}; {CAMERA_CONTROL_LOST}")

    def _ok(self, rep: ptp.Reply, what: str) -> ptp.Reply:
        if rep.code != ptp.OK:
            raise DeviceLost(f"{MODEL}: {what} answered 0x{rep.code:04X}")
        return rep

    def _handshake(self) -> None:
        for phase in (1, 2):
            self._ok(self._tx(f"SDIO_Connect {phase}", ptp.SDIO_CONNECT, (phase, 0, 0), read=True), "SDIO_Connect")
        for _ in range(5):
            rep = self._ok(self._tx("SDIO_GetExtDeviceInfo", ptp.SDIO_GET_EXT_INFO, (0xC8,), read=True), "0x9202")
            if rep.data:
                break
            self.clock.sleep_ns(200_000_000)
        self._ok(self._tx("SDIO_Connect 3", ptp.SDIO_CONNECT, (3, 0, 0), read=True), "SDIO_Connect")
        self._priority_taken = True  # from here on close() sends PriorityMode 0, whatever the answer
        self._ok(self._tx("PriorityMode 0xD25A = 1", ptp.SDIO_SET_EXT_PROP, (ptp.PRIORITY,),
                          data_out=struct.pack("<b", ptp.PRIORITY_PC)), "0x9205")

    def _read_props(self, name: str = "GetAllExtDevicePropInfo") -> tuple[dict, ck.Bracket]:
        rep = self._ok(self._tx(name, ptp.SDIO_GET_ALL_PROPS, read=True), "0x9209")
        self.last_props_reply = rep.data or b""  # the camera's own bytes, for a record's descriptor listing
        return ptp.parse_all_props(self.last_props_reply), self.last

    @property
    def settled_props(self) -> dict[int, dict]:
        """The descriptors of the last settled read (``read_settings``)."""
        return dict(self._props)

    def _settled(self) -> tuple[dict, ck.Bracket]:
        watch = ("shutter_s", "f_number", "iso", "quality", "drive", "aspect", "focus_mode")
        prev, t0 = None, self.clock.now_ns()
        while True:
            props, b = self._read_props()
            ks = ptp.key_settings(props)
            cur = tuple(ks[k] for k in watch)
            if ks["shutter_s"] and ks["f_number"] and ks["iso"] and cur == prev:
                return props, b
            if (self.clock.now_ns() - t0) / 1e9 > SETTLE_S:
                raise DeviceLost(f"{MODEL}: the settings did not settle within {SETTLE_S:g} s (0x9209 reads)")
            prev = cur
            self.clock.sleep_ns(int(0.25e9))

    # ---- camera protocol -----------------------------------------------------------------------------------
    def capabilities(self) -> tuple[Capability, ...]:
        if self.identity.simulated:
            return tuple(Capability(n, Status.SIMULATED, note="recorded fake transport") for n in ABILITIES)
        return tuple(Capability(n, Status.UNVERIFIED, note="not yet proven by an SA2 bring-up record")
                     for n in ABILITIES)

    def checklist(self) -> tuple[ChecklistItem, ...]:
        return CHECKLIST

    def read_settings(self) -> dict[str, Reading]:
        self._require_ready()
        self._props, self._bracket = self._settled()
        ks = ptp.key_settings(self._props)
        return {k: Reading(ks[k], "device_property", ptp.TAGS[k], self._bracket.lo, self._bracket.hi)
                for k in ptp.TAGS if ks[k] is not None}

    def descriptors(self, name: str = "GetAllExtDevicePropInfo") -> tuple[dict[int, dict], ck.Bracket]:
        """Every property descriptor the camera reports (one 0x9209 read, no settle), with its host bracket."""
        self._require_ready()
        return self._read_props(name)

    def settings_write_permitted(self) -> tuple[bool, str]:
        """Whether this build may write settings on this body (D-70a; asked before anything is sent)."""
        if self.identity.simulated:
            return True, "recorded fake transport (simulated)"
        decision = approvals.real_device_outputs(SETTINGS_APPROVAL)
        if decision:
            return True, f"the author's go-ahead {decision}"
        return False, ("a settings write on the real a7 II waits for the author's go-ahead (D-70a, after the SA2 "
                       "bring-up); this build only reads the settings")

    def write_settings(self, settings: Any, names: tuple[str, ...], *, probe: bool = False,
                       refuse_failures: bool = True, rows_out: list[dict] | None = None) -> tuple[dict, ...]:
        """FR-013a: write the plan's named settings (``settings``: a CameraSettings or a mapping), each read back.
        Refused (R-WRITE) when any write is declined, refused or differs, before any image; the rows are in the
        refusal's details. ``refuse_failures=False`` (the bring-up) returns the rows and leaves the verdict to it.
        ``rows_out`` (the caller's list) receives each row as it is made, so that a write cut short by an error (a
        lost device) stays on record, "interrupted", "not read back", while the error goes on (review r2, W2)."""
        from . import writes
        self._require_ready()
        ok, why = self.settings_write_permitted()
        if not ok:
            raise refuse("R-OUTPUT", why, fix=CAMERA_OUTPUT_FIX)
        planned = dict(settings) if isinstance(settings, dict) else settings.planned()
        rows = writes.Writer(self, rows_out).write(planned, tuple(names), probe=probe)
        bad = writes.failed(rows)
        if bad and refuse_failures:
            raise refuse("R-WRITE", "; ".join(f"{r['setting']} {r['status']}: {r['reason']}" for r in bad),
                         {"writes": rows})
        return tuple(rows)

    def release_permitted(self) -> tuple[bool, str]:
        """Whether this build may release the shutter on this body (asked at check, before any record; CW3)."""
        if self.identity.simulated:
            return True, "recorded fake transport (simulated)"
        decision = approvals.real_device_outputs(BACKEND_ID)
        if decision:
            return True, f"the author's go-ahead {decision}"
        return False, ("a camera release on the real a7 II waits for the author's go-ahead (bring-up SA2); this build "
                       "only reads the camera")

    def _gates(self, ks: dict) -> str | None:
        released, why = self.release_permitted()
        if not released:
            raise refuse("R-OUTPUT", why, fix=CAMERA_OUTPUT_FIX)
        if ks["object_in_memory"] is not None and ks["object_in_memory"] >= 0x8000:
            raise refuse("R-DEVICE", "the camera still holds an image in its memory (0xD215 >= 0x8000); one image "
                                     "at a time", fix=CAMERA_MEMORY_FIX)
        power = self._battery(ks)
        if not ks["shutter_s"] or ks["shutter_s"] > 30:
            raise refuse("R-PLAN", f"the shutter is {'BULB' if not ks['shutter_s'] else ks['shutter_s']} s; plan "
                                   "an exposure of 30 s or less")
        if ks["movie_recording"] not in (None, 0):
            raise refuse("R-PLAN", "the camera is recording a movie")
        return power

    @staticmethod
    def _battery(ks: dict) -> str | None:
        """R-POWER below 10 %; an unknown level is said (POWER_UNKNOWN), never read as 0 % (ACQ-SONY-6)."""
        if ks["battery_pct"] is not None and ks["battery_pct"] < 10:
            raise refuse("R-POWER", f"the camera battery reads {ks['battery_pct']} %")
        return POWER_UNKNOWN if ks["battery_pct"] is None else None

    def power_check(self) -> str | None:
        """The battery at the run's check, before its record is created (lead ruling 115 (b)(1)): one 0x9209 read.
        Each release checks it again, so a battery that runs out during the run still ends it there."""
        self._require_ready()
        props, _ = self._read_props("0x9209 battery at the check")
        self.battery_pct = ptp.key_settings(props)["battery_pct"]  # X5-DROP: the pre-flight line says it
        return self._battery(ptp.key_settings(props))

    def capture(self, frame_index: int) -> Capture:
        self._require_ready()
        props, _ = self._read_props("0x9209 before release")
        ks = ptp.key_settings(props)
        power = self._gates(ks)
        timing: list[dict] = []
        for code, value, event in ((ptp.S1, 2, "s1_down"), (ptp.S2, 2, "command_issued"), (ptp.S2, 1, "s2_up"),
                                   (ptp.S1, 1, "s1_up")):
            self._ok(self._tx(event, ptp.SDIO_CONTROL, (code,), data_out=struct.pack("<H", value)), "0x9207")
            timing.append(self.last.entry(event))
        budget_ns = int((OBJECT_BUDGET_S + ks["shutter_s"]) * 1e9)
        t0 = self.clock.now_ns()
        while True:
            props, b = self._read_props("poll 0xD215")
            timing.append(b.entry("ptp_poll_0xD215"))
            oim = props.get(ptp.OIM, {}).get("current")
            if oim is not None and oim >= 0x8000:
                timing.append(b.entry("ready_observed"))
                break
            if self.clock.now_ns() - t0 > budget_ns:
                raise DeviceLost(f"{MODEL}: no image appeared (0xD215 stayed below 0x8000 for "
                                 f"{budget_ns / 1e9:.1f} s after the release)")
            self.clock.sleep_ns(int(POLL_S * 1e9))
        oi = ptp.parse_object_info(self._ok(self._tx("GetObjectInfo", ptp.GET_OBJECT_INFO, (ptp.SHOT,), read=True),
                                            "GetObjectInfo").data)
        timing.append(self.last.entry("object_info"))
        rep = self._ok(self._tx("GetObject", ptp.GET_OBJECT, (ptp.SHOT,), read=True), "GetObject")
        g = self.last
        timing += [g.entry("transfer_start"), ck.timing_entry("transfer_end", ck.CLOCK_HOST, g.hi, lo=g.lo, hi=g.hi)]
        data = rep.data or b""
        if len(data) != oi["ObjectCompressedSize"]:
            raise DeviceLost(f"{MODEL}: incomplete transfer ({len(data)} of {oi['ObjectCompressedSize']} B)")
        head = arw.check(data, self.full_raster).details
        return Capture(data, oi["Filename"] or "not available", ".ARW", "image/x-sony-arw",
                       head.get("width") or 0, head.get("height") or 0, timing=tuple(timing),
                       camera_counter="not available",
                       meta={"object_info": {k: oi[k] for k in ("ObjectFormat", "ObjectCompressedSize", "Filename",
                                                                "CaptureDate", "StorageID", "ParentObject")},
                             "settings_before_release": ks, **({"power_gate": power} if power else {})})

    def check_file(self, data: bytes) -> FileCheck:
        return arw.check(data, self.full_raster)

    def cycle_s(self) -> tuple[float, str]:
        return CYCLE

    def interval_floor_s(self, shutter_s: float | None) -> tuple[float, str]:  # a timed plan's floor (X4 Q1)
        return interval.floor_s(CYCLE, shutter_s)

    def bytes_per_image(self) -> int:
        return BYTES_PER_ARW

    def release_priority(self) -> dict:
        """Send PriorityMode 0xD25A = 0 (libgphoto2's 'Camera' value), once, if this connection took PC control and
        its link still answers. The outcome, in words, is ``priority_release``; whether the 0 frees the body's buttons
        is to be confirmed at the bench. Where the link was lost, or the 0 was not answered OK, the text says to
        switch the camera off and on (bench 2026-10-26)."""
        if self.priority_release is None:
            self.priority_release = self._release_priority()
        return self.priority_release

    def _release_priority(self) -> dict:
        if not self._priority_taken:
            return {"taken": False, "sent": False, "released": True, "text": "PC control was never taken"}
        if self.link_lost:
            return {"taken": True, "sent": False, "released": False, "text": f"{MODEL}: {CAMERA_CONTROL_LOST}"}
        try:
            rep = self._tx("PriorityMode 0xD25A = 0", ptp.SDIO_SET_EXT_PROP, (ptp.PRIORITY,),
                           data_out=struct.pack("<b", ptp.PRIORITY_BODY))
        except Exception as exc:  # recorded, never raised: the session is ending
            cause = exc.__cause__ if isinstance(exc, ck.BracketedError) and exc.__cause__ else exc
            return {"taken": True, "sent": True, "released": False,
                    "text": f"{MODEL}: {PRIORITY_0} could not be sent ({type(cause).__name__}: {cause}); if the "
                            "camera's buttons do not respond, switch the camera off and on"}
        code = f"0x{rep.code:04X}"
        if rep.code != ptp.OK:
            return {"taken": True, "sent": True, "released": False, "response": code,
                    "text": f"{MODEL}: {PRIORITY_0} sent and answered {code}, not OK; if the camera's buttons do "
                            "not respond, switch the camera off and on"}
        return {"taken": True, "sent": True, "released": True, "response": code,
                "text": f"{MODEL}: {PRIORITY_0} sent and answered {code}; whether this frees the body's buttons is to "
                        "be confirmed at the bench"}

    def close(self, error: BaseException | None = None) -> None:
        """PriorityMode 0 (``release_priority``), then the connection closed. ``error``, the error that ends the
        session, gets the camera's console line ``camera: ...`` as a note where the body was not told, so that whoever
        prints the error prints the line too (review bench-fix r2, N5)."""
        try:
            self.release_priority()
        finally:
            self.t.close()
        note = self.priority_release
        line = f"camera: {note['text']}" if note and not note.get("released") else None
        if error is not None and line and line not in getattr(error, "__notes__", ()):
            error.add_note(line)


def _open(clock: ck.HostClock, **options: Any) -> A7iiCamera:
    approval = sorted(k for k in options if "approv" in k.lower())
    if approval:
        raise refuse("R-OUTPUT", f"the option(s) {', '.join(approval)} cannot approve a release; the author's go-ahead "
                                 "is never a plan or device option")
    return A7iiCamera(clock, **options)


def _identify(clock: ck.HostClock, **options: Any) -> A7iiCamera:
    """Identity only (FR-009): GetDeviceInfo, no handshake and so no settings write."""
    return A7iiCamera(clock, **dict(options, handshake=False))


def backend_info() -> BackendInfo:
    return BackendInfo(BACKEND_ID, "camera", MODEL, "Sony a7 II over USB (PC Remote)", False, probe=probe,
                       open=_open, discover=None, version=__version__, identify=_identify)
