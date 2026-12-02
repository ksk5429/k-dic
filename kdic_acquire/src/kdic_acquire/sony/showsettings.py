"""The a7 II's settings as the camera itself reports them (D-70a), with no plan and no settings write.

Every property descriptor of 0x9209 (code, name, the settable flag, the allowed values, the current value), so the
operator sees which D-70a settings this body accepts over USB in its present dial mode. The only writes are the
handshake's PriorityMode 0xD25A = 1, which PC Remote needs before it reports its settings (as in every settings check
since 2026-10-23), and PriorityMode 0 at the end (libgphoto2's 'Camera' value, bench fix b); so the go-ahead
D-69b is asked first, as for any handshake on the real body (CW3), and the guard lets no settings write through. The
listing is a hardware datum, so it goes into a dated write-once raw_data record (D-44a):
``<date>_a7ii_settings-list_<session>_<HHMMSS>``.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .. import __version__
from .. import clock as ck
from ..record import RecordWriter, folder_name
from ..refusal import refuse
from ..roots import lab_record_writer
from . import a7ii, ptp
from .bringup import USB_ID, open_transport, require_go_ahead
from .guard import GuardedTransport


@dataclass(frozen=True)
class ShowResult:
    path: Path
    state: str  # sealed | incomplete
    rows: tuple[dict, ...]
    camera_control: dict | None = None  # A7iiCamera.priority_release: PriorityMode 0 as sent and answered


def table(rows: tuple[dict, ...] | list[dict]) -> str:
    """The listing in words: the D-70a settings first (may K-DIC write it on this body?), then every other property."""
    def allowed(r: dict) -> str:
        a = r["allowed"]
        if a["form"] == "enumeration":
            vals = [str(v) for v in a["values"]]
            return ", ".join(vals[:12]) + (f", ... ({len(vals)} values)" if len(vals) > 12 else "")
        if a["form"] == "range":
            return f"raw {a['raw'][0]} to {a['raw'][1]} in steps of {a['raw'][2]}"
        return "none listed"
    mine = [r for r in rows if r["setting"]]
    other = [r for r in rows if not r["setting"]]
    lines = ["D-70a settings (K-DIC writes one only where the camera declares it settable):"]
    lines += [f"  {r['setting']:<14} {r['code']}  {'SETTABLE' if r['settable'] else 'set on the body':<15} "
              f"now {r['current']}; allowed: {allowed(r)}" for r in mine]
    lines += ["Other properties the camera reports (never written by K-DIC):"]
    lines += [f"  {r['code']}  {r['name']:<40} get/set {r['getset']}, enabled {r['is_enabled']}, now "
              f"{r['current_raw']}" for r in other]
    return "\n".join(lines)


def show_settings(root: Path | str, *, session: str = "s53", transport: Any = None,
                  clock: ck.HostClock | None = None, now_local: Callable[[], dt.datetime] | None = None,
                  command: str | None = None, root_note: dict | None = None, root_policy: Any = None) -> ShowResult:
    decision = require_go_ahead(transport)  # D-69b for the handshake; nothing is written, so never D-70a
    clock = clock or ck.HostClock()
    simulated = transport is not None and getattr(transport, "simulated", False)
    if clock.simulated and not simulated:
        raise refuse("R-TRAIN", "a simulated (virtual) clock was given with a body that is not simulated")
    guard = GuardedTransport(transport if transport is not None else open_transport(), clock, writes=frozenset())
    try:
        cam = a7ii.A7iiCamera(clock, transport=guard, handshake=False)
    except BaseException:
        guard.close()
        raise
    try:
        res = _record(root, cam, guard, clock, session=session, decision=decision,
                      when=(now_local or dt.datetime.now)(), command=command, root_note=root_note,
                      root_policy=root_policy)
    except BaseException as exc:  # the error carries the camera's line where the body was not told (N5)
        cam.close(exc)
        raise
    cam.close()
    return dataclasses.replace(res, camera_control=cam.priority_release)


def _record(root: Path | str, cam: a7ii.A7iiCamera, guard: GuardedTransport, clock: ck.HostClock, *, session: str,
            decision: str | None, when: dt.datetime, command: str | None, root_note: dict | None = None,
            root_policy: Any = None) -> ShowResult:
    # the body is open: the root is checked again by the command's policy and never created (W-C2 class). The data
    # origin comes from the body and the clock's kind (D-2's rule, lead rulings 227 LD 28 and 229 (h)); a simulated
    # listing goes where roots sends a simulated record, or is refused under the lab records folder
    origin = "simulated" if cam.identity.simulated or clock.simulated else "physical"
    w = lab_record_writer(root, folder_name(when, devices="a7ii", purpose="settings-list", session=session),
                          clock=clock, policy=root_policy, data_origin=origin)
    w.write_json("manifest.json", {
        "format": "kdic bringup 1", "bringup": "a7 II settings listing (D-70a), no plan, no settings write",
        "record": w.path.name, "created_local": when.isoformat(timespec="seconds"), "data_origin": origin,
        "host_clock": ck.host_clock_record(clock, role="bringup"),
        "go_ahead": decision or "not needed (simulated body)", "command": command,
        "software": {"kdic_acquire": __version__, "python": platform.python_version(),
                     "os": platform.platform(terse=True)},
        **({"records_root": root_note} if root_note is not None else {})})  # W-G2
    w.write_json("identity.json", {"identity": cam.identity.to_dict(), "usb_id": USB_ID,
                                   "found_by": f"the WPD device list, hardware id {a7ii.HARDWARE_ID}"})
    rows: tuple[dict, ...] = ()
    try:
        cam.open_session()
        props, b = cam.descriptors("descriptors")
        rows = tuple(ptp.describe(props[c]) for c in sorted(props))
        w.write_json("descriptors.json", {"format": "kdic a7ii descriptors 1", "read": b.entry("descriptors"),
                                          "properties": list(rows), "reply_hex": cam.last_props_reply.hex()})
    except BaseException as exc:
        cause = exc.__cause__ if isinstance(exc, ck.BracketedError) and exc.__cause__ else exc
        reason = f"{type(cause).__name__}: {cause}"
        control = _close(w, cam, guard, clock, False, reason)
        w.mark_incomplete(reason, _readme(w.path.name, origin, decision, command, (), reason, control))
        raise
    control = _close(w, cam, guard, clock, True, None)
    w.seal(_readme(w.path.name, origin, decision, command, rows, None, control))
    return ShowResult(w.path, "sealed", rows)


def _close(w: RecordWriter, cam: a7ii.A7iiCamera, guard: GuardedTransport, clock: ck.HostClock, clean: bool,
           reason: str | None) -> dict:
    """PriorityMode 0 (logged by the guard), then the PTP log and run_end; returns the outcome."""
    control = cam.release_priority()
    w.write_json("ptp_log.json", {"operations": guard.log,
                                  "rule": "every PTP operation sent; the guard lets no settings write through"})
    w.write_json("run_end.json", {"format": "kdic run_end 1", "clean": clean, "end_reason": reason or "listed",
                                  "camera_control": control,
                                  "t_end": {"host_mono_ns": clock.now_ns(), "host_utc_ns": clock.utc_ns()}})
    return control


def _readme(name: str, origin: str, decision: str | None, command: str | None, rows: tuple[dict, ...],
            reason: str | None, control: dict) -> str:
    settable = [r["setting"] for r in rows if r["setting"] and r["settable"]]
    body_only = [r["setting"] for r in rows if r["setting"] and not r["settable"]]
    lines = [f"# {name}", "",
             f"The a7 II's settings as the camera reports them (0x9209), by kdic-acquire {__version__}: "
             + (f"**INCOMPLETE ({reason})**" if reason else f"{len(rows)} properties."), "",
             f"- Data origin: {origin}; go-ahead: {decision or 'not needed (simulated body)'} (PriorityMode 0xD25A "
             "= 1 for the handshake and 0 at the end are the only writes; no setting was written)",
             f"- Camera control at the end: {control['text']}",
             f"- D-70a settings the camera declares settable now: {', '.join(settable) or 'none'}",
             f"- D-70a settings to set on the body (declared not settable): {', '.join(body_only) or 'none'}",
             f"- Command: `{command or 'kdic_acquire.sony.showsettings.show_settings() called from Python'}`", "",
             "Files: manifest.json, identity.json (the serial number only here), descriptors.json (every descriptor "
             "and the camera's own reply bytes), ptp_log.json, run_end.json, SHA256SUMS (or INCOMPLETE.txt).", ""]
    return "\n".join(lines)
