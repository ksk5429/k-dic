"""SA2: the a7 II bring-up on the real body (D-69b, D-70a), into a dated write-once raw_data record (D-44b).

The go-ahead comes only from ``kdic_acquire.approvals`` (never a CLI flag or a plan field): D-69b for the releases
and, when the bring-up writes settings, D-70a; without them no device is opened. Then, on one WPD connection to the
camera found by its hardware id (054c:0a6a, never an index), every operation through ``sony.guard.GuardedTransport``:
1. identify, read only (GetDeviceInfo);
2. the Sony handshake (PriorityMode 0xD25A = 1, which PC Remote control needs) and every property descriptor the
   camera reports (code, name, the settable flag, the allowed values, the current value);
3. the settings step (D-70a; skipped with ``writes=()``): for each D-70a setting the bring-up plan names, a write
   only if the camera declares the property settable and lists the planned value; with ``probe`` a setting already
   at its value is first written to the neighbouring value of the camera's own list and then back, so that the write
   is seen to change the body; each write read back and recorded written, unchanged, declined, refused or differs
   (or interrupted, not read back, when an error such as a lost body cuts it short: kept in settings_write.json).
   A refused write or a differing read-back ends the bring-up before the first release (FR-013a); a declined one
   (the camera declares it not settable) is a recorded fact about the body, and the gate below decides;
4. the settings read back (0x9209) against the bring-up plan (M, ISO 100, f/8, 1/15 s, RAW, MF, single shooting,
   3:2 by default); a body that differs is refused with the row named (FR-013);
5. N releases (default 3) through the plug-in's own release path (``A7iiCamera.capture``), the settings read back
   again before each; each file transferred (GetObject), written durably and checked twice: kdic_acquire's own
   producer check in this process (``sony.arw``: Compression 1, 14 bits, the full raster, the raster inside the file,
   low bits that carry data) and kdic's per-file conditions (``kdic.io.arw_tags``: the study's five, firmware >= 2.00,
   Uncompressed, Single Shooting, Long Exposure NR Off and no Bulb, plus container, body and RGGB, and, for the
   record only, ``kdic.io.raw_arw.read_arw``) in a child interpreter, because kdic_acquire never imports kdic (a
   subprocess boundary); what the protocol shows about a copy on the camera's own card (D-70b) is recorded with
   each release;
6. the timings of every release (release to ready, transfer, release to file on disk, cycle), and every capability
   of the plug-in (``a7ii.ABILITIES``) recorded VERIFIED or FAILED with its evidence;
7. PriorityMode 0xD25A = 0 (libgphoto2's 'Camera' value) sent where the link still answers, before the PTP log is
   written, and the outcome recorded as sent and answered (``results.json`` camera_control, the README; bench fix
   b); whether it frees the body's buttons is to be confirmed at the bench.

The record is sealed when the procedure ran to its end, passed or not; a refusal, a lost device or Ctrl+C leaves it
incomplete. Serial numbers stay in identity.json inside the record.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import subprocess
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

from .. import approvals, gate
from .. import clock as ck
from ..plan import CameraSettings
from ..refusal import CAMERA_OUTPUT_FIX, refuse
from . import a7ii, arw, ptp
from .guard import GuardedTransport

__all__ = ["BringupPlan", "BringupResult", "GuardedTransport", "bringup", "kdic_conditions", "open_guarded_camera"]

USB_ID = "VID_054C&PID_0A6A"
MAX_RELEASES = 10
KDIC_CONDITIONS = ("arw_container", "body", "firmware_2_00", "uncompressed", "single_shooting",
                   "long_exposure_nr_off", "no_bulb", "cfa_rggb")  # kdic.io.arw_tags.TAG_CONDITIONS
FIVE_CONDITIONS = ("firmware_2_00", "uncompressed", "single_shooting", "long_exposure_nr_off", "no_bulb")
BOUNDARY = "kdic.io.arw_tags in a child interpreter (python -I); kdic_acquire does not import kdic"
# The D-70a settings the bring-up plan names, in the order written (the exposure mode first: it decides the rest).
DEFAULT_WRITES = ("program", "shutter_s", "f_number", "iso", "drive", "focus_mode", "quality", "raw_type")
_CHILD = r"""
import json, sys
from pathlib import Path
try:
    from kdic.io import arw_tags
except Exception as exc:
    print(json.dumps({"ran": False, "reason": "kdic is not importable here (%s: %s)" % (type(exc).__name__, exc)}))
    raise SystemExit(0)
p = Path(sys.argv[1])
try:
    t = arw_tags.parse_arw(p.read_bytes(), p.name)
except Exception as exc:
    print(json.dumps({"ran": True, "parsed": False, "reason": "%s: %s" % (type(exc).__name__, exc), "conditions": []}))
    raise SystemExit(0)
out = {"ran": True, "parsed": True, "software": t.software, "firmware": t.firmware_text,
       "conditions": [{"name": c.name, "passed": c.passed, "evidence": c.evidence, "problem": c.problem}
                      for c in arw_tags.check_conditions(t)],
       "exif": {"exposure_time_s": t.exposure_time_s, "f_number": t.f_number, "iso": t.iso}}
try:
    from kdic.io import raw_arw
    img = raw_arw.read_arw(p)
    out["reader"] = {"ran": True, "passed": True, "superpixels": list(img.data.shape),
                     "mosaic": list(img.native.shape), "saturated_superpixels": int(img.saturated.sum())}
except Exception as exc:
    out["reader"] = {"ran": True, "passed": False, "reason": "%s: %s" % (type(exc).__name__, str(exc)[:300])}
print(json.dumps(out))
"""


def parse_shutter(text: str) -> float:
    """'1/15', '0.5' or '2' (seconds) to seconds; above 0 and at most 30 s, as the release path allows."""
    try:
        v = float(Fraction(str(text).strip()))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"the shutter must be seconds such as 1/15 or 0.5, got {text!r}") from exc
    if not 0 < v <= 30:
        raise ValueError(f"the shutter must be above 0 and at most 30 s, got {text!r}")
    return v


@dataclass(frozen=True)
class BringupPlan:
    """The body settings SA2 expects (validation/monitor_speckle README step 3; D-46a), the D-70a settings it writes
    (``writes``; empty: read back only, nothing written) and whether it probes each write."""

    shutter_s: float = 1 / 15
    f_number: float = 8.0
    iso: int = 100
    program: str = "M"
    writes: tuple[str, ...] = field(default=DEFAULT_WRITES)
    probe: bool = True

    def __post_init__(self) -> None:
        unknown = [n for n in self.writes if n not in DEFAULT_WRITES]
        if unknown:
            raise ValueError(f"the bring-up writes only {', '.join(DEFAULT_WRITES)}; not {', '.join(unknown)}")

    def settings(self) -> CameraSettings:  # RAW, uncompressed, single, 3:2 and MF are CameraSettings' defaults
        return CameraSettings(shutter_s=self.shutter_s, f_number=self.f_number, iso=self.iso, program=self.program)

    def to_dict(self) -> dict:
        return {**self.settings().planned(), "writes": list(self.writes), "probe": self.probe}


def plan_rows(plan: BringupPlan, readback: dict) -> list[dict]:
    """The bring-up plan against the read-back, row by row (the run gate's rows, exposure program included)."""
    rows = [r.to_dict() for r in gate.compare(plan.settings(), readback)]
    for r in rows:
        if r["setting"] == "raw_type":
            r["note"] = "no PTP property: both file checks prove it (Compression 1)"
    return rows


def refuse_rows(rows: list[dict]) -> None:
    bad = [r for r in rows if r["status"] == "mismatch" or (r["status"] == "not_readable" and r["setting"] != "raw_type")]
    if bad:
        parts = [f"{r['setting']}: bring-up plan {r['plan']}, camera {r['camera']} ({r['tag']})"
                 if r["status"] == "mismatch" else f"the camera did not report {r['setting']} (planned {r['plan']})"
                 for r in bad]
        raise refuse(bad[0]["rule_id"], "; ".join(parts) + "; set the body by hand where the camera does not accept "
                                                           "the setting over USB", {"rows": bad})


def write_codes(names: tuple[str, ...]) -> frozenset[int]:
    """The property codes of the named D-70a settings: the only ones the guard lets a write reach."""
    return frozenset(ptp.SETTINGS[n].code for n in names if n in ptp.SETTINGS)


def open_transport() -> Any:
    """The camera's WPD connection, found by its hardware id only (never an index or a usbipd bus id)."""
    from . import wpd
    return wpd.open_by_hardware_id(a7ii.HARDWARE_ID)


def require_go_ahead(transport: Any = None, *, writes: bool = False) -> str | None:
    """The author's go-ahead from kdic_acquire.approvals, asked before any device is opened (None: simulated body):
    D-69b for releases and, when settings are written, D-70a."""
    if transport is not None and getattr(transport, "simulated", False):
        return None
    decision = approvals.real_device_outputs(a7ii.BACKEND_ID)
    if not decision:
        raise refuse("R-OUTPUT", f"{a7ii.MODEL}: a release on the real body waits for the author's go-ahead in "
                                 "kdic_acquire.approvals (bring-up SA2); no device was opened", fix=CAMERA_OUTPUT_FIX)
    if not writes:
        return decision
    settings = approvals.real_device_outputs(a7ii.SETTINGS_APPROVAL)
    if not settings:
        raise refuse("R-OUTPUT", f"{a7ii.MODEL}: a settings write on the real body waits for the author's go-ahead in "
                                 "kdic_acquire.approvals (D-70a); no device was opened", fix=CAMERA_OUTPUT_FIX)
    return f"{decision}, {settings}"


def open_guarded_camera(clock: ck.HostClock, *, full_raster: tuple[int, int] | None = None,
                        writes: tuple[str, ...] = ()) -> a7ii.A7iiCamera:
    """The real a7 II for a run (the monitor series): the go-ahead first, then the guarded WPD connection, which lets
    a settings write reach the body only for the plan's ``writes``."""
    require_go_ahead(None, writes=bool(writes))
    return a7ii.A7iiCamera(clock, transport=GuardedTransport(open_transport(), clock, writes=write_codes(writes)),
                           full_raster=full_raster or arw.FULL_RASTER)


def kdic_conditions(path: Path | str, *, python: str | None = None, timeout_s: float = 120.0) -> dict:
    """kdic's per-file conditions of one ARW, run by kdic itself in a child interpreter (subprocess boundary)."""
    if python is None and getattr(sys, "frozen", False):
        return {"ran": False, "reason": "a frozen build carries no kdic"}
    try:
        cp = subprocess.run([python or sys.executable, "-I", "-c", _CHILD, str(path)], capture_output=True,
                            text=True, timeout=timeout_s)
        lines = cp.stdout.strip().splitlines()
        if cp.returncode != 0 or not lines:
            return {"ran": False, "reason": f"the child exited {cp.returncode}: {cp.stderr.strip()[-300:]}"}
        return json.loads(lines[-1])
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        return {"ran": False, "reason": f"{type(exc).__name__}: {exc}"}


def _kdic_summary(raw: dict) -> dict:
    conds = {c["name"]: c for c in raw.get("conditions", [])}
    five = {n: conds[n]["passed"] if n in conds else None for n in FIVE_CONDITIONS}
    passed = bool(raw.get("ran") and raw.get("parsed") and conds and all(c["passed"] for c in conds.values())
                  and all(five.values()))
    return dict(raw, passed=passed, five=five, boundary=BOUNDARY)


def _root_cause(exc: BaseException) -> BaseException:
    while isinstance(exc, ck.BracketedError) and exc.__cause__ is not None:
        exc = exc.__cause__
    return exc


@dataclass(frozen=True)
class BringupResult:
    path: Path
    state: str  # sealed | incomplete
    passed: bool
    reason: str | None = None
    refusal: dict | None = None
    capabilities: tuple[dict, ...] = ()
    camera_control: dict | None = None  # A7iiCamera.priority_release: PriorityMode 0 as sent and answered


def bringup(root: Path | str, *, releases: int = 3, plan: BringupPlan = BringupPlan(), session: str = "s53",
            transport: Any = None, clock: ck.HostClock | None = None, now_local: Callable[[], dt.datetime] | None = None,
            command: str | None = None, kdic_check: Callable[[Path], dict] | None = None,
            full_raster: tuple[int, int] | None = None, root_note: dict | None = None,
            root_policy: Any = None) -> BringupResult:
    """Run SA2 and return its record. Refused before any device opens: a release count outside 1-10, no go-ahead,
    or a simulated clock with a body that is not simulated. A body that does not answer leaves no record. The
    manifest carries ``root_note`` (W-G2). With ``root_policy`` (the command's) the root is checked again just before
    the writer, after the body opened, and never created."""
    if not 1 <= int(releases) <= MAX_RELEASES:
        raise ValueError(f"the release count must be 1 to {MAX_RELEASES}, got {releases}")
    decision = require_go_ahead(transport, writes=bool(plan.writes))
    clock = clock or ck.HostClock()
    if clock.simulated and not (transport is not None and getattr(transport, "simulated", False)):
        raise refuse("R-TRAIN", "a simulated (virtual) clock was given with a body that is not simulated; a physical "
                                "record takes its host times from QPC only (FR-025, FR-026)")
    guard = GuardedTransport(transport if transport is not None else open_transport(), clock,
                             writes=write_codes(plan.writes))
    try:
        cam = a7ii.A7iiCamera(clock, transport=guard, full_raster=full_raster or arw.FULL_RASTER, handshake=False)
    except BaseException:
        guard.close()
        raise
    try:
        from .sa2_record import Sa2Record  # the record half (imports this module, so it is loaded here)
        res = Sa2Record(root, cam, guard, clock, plan=plan, releases=int(releases), session=session,
                        decision=decision, when=(now_local or dt.datetime.now)(), command=command,
                        kdic_check=kdic_check or (lambda p: kdic_conditions(p)), root_note=root_note,
                        root_policy=root_policy).run()
    except BaseException as exc:  # the error carries the camera's line where the body was not told (N5)
        cam.close(exc)
        raise
    cam.close()
    return dataclasses.replace(res, camera_control=cam.priority_release)
