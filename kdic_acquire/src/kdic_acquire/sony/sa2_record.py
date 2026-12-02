"""The SA2 bring-up record (D-69b, D-70a; D-44b): its files, the descriptors and the settings step, the releases
through the plug-in's release path, the release timings, what the protocol shows about a copy on the camera's card,
and the verdict on every capability of the a7 II plug-in with its evidence. ``sony.bringup.bringup`` opens the body
(go-ahead first, guarded transport) and calls ``Sa2Record.run``. The timing bounds and the verdicts that depend on the
releases alone are in ``sony.sa2_checks``."""
from __future__ import annotations

import datetime as dt
import platform
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

from .. import __version__
from .. import clock as ck
from ..devices import DeviceLost
from ..record import SealError, csv_line, folder_name
from ..refusal import Refusal, refuse
from ..roots import lab_record_writer
from ..verify import verify_record
from . import a7ii, ptp, writes
from .sa2_checks import _agreement, _files, _released, _spread, _stamps, _transfer, latency
from .bringup import (BOUNDARY, FIVE_CONDITIONS, KDIC_CONDITIONS, USB_ID, BringupPlan, BringupResult,
                      GuardedTransport, _kdic_summary, _root_cause, plan_rows, refuse_rows)

LATENCIES = ("release_to_ready_min", "release_to_ready_max", "transfer", "release_to_file_min", "release_to_file_max")
TIMING_COLUMNS = ["release", "file", "camera_file_name", "size_bytes", "command_issued_lo_ns", "command_issued_hi_ns",
                  "ready_observed_lo_ns", "ready_observed_hi_ns", "transfer_lo_ns", "transfer_hi_ns", "durable_lo_ns",
                  "durable_hi_ns", "release_to_ready_min_ms", "release_to_ready_max_ms", "transfer_ms",
                  "transfer_mb_s", "release_to_file_min_ms", "release_to_file_max_ms"]
RULE = ("SA2 (D-69b, D-70a): read-only identify; every property descriptor recorded; the bring-up plan's D-70a "
        "settings written only where the camera declares them settable and lists the value, each read back; the "
        "settings read back against the plan; N releases through the plug-in's release path; the only writes to the "
        "camera are PriorityMode 0xD25A = 1 (the handshake) and 0 (at the end: libgphoto2's 'Camera' value), "
        "those settings writes and the S1/S2 button presses; never a delete, format, firmware or storage operation")
OWN_CHECK = ("kdic_acquire.sony.arw.check, in process: Compression 1, 14 bits, the full raster, the raster inside the "
             "file, low bits that carry data")
CARD_NOTE = ("PC Remote hands the shot over from the camera's memory (handle 0xFFFFC001, the StorageID shown); the "
             "operations this bring-up may send never read the card, so whether the camera also kept a copy on its "
             "own card is not shown by the protocol. `kdic-acquire card-check <this record> <the card's DCIM folder>` "
             "answers it from the card itself, read in the PC's card reader (D-70b)")


@dataclass
class Release:
    index: int
    settings: dict
    file: str | None = None
    camera_file_name: str | None = None
    size: int | None = None
    object_size: int | None = None
    timing: list = field(default_factory=list)
    own: dict = field(default_factory=dict)
    kdic: dict = field(default_factory=dict)
    latency: dict = field(default_factory=dict)
    card: dict = field(default_factory=dict)


def card_evidence(object_info: dict, camera_file_name: str, before: dict, after: dict) -> dict:
    """What the protocol shows about a copy on the camera's card (D-70b): the shot object's StorageID and parent,
    and every property whose current value the release changed. It never shows the card's own content."""
    changed = [{"code": f"0x{c:04X}", "name": ptp.PROP_NAMES.get(c, "not named in K-DIC"),
                "before": before.get(c, {}).get("current"), "after": after.get(c, {}).get("current")}
               for c in sorted(set(before) | set(after))
               if before.get(c, {}).get("current") != after.get(c, {}).get("current")]
    return {"shown_by_protocol": False, "object_storage_id": f"0x{object_info.get('StorageID', 0):08X}",
            "parent_object": f"0x{object_info.get('ParentObject', 0):08X}", "camera_file_name": camera_file_name,
            "properties_changed_by_the_release": changed, "note": CARD_NOTE}


class Sa2Record:
    def __init__(self, root: Path | str, cam: a7ii.A7iiCamera, guard: GuardedTransport, clock: ck.HostClock, *,
                 plan: BringupPlan, releases: int, session: str, decision: str | None, when: dt.datetime,
                 command: str | None, kdic_check: Callable[[Path], dict], root_note: dict | None = None,
                 root_policy: Any = None) -> None:
        self.cam, self.guard, self.clock, self.plan, self.n = cam, guard, clock, plan, releases
        self.root_note = root_note  # W-G2: the record's folder and its source, into the manifest
        self.session, self.decision, self.when, self.command, self.kdic_check = session, decision, when, command, kdic_check
        # the body and the clock's kind (D-2's rule, lead rulings 227 LD 28 and 229 (h)): a virtual clock is simulated
        self.origin = "simulated" if cam.identity.simulated or clock.simulated else "physical"
        self.releases: list[Release] = []
        self.rows: list[dict] = []
        self.rows_before: list[dict] | None = None
        self.write_rows: list[dict] | None = None  # None: the settings step was not reached (or not planned)
        self.descriptors: dict[int, dict] = {}
        self.handshake: list[dict] = []
        self.readback: dict = {}
        self.timings: Any = None
        self.control: dict | None = None  # PriorityMode 0 at the end, as sent and answered (bench fix b)
        # the body is open: the root is checked again by the command's policy and never created (W-C2 class); a
        # simulated record goes where roots sends one, or is refused under the lab records folder
        self.w = lab_record_writer(root, folder_name(when, devices="a7ii", purpose="sa2", session=session),
                                   clock=clock, policy=root_policy, data_origin=self.origin)

    # ---- the procedure -------------------------------------------------------------------------------------
    def run(self) -> BringupResult:
        try:
            self._start()
            n0 = len(self.cam.spans)
            self.cam.open_session()
            self.handshake = self.cam.spans[n0:]  # the Sony handshake and the settle reads
            self._descriptors()
            if self.plan.writes:
                self._write()
            self._settings()
            for i in range(self.n):
                self._release(i)
        except BaseException as exc:  # a refusal or a lost body ends the bring-up; anything else is re-raised
            cause = _root_cause(exc)
            if isinstance(cause, Refusal):
                return self._end(False, f"{cause.rule_id}: {cause.cause}", cause.to_dict())
            if isinstance(cause, DeviceLost):
                return self._end(False, f"device stopped answering: {cause}", None)
            self._end(False, f"interrupted: {type(cause).__name__}: {cause}", None)
            if not isinstance(cause, Exception):  # Ctrl+C inside a bracket arrives wrapped: raise it as itself
                raise cause from None
            raise
        return self._end(True, None, None)

    def _start(self) -> None:
        w, cam = self.w, self.cam
        w.write_json("manifest.json", {
            "format": "kdic bringup 1", "bringup": "SA2: Sony a7 II settings, release and transfer",
            "record": w.path.name, "created_local": self.when.isoformat(timespec="seconds"),
            "data_origin": self.origin, "host_clock": ck.host_clock_record(self.clock, role="bringup"),
            "go_ahead": self.decision or "not needed (simulated body)", "rule": RULE, "plan": self.plan.to_dict(),
            "releases_planned": self.n, "command": self.command,
            "software": {"kdic_acquire": __version__, "python": platform.python_version(),
                         "os": platform.platform(terse=True)},
            **({"records_root": self.root_note} if self.root_note is not None else {})})
        info = {k: ([f"0x{v:04X}" for v in val] if isinstance(val, list) else val)
                for k, val in cam.device_info.items()}
        w.write_json("identity.json", {"identity": cam.identity.to_dict(), "usb_id": USB_ID, "device_info": info,
                                       "found_by": f"the WPD device list, hardware id {a7ii.HARDWARE_ID}",
                                       "identify": cam.spans[0]})
        self.timings = w.open_stream("timings.csv")
        self.timings.write(csv_line(TIMING_COLUMNS))

    def _descriptors(self) -> None:
        """Every property descriptor the camera reports, after the handshake (D-70a: what it declares settable)."""
        props, b = self.cam.descriptors("descriptors")
        self.descriptors = props
        self.w.write_json("descriptors.json", {
            "format": "kdic a7ii descriptors 1", "read": b.entry("descriptors"),
            "properties": [ptp.describe(props[c]) for c in sorted(props)],
            "reply_hex": self.cam.last_props_reply.hex(),
            "note": ("0x9209 GetAllExtDevicePropInfo after the handshake, as the camera reported it; 'settable' is "
                     "the descriptor's get/set flag 1 with enabled 1; 'allowed' is the camera's own enumeration or "
                     "range; K-DIC writes nothing else (D-70a)")})

    def _write(self) -> None:
        """D-70a: the plan's settings, each written only if settable and allowed and read back (FR-013a)."""
        rb = ck.bracket(self.clock, self.cam.read_settings)
        self.rows_before = plan_rows(self.plan, rb.result)
        rows: list[dict] = []  # each row as it is made: a write cut short by an error stays on record (r2, W2)
        try:
            self.cam.write_settings(self.plan.settings(), self.plan.writes, probe=self.plan.probe,
                                    refuse_failures=False, rows_out=rows)
        except BaseException:
            if rows:
                self._write_record(rows)
            raise
        self._write_record(rows)
        bad = writes.failed(self.write_rows, declined_fails=False)
        if bad:
            raise refuse("R-WRITE", "; ".join(f"{r['setting']} {r['status']}: {r['reason']}" for r in bad),
                         {"writes": bad})

    def _write_record(self, rows: list[dict]) -> None:
        self.write_rows = list(rows)
        self.w.write_json("settings_write.json", {
            "format": "kdic a7ii settings write 1", "plan": self.plan.to_dict(), "rows_before": self.rows_before,
            "writes": self.write_rows, "statuses": list(writes.STATUSES),
            "rule": ("D-70a, FR-013a: a write only where the camera declares the property settable and lists the "
                     "value; each read back until two consecutive 0x9209 reads show it; declined = not sent; "
                     "interrupted = cut short by an error, not read back")})

    def _settings(self) -> None:
        rb = ck.bracket(self.clock, self.cam.read_settings)
        self.readback = {k: v.value for k, v in rb.result.items()}
        self.rows = plan_rows(self.plan, rb.result)
        self.w.write_json("settings.json", {
            "plan": self.plan.to_dict(), "rows": self.rows, "rows_before_writes": self.rows_before,
            "readback": {k: v.to_dict() for k, v in rb.result.items()}, "read": rb.entry("readback"),
            "handshake": self.handshake,
            "note": ("read over PTP 0x9209 after the settle rule (two equal reads), after the settings step "
                     "(settings_write.json) when the plan writes; every row must be ok before the first release")})
        refuse_rows(self.rows)

    def _release(self, i: int) -> None:
        cam, w, clock = self.cam, self.w, self.clock
        rb = ck.bracket(clock, cam.read_settings)
        refuse_rows(plan_rows(self.plan, rb.result))  # the body may have been changed since the last release
        before = cam.settled_props
        rel = Release(i, {k: v.value for k, v in rb.result.items()})
        self.releases.append(rel)
        cb = ck.bracket(clock, cam.capture, i)
        cap = cb.result
        rel.camera_file_name, rel.object_size = cap.camera_file_name, cap.meta["object_info"]["ObjectCompressedSize"]
        name = f"camera/img_{i:06d}{cap.extension}"
        written = w.write_durable(name, cap.data)
        rel.file, rel.size = name, written.size
        rel.timing = [rb.entry("readback"), cb.entry("capture_call"), *cap.timing,
                      written.written.entry("file_written"), written.durable.entry("file_durable")]
        after, _b = cam.descriptors("0x9209 after the transfer")
        rel.card = card_evidence(cap.meta["object_info"], cap.camera_file_name, before, after)
        rel.own = cam.check_file(cap.data).to_dict()
        rel.kdic = _kdic_summary(self.kdic_check(w.path / name))
        rel.latency = latency(rel.timing, written.size)
        w.write_json(f"camera/img_{i:06d}.json", {
            "format": "kdic sa2 release 1", "release": i, "file": name, "camera_file_name": cap.camera_file_name,
            "sha256": written.sha256, "size_bytes": written.size, "object_info": cap.meta["object_info"],
            "settings_before_release": cap.meta["settings_before_release"],
            **({"power_gate": cap.meta["power_gate"]} if cap.meta.get("power_gate") else {}),
            "readback": {k: v.to_dict() for k, v in rb.result.items()}, "timing": rel.timing,
            "latency": rel.latency, "card_copy": rel.card, "settings_written": self._written_note(),
            "own_check": dict(rel.own, check=OWN_CHECK), "kdic_check": rel.kdic})
        self.timings.write(csv_line([i, name, cap.camera_file_name, written.size]
                                    + [rel.latency[c] for c in TIMING_COLUMNS[4:]]))

    def _written_note(self) -> list[dict] | None:
        """The image note's settings written (FR-013a), without the descriptors."""
        if self.write_rows is None:
            return None
        return [{k: v for k, v in r.items() if k != "descriptor"} for r in self.write_rows]

    # ---- the end -------------------------------------------------------------------------------------------
    def _end(self, clean: bool, reason: str | None, refusal: dict | None) -> BringupResult:
        w = self.w
        self.control = self.cam.release_priority()  # before the PTP log is written, so the log holds it
        if self.timings is not None and not self.timings.closed:
            self.timings.close()
        caps = self.capabilities(reason)
        passed = clean and all(c["verdict"] == "VERIFIED" for c in caps)
        w.write_json("results.json", self._results(caps, passed, reason))
        w.write_json("ptp_log.json", {"operations": self.guard.log, "rule": (
            "every PTP operation sent, with its host bracket (host_mono, integer ns) and its response; only the "
            "identify, release and settings path's operations pass the guard")})
        w.write_json("run_end.json", {"format": "kdic run_end 1", "clean": clean, "passed": passed,
                                      "end_reason": reason or "bring-up completed", "refusal": refusal,
                                      "t_end": {"host_mono_ns": self.clock.now_ns(), "host_utc_ns": self.clock.utc_ns()}})
        if clean:
            try:
                w.seal(self._readme(True, passed, None, caps))
                return BringupResult(w.path, verify_record(w.path).state, passed, None, None, tuple(caps))
            except (SealError, OSError) as exc:
                clean, passed, reason = False, False, f"seal refused: {type(exc).__name__}: {exc}"
        w.mark_incomplete(reason or "not clean", self._readme(False, False, reason, caps))
        return BringupResult(w.path, "incomplete", False, reason, refusal, tuple(caps))

    def settable(self) -> dict[str, bool]:
        """Each D-70a setting: does this body declare it settable (from the descriptors)?"""
        d = self.descriptors
        return {n: ptp.settable(d[s.code]) for n, s in ptp.SETTINGS.items() if s.code in d}

    def _results(self, caps: list[dict], passed: bool, reason: str | None) -> dict:
        lat = [r.latency for r in self.releases if r.latency]
        cmd = [x["command_issued_lo_ns"] for x in lat]
        return {
            "format": "kdic sa2 results 1", "passed": passed, "end_reason": reason or "bring-up completed",
            "approval": self.decision, "data_origin": self.origin, "plan": self.plan.to_dict(),
            "settings_rows": self.rows, "settings_settable": self.settable(), "settings_write": self.write_rows,
            "releases_planned": self.n, "releases_completed": sum(1 for r in self.releases if r.file),
            "capabilities": caps, "camera_control": self.control,
            "latency_ms": {k: _spread([x[f"{k}_ms"] for x in lat]) for k in LATENCIES},
            "transfer_mb_s": _spread([x["transfer_mb_s"] for x in lat if x["transfer_mb_s"]]),
            "cycle_s": [round((b - a) / 1e9, 4) for a, b in zip(cmd, cmd[1:])],
            "file_checks": {"own": OWN_CHECK, "kdic": BOUNDARY, "kdic_conditions": list(KDIC_CONDITIONS),
                            "five": list(FIVE_CONDITIONS)},
            "card_copy": {"shown_by_protocol": False, "per_release": [r.card for r in self.releases if r.card],
                          "note": CARD_NOTE},
            "releases": [{"release": r.index, "file": r.file, "camera_file_name": r.camera_file_name,
                          "own_passed": r.own.get("passed"), "kdic_passed": r.kdic.get("passed"),
                          "reader_passed": (r.kdic.get("reader") or {}).get("passed"), **r.latency}
                         for r in self.releases],
            "note": ("the plug-in's capability card stays UNVERIFIED until the lead enters this record as the "
                     "evidence, after the bring-up has passed (D-69b, D-70c)")}

    # ---- the verdicts --------------------------------------------------------------------------------------
    def capabilities(self, reason: str | None) -> list[dict]:
        done = [r for r in self.releases if r.file]
        complete = len(done) == self.n
        short = f"{len(done)} of {self.n} releases completed" + (f" ({reason})" if reason else "")
        checks = {"settings_readback:0x9209": self._readback(done),
                  "settings_write:0x9205": self._written(),
                  "release:s1_s2_pc_remote": _released(done, complete, short),
                  "transfer:getobject": _transfer(done, complete, short),
                  "time_stamp:command_issued": _stamps(done, complete, short, "command_issued"),
                  "time_stamp:ready_observed": _stamps(done, complete, short, "ready_observed"),
                  "time_stamp:transfer_end": _stamps(done, complete, short, "transfer_end"),
                  "file:arw_uncompressed_14bit": _files(done, complete, short),
                  "per_file_check": _agreement(done, complete, short)}
        out = []
        for name in a7ii.ABILITIES:
            ok, evidence = checks.get(name, (False, "no SA2 check exists for this ability"))
            out.append({"name": name, "verdict": "VERIFIED" if ok else "FAILED", "evidence": evidence,
                        "record": self.w.path.name})
        return out

    def _readback(self, done: list[Release]) -> tuple[bool, str]:
        if not self.readback:
            return False, "not reached: the settings were never read back"
        text = ", ".join(f"{k} {self.readback.get(k)}" for k in ptp.TAGS)
        missing = [k for k in ptp.TAGS if self.readback.get(k) is None]
        if missing:
            return False, f"0x9209 did not report {', '.join(missing)} ({text})"
        if not done:
            return False, f"read back ({text}), but no file was taken to compare with its EXIF"
        bad = []
        for r in done:
            exif = r.kdic.get("exif")
            if not exif:
                bad.append(f"{Path(r.file).name}: no EXIF to compare (kdic's check did not run: {r.kdic.get('reason')})")
                continue
            for key, got in (("shutter_s", exif.get("exposure_time_s")), ("f_number", exif.get("f_number")),
                             ("iso", exif.get("iso"))):
                want = r.settings.get(key)
                if got is None or want is None or abs(float(got) - float(want)) > 1e-6 * abs(float(want)):
                    bad.append(f"{Path(r.file).name}: read back {key} {want}, EXIF {got}")
        if bad:
            return False, "the read-back disagrees with the files' EXIF: " + "; ".join(bad)
        return True, (f"read after the settle rule ({text}); equal to the EXIF exposure time, F-number and ISO of "
                      f"each of {len(done)} files")

    def _written(self) -> tuple[bool, str]:
        """settings_write:0x9205: at least one write sent, every write sent accepted and read back, and at least one
        seen to change the body; the settings the body declines are listed, not failed (they are its facts)."""
        if not self.plan.writes:
            return False, "not exercised: the bring-up ran without settings writes (--no-write)"
        if self.write_rows is None:
            return False, "not reached: the settings step did not run"
        declined = [r["setting"] for r in self.write_rows if r["status"] == "declined"]
        text = "; ".join(_write_text(r) for r in self.write_rows if r["status"] != "declined") + (
            f"; declined (set on the body, settings_write.json says why): {', '.join(declined)}" if declined else "")
        bad = writes.failed(self.write_rows, declined_fails=False)
        if bad:
            return False, f"a write failed: {text}"
        sent = [r for r in self.write_rows if r["writes"]]  # a write is sent only to change the value
        if not sent:
            return False, f"no write was sent (every setting declined or already at its value): {text}"
        return True, (f"{len(sent)} setting(s) changed over 0x9205, each write read back in two equal 0x9209 "
                      f"reads: {text}")

    # ---- the README ----------------------------------------------------------------------------------------
    def _readme(self, clean: bool, passed: bool, reason: str | None, caps: list[dict]) -> str:
        p, done = self.plan, [r for r in self.releases if r.file]
        verdict = ("PASSED" if passed else "NOT PASSED") if clean else f"INCOMPLETE ({reason})"
        lat = _spread([r.latency["release_to_file_max_ms"] for r in done])
        settable = self.settable()
        lines = [
            f"# {self.w.path.name}", "",
            f"SA2 bring-up of the {a7ii.MODEL} by kdic-acquire {__version__} (session {self.session}, "
            f"{self.when:%Y-%m-%d %H:%M} local): **{verdict}**.", "",
            f"- Go-ahead: {self.decision}, read from kdic_acquire.approvals (never a CLI flag or a plan field)"
            if self.decision else "- Go-ahead: not needed (simulated body)",
            f"- Device: {a7ii.MODEL}, USB id {USB_ID}, found by its hardware id in the Windows device list (WPD, "
            f"stock driver), firmware {self.cam.identity.firmware}; the serial number is in identity.json only",
            f"- Data origin: {self.origin}",
            f"- Bring-up plan: program {p.program}, ISO {p.iso}, f/{p.f_number:g}, shutter "
            f"{Fraction(p.shutter_s).limit_denominator(10000)} s ({p.shutter_s:.6f} s), Quality RAW, RAW File Type "
            "Uncompressed (no PTP property: both file checks prove it), focus MF, single shooting, 3:2",
            "- Settings the body declares settable over USB (descriptors.json): "
            + (", ".join(f"{n} {'yes' if v else 'no'}" for n, v in settable.items()) or "not read"),
            "- Settings step (D-70a; settings_write.json): "
            + ("not run (--no-write)" if not p.writes else "not reached" if self.write_rows is None else
               "; ".join(_write_text(r) for r in self.write_rows)),
            f"- Releases: {len(done)} of {self.n} through the plug-in's release path (S1 half press, S2 full press); "
            f"each file transferred by GetObject, written durably and checked by {OWN_CHECK} and by kdic's per-file "
            f"conditions ({BOUNDARY})",
            "- Writes to the camera: PriorityMode 0xD25A = 1 (the handshake, which PC Remote control needs), the "
            "settings step's writes, the S1/S2 presses and, at the end, PriorityMode 0xD25A = 0 ("
            + ((self.control or {}).get("text") or "not reached") + "); no delete, no format, no "
            "firmware or storage operation (ptp_log.json lists every operation sent)",
            f"- Copy on the camera's own card (D-70b): not shown by the protocol; see results.json card_copy and "
            f"run `kdic-acquire card-check {self.w.path.name} <card DCIM folder>`",
            f"- Release to file on disk (upper bound): median {lat['median']} ms, {lat['min']}-{lat['max']} ms over "
            f"{lat['n']} releases" if lat["n"] else "- Release to file on disk: no file was taken",
            f"- Command: `{self.command or 'kdic_acquire.sony.bringup.bringup() called from Python'}`", "",
            "Capabilities of the a7 II plug-in:"]
        lines += [f"- {c['verdict']} {c['name']}: {c['evidence']}" for c in caps]
        lines += ["", "Files: manifest.json, identity.json, descriptors.json, settings_write.json (when the plan "
                      "writes), settings.json, camera/img_NNNNNN.ARW and .json (per release: timing events, both file "
                      "checks, latencies, card copy), timings.csv, results.json, ptp_log.json, run_end.json, and "
                      "SHA256SUMS when sealed or INCOMPLETE.txt when not.", "",
                  "Check: `kdic-acquire verify <this folder>`."]
        return "\n".join(lines) + "\n"


def _write_text(r: dict) -> str:
    if r["status"] in ("written", "refused", "differs", "interrupted"):
        path = " -> ".join([str(r.get("before"))] + [f"{s['value']} ({s['role']}, {s['status']})" for s in r["writes"]])
        return f"{r['setting']}: {path}" + (f" ({r['reason']})" if r["status"] == "interrupted" else "")
    if r["status"] == "unchanged":
        return f"{r['setting']}: already {r.get('before')}, not written"
    return f"{r['setting']}: declined ({r['reason']})"
