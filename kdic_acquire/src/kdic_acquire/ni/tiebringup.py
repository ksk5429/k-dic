"""The clock-tie output bring-up of a real NI USB-6212 (D-69c; SA2): the first DO writes on the lab's 6212.

In order, into one dated write-once record (D-44b) named ``<date>_usb6212_tie_<session>_<HHMMSS>``:

1. Refused before the driver is asked anything: a DO line other than port1/line0, any AO channel, a tie input other
   than ai7, a train that would not end low (an odd number of edges) or is too short, too long, too fast or too slow.
2. Read-only checks: the driver listing, the device's identity (a USB-6212 that lists port1/line0), and the author's
   decision for ``ni_usb6212`` in ``kdic_acquire.approvals`` (never a plan or an option); without it the bring-up is
   refused (R-OUTPUT) before any record or task.
3. One AI task: ai7 only, DIFF, +-10 V, 10 kS/s, and no output task yet. A 0.5 s baseline: the tie input must read
   the line's pulled-down low level (``validation/monitor_speckle/TIE_WIRING.md``). A floating, high or noisy input
   ends the bring-up here, with no output task created and nothing written.
4. The output task on port1/line0, then the pulse train: ``n_edges`` writes ``gap_s`` apart (high, low, ...), each
   bracketed by host QPC stamps. The input must read the level just written in the first samples timed at least
   5 ms after the write (read within 0.1 s, so a line shorted to ground is not left high for long) and again before
   the next write; otherwise the train stops, and a line left high is written low.
5. Offline: the edges on the AI copy, linked to their writes by predicted time; none missing, none extra; every
   plateau at its level; and the host-DAQ tie fitted (``clocktie.fit_tie``) with every edge inside its write bracket
   plus the fit's own 3 sd (health view).

Nothing else is written: no analog output, no other line, no counter output, no device setting. A bring-up that runs
to its end is sealed whatever its verdict (``results.json`` and the README say PASSED or FAILED); one stopped by an
error (a device lost, a kill) is marked incomplete.
"""
from __future__ import annotations

import datetime as dt
import math
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .. import __version__, approvals
from .. import clock as ck
from .. import clocktie as ct
from ..devices import DeviceLost
from ..plan import DaqPlan
from ..record import RecordWriter, csv_line, folder_name
from ..refusal import refuse
from ..roots import lab_record_writer
from ..verify import verify_record
from . import usb6212 as ni
from . import usbid
from .bringup import _identity
from .tieanalysis import BAND_SOURCE, HIGH_BAND_V, LOW_BAND_V, analyse, band
from .tietexts import baseline_text, level_text, readme_text

TIE_DO_LINE = "port1/line0"
TIE_AI = "ai7"
N_EDGES = 20
EDGE_GAP_S = 0.5
EDGE_LIMITS = (2, 100)
GAP_LIMITS_S = (0.1, 5.0)
AI_RATE_HZ = 10_000.0
BASELINE_S = 0.5
TAIL_S = 0.5
POLL_S = 0.1
CHECK_SAMPLES = 50  # the last 5 ms before the next write: the online level check
# The early check after each write: samples whose acquisition time, counted from the start bracket's low stamp, is
# at least EARLY_S after the write's high stamp (so the start bracket's width and the DAQ rate error cannot place a
# sample from before the write in the window), EARLY_SAMPLES of them, read within EARLY_TIMEOUT_S. When the driver
# delivers them later than that, the check is undecided and the regular check before the next write decides.
EARLY_S = 0.005
# The DAQ clock's stated rate error: the 6212's onboard oscillator, 50 ppm (usb6212's "clock:onboard_oscillator_50ppm",
# the manifest's daq accuracy). A fast clock takes sample k earlier than the nominal rate says, by up to this fraction
# of the time since the start, so the first early sample is counted at the fastest rate (audit 2, ACQNI-1).
DAQ_RATE_ERROR = 50e-6
EARLY_SAMPLES = 20
EARLY_TIMEOUT_S = 0.1
EARLY_POLL_S = 0.01
BASELINE_SD_MAX_V = 0.05  # a floating input reads the rail with about 0.5 V sd (read-only bring-up, 2026-10-25)
TIE_PLAN = DaqPlan(rate_hz=AI_RATE_HZ, channels=(), tie_ai_channel=TIE_AI, tie_do_line=TIE_DO_LINE)


@dataclass(frozen=True)
class TieResult:
    path: Path
    state: str  # sealed | incomplete
    passed: bool
    reason: str


def check_request(*, do_line: str, ai_channel: str, ao_channels: Sequence[str], n_edges: int, gap_s: float) -> None:
    """Refuse anything but the reserved tie line and input, no analog output, and a train that ends low."""
    if do_line != TIE_DO_LINE:
        raise refuse("R-OUTPUT", f"the tie bring-up writes only {TIE_DO_LINE} (D-69c); {do_line!r} was requested",
                     fix=f"Leave the DO line at {TIE_DO_LINE} (screw terminal 1, PFI 0/P1.0); no other line is "
                         "written on the real 6212.")
    if ao_channels:
        raise refuse("R-OUTPUT", f"no analog output is driven on the real 6212 (D-69c); requested: "
                                 f"{', '.join(ao_channels)}", fix="Remove the analog output from the command.")
    if ai_channel != TIE_AI:
        raise refuse("R-TIE", f"the tie is read back on the reserved input {TIE_AI}; {ai_channel!r} was requested",
                     fix=f"Leave --ai-channel at {TIE_AI} (P1.0 wired to AI 7, TIE_WIRING.md).",
                     next_step=f"Run the bring-up again with --ai-channel {TIE_AI}.")
    lo, hi = EDGE_LIMITS
    if isinstance(n_edges, bool) or not isinstance(n_edges, int) or not lo <= n_edges <= hi or n_edges % 2:
        raise refuse("R-TIE", f"the pulse train needs an even number of edges from {lo} to {hi}, so that the line "
                              f"ends low; {n_edges!r} was requested",
                     fix=f"Give --edges an even number from {lo} to {hi} (default {N_EDGES}).",
                     next_step="Run the bring-up again with an even number of edges.")
    if not GAP_LIMITS_S[0] <= float(gap_s) <= GAP_LIMITS_S[1]:
        raise refuse("R-TIE", f"the edges are {GAP_LIMITS_S[0]:g} to {GAP_LIMITS_S[1]:g} s apart; {gap_s!r} s was "
                              "requested",
                     fix=f"Give --gap from {GAP_LIMITS_S[0]:g} to {GAP_LIMITS_S[1]:g} s (default 0.5 s).",
                     next_step="Run the bring-up again with a gap in that range.")


class _Session:
    """The AI copy of the tie input and the writes on the tie line, as they happen, into the record's streams."""

    def __init__(self, w: RecordWriter, backend: Any, clock: ck.HostClock, rb: dict) -> None:
        self.w, self.backend, self.clock, self.rb = w, backend, clock, rb
        self.tie_k = list(rb["scan_order"]).index(TIE_AI)
        self.coeffs = tuple(rb["scaling"][TIE_AI])
        self.chunks: list[np.ndarray] = []
        self.n, self.level, self.start_lo_ns = 0, False, 0
        self.maybe_high = False  # a high write was attempted and no low write has succeeded since
        self.markers: list[ct.Marker] = []
        self.rows: list[dict] = []
        self.ai = w.open_stream("ai_int16.bin")
        self.blocks = w.open_stream("ai_blocks.csv")
        self.blocks.write(csv_line(["first_index", "n_samples", "read_host_lo_ns", "read_host_hi_ns"]))
        self.mfile = w.open_stream("markers.csv")
        self.mfile.write(csv_line(["write_index", "marker_seq", "edge", "level", "host_lo_ns", "host_hi_ns",
                                   "thread_id", "purpose"]))

    def read(self) -> None:
        b = ck.bracket(self.clock, self.backend.read)
        if b.result is None:
            return
        if b.result.first_index != self.n:
            raise DeviceLost(f"AI samples lost: expected sample {self.n}, got {b.result.first_index}")
        codes = np.ascontiguousarray(b.result.codes, dtype="<i2")
        self.ai.write(codes.tobytes())
        self.blocks.write(csv_line([b.result.first_index, codes.shape[0], b.lo, b.hi]))
        self.chunks.append(codes[:, self.tie_k].copy())
        self.n += codes.shape[0]

    def read_until(self, due_ns: int) -> None:
        while (left := due_ns - self.clock.now_ns()) > 0:
            self.clock.sleep_ns(min(int(POLL_S * 1e9), left))
            self.read()

    def volts(self, start: int = 0) -> np.ndarray:
        codes = np.concatenate(self.chunks) if self.chunks else np.zeros(0, dtype=np.int16)
        return ct.to_volts(codes[start:], self.coeffs)

    def level_now(self, level: bool, since: int) -> tuple[bool, float | None]:
        """The median of the last CHECK_SAMPLES read since sample ``since``, and whether it is in the level's band."""
        v = self.volts(since)
        if v.size < CHECK_SAMPLES:
            return False, None
        m = float(np.median(v[-CHECK_SAMPLES:]))
        lo, hi = band(level)
        return lo <= m <= hi, m

    def early_level(self, level: bool, write_hi_ns: int) -> tuple[bool | None, float | None]:
        """The early check after a write (EARLY_S): in band or not, and the median; (None, None) when undecided."""
        k = max(0, math.ceil((write_hi_ns + EARLY_S * 1e9 - self.start_lo_ns) * self.rb["rate_hz"] / 1e9
                             / (1.0 - DAQ_RATE_ERROR)))
        deadline = write_hi_ns + int(EARLY_TIMEOUT_S * 1e9)
        while self.n < k + EARLY_SAMPLES and self.clock.now_ns() < deadline:
            self.clock.sleep_ns(int(EARLY_POLL_S * 1e9))
            self.read()
        if self.n < k + EARLY_SAMPLES:
            return None, None
        m = float(np.median(self.volts(k)[:EARLY_SAMPLES]))
        lo, hi = band(level)
        return lo <= m <= hi, m

    def write(self, level: bool, *, seq: int, purpose: str) -> None:
        self.maybe_high = self.maybe_high or level  # before the call: the driver may switch the line, then fail
        b = ck.bracket(self.clock, self.backend.write_tie, level)
        self.level = level
        self.maybe_high = level
        edge = "active" if level else "inactive"
        self.markers.append(ct.Marker(seq, edge, b.lo, b.hi))
        row = {"write_index": len(self.rows), "marker_seq": seq, "edge": edge, "level": int(level),
               "host_lo_ns": b.lo, "host_hi_ns": b.hi, "thread_id": b.thread_id, "purpose": purpose}
        self.rows.append(row)
        self.mfile.write(csv_line(list(row.values())))

    def close_streams(self) -> None:
        for s in (self.ai, self.blocks, self.mfile):
            s.close()


def _baseline(s: _Session) -> dict:
    v = s.volts()
    med = float(np.median(v)) if v.size else None
    sd = float(np.std(v)) if v.size else None
    ok = v.size >= CHECK_SAMPLES and LOW_BAND_V[0] <= med <= LOW_BAND_V[1] and sd <= BASELINE_SD_MAX_V
    return {"n_samples": int(v.size), "median_v": med, "sd_v": sd, "band_v": list(LOW_BAND_V),
            "sd_max_v": BASELINE_SD_MAX_V, "in_band": bool(ok),
            "note": "before any output task: the line's pull-down to D GND, read through the tie wire"}


def _train(s: _Session, n_edges: int, gap_s: float) -> dict:
    s.backend.open_tie_output()
    t0, since, stopped, why, undecided = s.clock.now_ns(), 0, None, "", 0
    for i in range(n_edges + 1):
        if i:  # edge i (write i - 1): its level before the next write is due
            s.read_until(t0 + int(i * gap_s * 1e9))
            ok, m = s.level_now(s.level, since)
            if not ok:
                stopped, why = i, level_text(i, band(s.level), s.level, m)
                break
        if i == n_edges:
            break
        since = s.n
        s.write(i % 2 == 0, seq=i // 2, purpose="train")
        ok, m = s.early_level(s.level, s.markers[-1].hi)  # edge i + 1, right after its write
        undecided += ok is None
        if ok is False:
            stopped, why = i + 1, level_text(i + 1, band(s.level), s.level, m)
            break
    if stopped is not None and s.level:
        s.write(False, seq=(stopped - 1) // 2, purpose="return low after the stop")
    s.read_until(s.clock.now_ns() + int(TAIL_S * 1e9))
    return {"n_edges_planned": n_edges, "gap_s": gap_s, "complete": stopped is None, "stopped_at_edge": stopped,
            "stop_reason": why, "early_check": {"after_write_s": EARLY_S, "samples": EARLY_SAMPLES,
                                                "timeout_s": EARLY_TIMEOUT_S, "undecided": undecided}}


def _verdict(base: dict, train: dict, ana: dict) -> tuple[bool, str]:
    e, plats = ana["edges"], ana["plateaus"]
    checks = [
        (base["in_band"], baseline_text(base, HIGH_BAND_V[0])),
        (train["complete"], train["stop_reason"]),
        (not e["missing"], f"{len(e['missing'])} written edges missing on {TIE_AI}"),
        (not e["extra"], f"{len(e['extra'])} extra edges on {TIE_AI} that no write explains"),
        (all(p["in_band"] for p in plats), "a level outside its band after "
                                           f"{sum(not p['in_band'] for p in plats)} edges"),
        (ana["tie"]["ok"], f"the tie fit is not healthy ({ana['tie'].get('reason') or ana['tie'].get('fit')})"),
    ]
    failed = [text for ok, text in checks if not ok]
    if failed:
        return False, failed[0]
    return True, f"all {e['expected']} edges found on {TIE_AI} at their levels; tie fit healthy"


def _write_edges_csv(w: RecordWriter, table: list[dict]) -> None:
    out = w.open_stream("edges.csv")
    out.write(csv_line(["edge_index", "sample_index", "fraction", "edge", "t_daq_s", "marker_seq", "marker_edge",
                        "plateau_median_v", "plateau_in_band", "status"]))
    for k, t in enumerate(table):
        seq, kind = t["marker"] if t["marker"] else ("", "")
        out.write(csv_line([k, t["sample_index"], repr(t["fraction"]), t["edge"], repr(t["t_daq_s"]), seq, kind,
                            t["plateau_median_v"], t["plateau_in_band"], "ok" if t["marker"] else "extra"]))
    out.close()


def _open_checked(clock: ck.HostClock, nx: Any, device: str) -> tuple[Any, str]:
    """Read-only checks before any record: the device, its model, the reserved line, the author's decision."""
    backend = ni.NiUsb6212(clock, device=device, nidaqmx_module=nx)
    if f"{device}/{TIE_DO_LINE}" not in backend.dev.do_lines.channel_names:
        raise refuse("R-TIE", f"{device} lists no DO line {TIE_DO_LINE}",
                     fix=f"Choose the NI USB-6212 with --device (its {TIE_DO_LINE} is the tie line); "
                         "`kdic-acquire list` shows the devices.",
                     next_step="Run the bring-up again with that device.")
    ok, why = backend.outputs_permitted()
    if not ok:
        raise refuse("R-OUTPUT", f"the tie bring-up writes {TIE_DO_LINE} on the real 6212: {why}")
    return backend, approvals.real_device_outputs(ni.BACKEND_ID) or "NI simulated device"


def _start_record(root: Path | str, clock: ck.HostClock, nx: Any, backend: Any, *, session: str, when: Any,
                  decision: str, usb: dict, root_note: dict | None = None, root_policy: Any = None) -> RecordWriter:
    # the data origin comes from the opened device and the clock's kind (D-2's rule, lead rulings 227 LD 28 and 229
    # (h)); a simulated tie record goes where roots sends a simulated record, or is refused under the lab folder
    origin = "simulated" if backend.identity.simulated or clock.simulated else "physical"
    w = lab_record_writer(root, folder_name(when, devices="usb6212", purpose="tie", session=session), clock=clock,
                          policy=root_policy, data_origin=origin)  # checked again after the open, never created
    system = nx.system.System.local()
    ver = system.driver_version
    w.write_json("manifest.json", {
        "format": "kdic bringup 1", "kind": "usb6212 clock-tie output bring-up (D-69c)", "record": w.path.name,
        "created_local": when.isoformat(timespec="seconds"), "host_clock": ck.host_clock_record(clock, role="bringup"),
        "data_origin": origin, "approval": decision,
        "rule": f"AI read on {TIE_AI} only (DIFF, +-10 V); DO writes on {TIE_DO_LINE} only; no analog output, no "
                "other line, no counter output, no device setting; wiring as validation/monitor_speckle/TIE_WIRING.md",
        "software": {"kdic_acquire": __version__, "nidaqmx": str(getattr(nx, "__version__", "unknown")),
                     "ni_daqmx": f"{ver.major_version}.{ver.minor_version}.{ver.update_version}",
                     "python": platform.python_version()},
        **({"records_root": root_note} if root_note is not None else {})})  # W-G2
    w.write_json("listing.json", {"probe": ni.probe().to_dict(), "devices": [
        {"name": d.name, "product_type": d.product_type, "is_simulated": bool(d.is_simulated),
         "serial_num_hex": format(int(d.serial_num), "X")} for d in system.devices]})
    w.write_json("identity.json", dict(_identity(backend.dev), usb=usb))
    return w


def _run(w: RecordWriter, backend: Any, clock: ck.HostClock, *, n_edges: int, gap_s: float, decision: str,
         device: str, holder: list) -> dict:
    rb = backend.configure(TIE_PLAN, tie_output=False)
    s = _Session(w, backend, clock, rb)
    holder.append(s)
    start = ck.bracket(clock, backend.start)
    s.start_lo_ns = start.lo
    s.read_until(start.hi + int(BASELINE_S * 1e9))
    base = _baseline(s)
    if base["in_band"]:
        train = _train(s, n_edges, gap_s)
    else:
        train = {"n_edges_planned": n_edges, "gap_s": gap_s, "complete": False, "stopped_at_edge": 0,
                 "stop_reason": "not started: the baseline check failed"}
    summary = backend.stop()
    backend.close()
    s.close_streams()
    codes = np.concatenate(s.chunks) if s.chunks else np.zeros(0, dtype=np.int16)
    ana = analyse(codes, s.coeffs, s.tie_k, rb, s.markers, (start.lo, start.hi),
                  float(ck.host_clock_record(clock, role="bringup")["resolution_ns"] or 100))
    _write_edges_csv(w, ana["edges"].pop("table"))
    passed, reason = _verdict(base, train, ana)
    return {"format": "kdic usb6212 tie bringup 1", "passed": passed, "verdict": reason, "readback": rb,
            "start_bracket": start.entry("daq_start"), "samples_per_channel": s.n, "summary": summary,
            "outputs": {"line": f"{device}/{TIE_DO_LINE}", "n_writes": len(s.rows),
                        "levels_written": [r["level"] for r in s.rows], "analog_output": "none",
                        "other_lines": "none", "counter_output": "none", "approval": decision,
                        "output_task": "created after the baseline check" if base["in_band"] else "not created"},
            "train": train, "markers": s.rows,
            "levels": {"baseline": base, "plateaus": ana["plateaus"], "high_band_v": list(HIGH_BAND_V),
                       "low_band_v": list(LOW_BAND_V), "band_source": BAND_SOURCE},
            "edges": ana["edges"], "tie": ana["tie"]}


def _fail(w: RecordWriter, backend: Any, holder: list, exc: BaseException, ctx: dict) -> str:
    """Return the line low if it may be high, close the device, mark the record incomplete; the reason."""
    cause = exc.__cause__ if isinstance(exc, ck.BracketedError) and exc.__cause__ else exc
    reason = f"tie bring-up stopped by an error: {type(cause).__name__}: {cause}"
    s = holder[0] if holder else None
    if s is not None and s.maybe_high:
        try:
            s.write(False, seq=s.markers[-1].seq if s.markers else 0, purpose="return low after the error")
        except Exception as again:  # the device may be gone; the record says so
            reason += f"; the line could not be written low ({type(again).__name__})"
    backend.close()
    if not w.has("run_end.json"):
        w.write_json("run_end.json", {"format": "kdic run_end 1", "clean": False, "end_reason": reason})
    w.mark_incomplete(reason, readme_text(dict(ctx, state="INCOMPLETE", verdict=reason, results=None)))
    return reason


def tie_bringup(root: Path | str, *, device: str = "Dev1", session: str = "s53", nidaqmx_module: Any | None = None,
                clock: ck.HostClock | None = None, now_local: Any = None, command: str | None = None,
                do_line: str = TIE_DO_LINE, ai_channel: str = TIE_AI, ao_channels: Sequence[str] = (),
                n_edges: int = N_EDGES, gap_s: float = EDGE_GAP_S, root_note: dict | None = None,
                root_policy: Any = None) -> TieResult:
    """Run the D-69c clock-tie output bring-up and return its record and verdict (module docstring); the manifest
    carries ``root_note`` (W-G2). With ``root_policy`` (the command's) the root is checked again just before the
    writer, which never creates it."""
    check_request(do_line=do_line, ai_channel=ai_channel, ao_channels=tuple(ao_channels), n_edges=n_edges,
                  gap_s=gap_s)
    clock = clock or ck.HostClock()
    nx = ni._nidaqmx(nidaqmx_module)
    backend, decision = _open_checked(clock, nx, device)
    when = (now_local or dt.datetime.now)()
    try:
        usb = usbid.read(backend.dev.product_type)  # the running id from the Windows device list (kit review N2)
    except BaseException:
        backend.close()
        raise
    ctx = {"device": device, "usb": usbid.readme_words(usb), "session": session, "when": when, "command": command,
           "decision": decision, "n_edges": n_edges, "gap_s": gap_s, "version": __version__}
    try:
        w = _start_record(root, clock, nx, backend, session=session, when=when, decision=decision, usb=usb,
                          root_note=root_note, root_policy=root_policy)
    except BaseException:
        backend.close()
        raise
    holder: list = []
    try:
        results = _run(w, backend, clock, n_edges=n_edges, gap_s=gap_s, decision=decision, device=device,
                       holder=holder)
        w.write_json("results.json", results)
        w.write_json("run_end.json", {"format": "kdic run_end 1", "clean": True,
                                      "end_reason": f"tie bring-up completed: {'PASSED' if results['passed'] else 'FAILED'}",
                                      "t_end": {"host_mono_ns": clock.now_ns(), "host_utc_ns": clock.utc_ns()}})
        w.seal(readme_text(dict(ctx, state="sealed", verdict=results["verdict"], results=results, name=w.path.name)))
    except Exception as exc:
        reason = _fail(w, backend, holder, exc, dict(ctx, name=w.path.name))
        return TieResult(w.path, "incomplete", False, reason)
    except BaseException as exc:  # a Ctrl+C: the record is marked, then the interrupt goes on
        _fail(w, backend, holder, exc, dict(ctx, name=w.path.name))
        raise
    if verify_record(w.path).state != "sealed":
        raise RuntimeError(f"tie bring-up record {w.path} did not verify")
    return TieResult(w.path, "sealed", bool(results["passed"]), results["verdict"])
