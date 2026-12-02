"""One DAQ run inside a record: the start file, the epoch bracket, the AI stream (raw int16 codes), the read
brackets, the clock-tie markers (about 1 per second with a seeded jitter, one just before each image and one
after the last), and at the end the tie edges found on the AI copy, linked to their markers where one link only
is possible (FRAME_TIMES v2 draft producer files). The DAQ clock is the master clock of the run; nothing here
maps or fits a time."""
from __future__ import annotations

import random
import threading
from typing import Any, Callable

import numpy as np

from . import clock as ck
from . import clocktie as ct
from . import recordtexts as texts
from .devices import DeviceLost
from .record import RecordWriter, csv_line as _csv_line

POLL_S = 0.1
_CARRY, _GUARD = 16, 6


class _EdgeTracker:
    """Finds tie edges block by block, carrying a few samples across block boundaries."""

    def __init__(self, coeffs: tuple[float, ...]) -> None:
        self.coeffs, self.edges = coeffs, []
        self._buf, self._first, self._last = np.zeros(0, dtype=np.int16), 0, -10**12

    def feed(self, codes: np.ndarray, first_index: int, final: bool = False) -> None:
        first = self._first if self._buf.size else first_index
        buf = np.concatenate([self._buf, codes]) if self._buf.size else np.asarray(codes)
        limit = first + buf.size - (0 if final else _GUARD)
        for e in ct.detect_edges(buf, self.coeffs, first_index=first):
            if e.index < limit and e.index - self._last >= ct.MIN_EDGE_GAP_SAMPLES:
                self.edges.append(e)
                self._last = e.index
        keep = buf[-_CARRY:]
        self._first, self._buf = first + buf.size - keep.size, keep


class DaqSession:
    def __init__(self, daq: Any, plan: Any, readback: dict, writer: RecordWriter, clock: ck.HostClock, *,
                 run_id: str, data_origin: str, outputs: tuple[bool, str], emit: Callable[..., None]) -> None:
        self.daq, self.plan, self.rb, self.w, self.clock = daq, plan, readback, writer, clock
        self.run_id, self.data_origin, self.outputs, self.emit = run_id, data_origin, outputs, emit
        self.master_clock_id = texts.daq_clock_id(daq.identity)
        self.tie_index = list(readback["scan_order"]).index(plan.tie_ai_channel)
        self.tracker = _EdgeTracker(tuple(readback["scaling"][plan.tie_ai_channel]))
        self.markers: list[ct.Marker] = []
        self.next_index = 0
        self.epoch: tuple[int, int] | None = None
        self._do_lock, self._io_lock = threading.Lock(), threading.Lock()
        self._rng = random.Random(plan.marker_seed)
        self._seq, self._last_low_ns = 0, -10**18
        self._timers: list[ck.Timer] = []
        self.errors: list[str] = []

    @property
    def error(self) -> BaseException | None:
        for t in self._timers:
            if t.error is not None:
                err = t.error
                return err.__cause__ if isinstance(err, ck.BracketedError) and err.__cause__ else err
        return None

    def start(self) -> None:
        caps_rows, caps_sha = texts.capabilities_doc(self.daq.capabilities())
        self.w.write_json("daq/timebase_raw.json", texts.timebase_raw(
            run_id=self.run_id, data_origin=self.data_origin, identity=self.daq.identity, plan=self.plan,
            readback=self.rb, master_clock_id=self.master_clock_id, outputs=self.outputs, caps_sha256=caps_sha))
        self.ai = self.w.open_stream("daq/ai_int16.bin")
        self.blocks = self.w.open_stream("daq/blocks.csv")
        self.blocks.write(_csv_line(["first_index", "n_samples", "read_host_lo_ns", "read_host_hi_ns"]))
        self.mstream = self.w.open_stream("daq/markers.csv")
        self.mstream.write(_csv_line(["marker_seq", "edge", "level", "host_lo_ns", "host_hi_ns", "thread_id",
                                      "reason"]))
        b = ck.bracket(self.clock, self.daq.start)
        self.epoch = (b.lo, b.hi)
        self.w.write_json("daq/epoch.json", {
            "format": "kdic daq_epoch 1", "run_id": self.run_id, "clock": self.master_clock_id,
            "definition": "AI start trigger = DAQ t = 0; the host bracket encloses the software start of the AI task",
            "epoch": ck.timing_entry("epoch", self.master_clock_id, 0, unit="samples"),
            "host_bracket": b.entry("daq_start")})
        now = self.clock.now_ns()
        self._timers.append(self.clock.start_timer("daq-read", now + int(POLL_S * 1e9), self._read_tick))
        if self.outputs[0]:
            self._timers.append(self.clock.start_timer("daq-tie", now + self._gap_ns(), self._tie_tick))
        # Let the AI copy record a low baseline before the first marker: an edge at or before sample 0 cannot
        # be seen, so the first image's marker must come after the stream has started.
        self.clock.sleep_ns(int(2 * POLL_S * 1e9))

    def checkpoint(self) -> None:
        """Make the AI codes, the read brackets and the markers durable (each image's checkpoint, AS-04)."""
        for s in (self.ai, self.blocks, self.mstream):
            if not s.closed:
                s.flush(durable=True)

    def _gap_ns(self) -> int:
        p = self.plan
        return int((p.marker_interval_s + self._rng.uniform(-p.marker_jitter_s, p.marker_jitter_s)) * 1e9)

    def _read_tick(self, now: int) -> int:
        self.read_once()
        return self.clock.now_ns() + int(POLL_S * 1e9)

    def read_once(self, final: bool = False) -> None:
        with self._io_lock:
            b = ck.bracket(self.clock, self.daq.read)
            blk = b.result
            if blk is None:
                if final:
                    self.tracker.feed(np.zeros(0, dtype=np.int16), self.next_index, final=True)
                return
            if blk.first_index != self.next_index:
                raise DeviceLost(f"AI samples lost: expected sample {self.next_index}, got {blk.first_index}")
            codes = np.ascontiguousarray(blk.codes, dtype="<i2")
            self.ai.write(codes.tobytes())
            self.blocks.write(_csv_line([blk.first_index, codes.shape[0], b.lo, b.hi]))
            self.tracker.feed(codes[:, self.tie_index], blk.first_index, final=final)
            self.next_index += codes.shape[0]
        self.emit("daq_block", first_index=blk.first_index, n_samples=int(codes.shape[0]),
                  last_codes=[int(c) for c in codes[-1]])

    def _tie_tick(self, now: int) -> int:
        # A marker already in progress (one before an image) is never interleaved with a scheduled one: retry
        # just after it instead of waiting on the line's lock.
        if self.marker("schedule", wait=False) is None:
            return self.clock.now_ns() + int(2 * self.plan.marker_pulse_s * 1e9)
        return self.clock.now_ns() + self._gap_ns()

    def marker(self, reason: str, wait: bool = True) -> int | None:
        """One marker: the tie line high, a pulse, low; both writes bracketed on this thread."""
        if not self.outputs[0] or not self._do_lock.acquire(blocking=wait):
            return None
        try:
            # Keep the line low long enough between two markers for the AI copy to see the gap (a low then an
            # immediate high would read as one long pulse).
            gap_ns = int(max(self.plan.marker_pulse_s, 20 / self.rb["rate_hz"]) * 1e9)
            wait_ns = self._last_low_ns + gap_ns - self.clock.now_ns()
            if wait_ns > 0:
                self.clock.sleep_ns(wait_ns)
            seq = self._seq
            self._seq += 1
            try:
                hi = ck.bracket(self.clock, self.daq.write_tie, True)
            except BaseException:  # G4: the line may have gone high before the error came back
                self._return_low(f"the high write of marker {seq} failed")
                raise
            self._marker_row(seq, "active", 1, hi, reason)  # AS-12: kept even when the low write fails
            self.clock.sleep_ns(int(self.plan.marker_pulse_s * 1e9))
            try:
                lo = ck.bracket(self.clock, self.daq.write_tie, False)
            except BaseException:
                self._return_low(f"the low write of marker {seq} failed")
                raise
            self._last_low_ns = lo.hi
            self._marker_row(seq, "inactive", 0, lo, reason)
        finally:
            self._do_lock.release()
        self.emit("marker", marker_seq=seq, host_lo_ns=hi.lo, host_hi_ns=hi.hi, reason=reason)
        return seq

    def _marker_row(self, seq: int, edge: str, level: int, b: ck.Bracket, reason: str) -> None:
        self.markers.append(ct.Marker(seq, edge, b.lo, b.hi))
        self.mstream.write(_csv_line([seq, edge, level, b.lo, b.hi, b.thread_id, reason]))

    def _return_low(self, why: str) -> None:
        """One more low write after a failed tie write, so the line is not left high (AS-12, D-69c); in words."""
        try:
            self.daq.write_tie(False)
            self.errors.append(f"tie line: {why}; it was written low again")
        except Exception as exc:  # recorded; the run is then not clean
            self.errors.append(f"tie line: {why}, and the line may be left high ({type(exc).__name__}: {exc})")

    def stop(self, *, clean: bool) -> dict:
        """End the DAQ run: a last marker whenever the DAQ still answers (also after a camera fault or a stop, so
        the tie spans every image taken), the last samples, then the edges file. ``clean`` is the run's own end."""
        for t in self._timers[1:]:  # the scheduled markers stop first, so the closing marker is the last one
            t.stop()
        if self.error is None:
            try:
                self.marker("after the last image")
                self.clock.sleep_ns(int(3 * POLL_S * 1e9))
            except Exception as exc:  # recorded; the run is then not clean
                self.errors.append(f"closing marker: {type(exc).__name__}: {exc}")
        elif self.outputs[0] and len(self._timers) > 1 and self._timers[1].error is not None:
            self._return_low("the tie timer failed")  # AS-12: no closing marker, but the line goes low
        for t in self._timers:
            t.stop()
        try:
            if self.error is None:
                self.read_once(final=True)
        except Exception as exc:  # recorded; the run is then not clean
            self.errors.append(f"final read: {type(exc).__name__}: {exc}")
        try:
            summary = dict(self.daq.stop())
        except Exception as exc:
            summary = {"stop_error": f"{type(exc).__name__}: {exc}"}
        self._write_events()
        for s in (self.ai, self.blocks, self.mstream):
            s.close()
        summary.update(samples_written=self.next_index, markers=self._seq, errors=self.errors + summary.get(
            "errors", []), timer_error=None if self.error is None else f"{type(self.error).__name__}: {self.error}")
        return summary

    def _write_events(self) -> None:
        rb = self.rb
        off = ct.channel_offset_s(self.tie_index, conv_rate_hz=rb["ai_conv_rate_hz"],
                                  sample_to_convert_s=rb["sample_to_convert_s"], start_delay_s=rb["start_delay_s"])
        res = ct.pair_markers(self.markers, self.tracker.edges, start_bracket=self.epoch or (0, 0),
                              fs_hz=rb["rate_hz"], edge_offset_s=off)
        out = self.w.open_stream("daq/events.csv")
        out.write(_csv_line(["event_id", "kind", "source", "path_id", "clock_id", "raw_value", "raw_unit",
                             "raw_fraction", "edge", "link_marker_seq", "link_host_lo_ns", "link_host_hi_ns",
                             "status", "reason"]))
        n = 0
        refused, contested = set(res.ambiguous), set(res.contested_edges)
        for m in self.markers:
            e = res.links.get((m.seq, m.edge))
            row = [n, "marker_edge", "ai_copy", "tie_ai", self.master_clock_id]
            if e is None and (m.seq, m.edge) in refused:  # ruling 230, F15: a link is "ok" or it is not written
                row += ["", "samples", "", m.edge, m.seq, m.lo, m.hi, "ambiguous",
                        "more than one link between this write and the edges on the AI copy is possible, so none "
                        "is made"]
            elif e is None:
                row += ["", "samples", "", m.edge, m.seq, m.lo, m.hi, "edge_missing",
                        "no edge found on the AI copy within the pairing window"]
            else:
                row += [e.index, "samples", repr(e.fraction), m.edge, m.seq, m.lo, m.hi, "ok", ""]
            out.write(_csv_line(row))
            n += 1
        for e in res.unpaired_edges:
            out.write(_csv_line([n, "marker_edge", "ai_copy", "tie_ai", self.master_clock_id, e.index, "samples",
                                 repr(e.fraction), e.edge, "", "", "", "unpaired",
                                 "a write whose link is ambiguous could own it, so it is linked to none"
                                 if e in contested else "no marker write predicts it"]))
            n += 1
        out.close()
