"""The sensor log of one run (X7-DAQLOG): the check before the series, then one scan of the plan's named sensors
per period for the whole photo series, each stamped with the host bracket of its own read call, and each saved
photo's host bracket beside the scan nearest to it.

Software-timed on the host clock: the device is asked for one on-demand scan at a time, so no DAQ sample clock, no
clock-tie input stream and no marker exist in a logging run, and ``marker`` writes nothing. Analog inputs only: this
module calls ``open_sensor_log``, ``read_scan`` and ``close_sensor_log`` of the DAQ backend and nothing else
(D-69c, D-77b: no output, no hardware tie). Nothing here maps or interpolates a time; the photo table selects the
nearest scan, it never computes a value between scans (V13).
"""
from __future__ import annotations

import statistics
import threading
from collections import deque
from typing import Any, Callable

from . import clock as ck
from . import sensors as sn
from .record import RecordWriter, csv_line
from .refusal import refuse

PRECHECK_SCANS = 10      # the check before the series: this many scans, at the plan's rate but at most 0.1 s apart
PRECHECK_GAP_S = 0.1
KEEP_SCANS = 6000        # scans kept in memory for the photo table (60 s at the fastest rate)
MAX_CHANGE_WARNINGS = 5  # per sensor: a flag that comes or goes during the series is announced this often


def _read(daq: Any, clock: ck.HostClock) -> ck.Bracket:
    """One scan, bracketed on this thread; a device error comes out as itself (DeviceLost, a refusal)."""
    try:
        return ck.bracket(clock, daq.read_scan)
    except ck.BracketedError as exc:
        if isinstance(exc.__cause__, Exception):
            raise exc.__cause__ from None
        raise


def check_sensors(daq: Any, log: sn.SensorLog, clock: ck.HostClock) -> dict:
    """Open the log's analog-input task and read a few scans before any record exists: each channel's level, and a
    plain warning for a channel at the rail or outside its expected range. The task stays open for the run."""
    if not hasattr(daq, "open_sensor_log"):
        raise refuse("R-CAP", f"{daq.identity.model} cannot log sensors: its backend has no on-demand analog-input "
                              "scan")
    readback = daq.open_sensor_log(log)
    ranges = [c["range_v"] for c in readback["channels"]]
    gap_ns = int(min(1.0 / log.rate_hz, PRECHECK_GAP_S) * 1e9)
    try:
        scans = []
        for i in range(PRECHECK_SCANS):
            if i:
                clock.sleep_ns(gap_ns)
            scans.append(tuple(float(v) for v in _read(daq, clock).result))
    except BaseException:
        daq.close_sensor_log()
        raise
    channels, warnings = [], []
    for k, s in enumerate(log.sensors):
        volts = [scan[k] for scan in scans]
        flags = [sn.flag_of(s, v, ranges[k]) for v in volts]
        n_rail, n_out = flags.count(sn.RAIL), flags.count(sn.OUT_OF_RANGE)
        row = {"name": s.name, "physical": s.physical, "n_scans": len(volts), "range_v": ranges[k],
               "mean_v": statistics.fmean(volts), "min_v": min(volts), "max_v": max(volts),
               "sd_v": statistics.pstdev(volts), "n_rail": n_rail, "n_out_of_range": n_out,
               "flag": sn.RAIL if n_rail else sn.OUT_OF_RANGE if n_out else ""}
        channels.append(row)
        if row["flag"]:
            warnings.append(sn.warning(s, row))
    return {"readback": readback, "n_scans": len(scans), "channels": channels, "warnings": warnings}


def _gap_ns(scan: tuple, lo: int, hi: int) -> int:
    """Host time between a scan's bracket and a photo's: negative before it, positive after it, 0 when they overlap."""
    if scan[2] < lo:
        return scan[2] - lo
    return scan[1] - hi if scan[1] > hi else 0


class SensorSession:
    """The run's log. It stands where the clock-tie DaqSession stands in a tie run (``error``, ``marker``,
    ``checkpoint``, ``stop``), so the run's lifecycle is the same; ``photo`` adds each saved image."""

    def __init__(self, daq: Any, log: sn.SensorLog, check: dict, writer: RecordWriter, clock: ck.HostClock, *,
                 run_id: str, data_origin: str, emit: Callable[..., None]) -> None:
        self.daq, self.log, self.check, self.w, self.clock = daq, log, check, writer, clock
        self.run_id, self.data_origin, self.emit = run_id, data_origin, emit
        self.sensors = log.sensors
        self.ranges = [c["range_v"] for c in check["readback"]["channels"]]
        self.period_ns = int(round(1e9 / log.rate_hz))
        self.n, self.n_late, self.errors = 0, 0, []
        self._timer: ck.Timer | None = None
        self._lock = threading.Lock()
        self._recent: deque = deque(maxlen=KEEP_SCANS)
        self._counts = {s.name: {"physical": s.physical, "n_rail": 0, "n_out_of_range": 0, "min_v": None,
                                 "max_v": None} for s in self.sensors}
        self._last = [c["flag"] for c in check["channels"]]  # the check warned about these already
        self._announced = [0] * len(self.sensors)
        self._span: list[int | None] = [None, None]

    @property
    def error(self) -> BaseException | None:
        err = self._timer.error if self._timer is not None else None
        return err.__cause__ if isinstance(err, ck.BracketedError) and err.__cause__ else err

    def start(self) -> None:
        rb = self.check["readback"]
        self.w.write_json("sensors/sensors.json", {
            "format": sn.FORMAT, "run_id": self.run_id, "data_origin": self.data_origin,
            "rate_requested_hz": self.log.rate_hz, "timing": sn.SOFTWARE_TIMED, "alignment": sn.ALIGNMENT,
            "device": {"backend_id": self.daq.identity.backend_id, "model": self.daq.identity.model,
                       "identity": "devices.json", **{k: v for k, v in rb.items() if k != "channels"}},
            "channels": [sn.channel_doc(s, c) for s, c in zip(self.sensors, rb["channels"])],
            "unnamed_inputs": sn.UNNAMED, "flags": sn.FLAG_TEXTS,
            "files": {"samples": "sensors/samples.csv", "photos": "sensors/photos.csv"},
            "check_before_series": {k: self.check[k] for k in ("n_scans", "channels", "warnings")}})
        value_columns = [c for s in self.sensors for c in s.columns]
        self.samples = self.w.open_stream("sensors/samples.csv")
        self.samples.write(csv_line(["scan_index", "read_host_lo_ns", "read_host_hi_ns", *value_columns, "flags"]))
        self.photos = self.w.open_stream("sensors/photos.csv")
        self.photos.write(csv_line(["frame_index", "file_name", "photo_host_lo_ns", "photo_host_hi_ns",
                                    "photo_time_basis", "nearest_scan_index", "scan_host_lo_ns", "scan_host_hi_ns",
                                    "scan_gap_ms", *value_columns, "flags"]))
        self._scan()  # the first scan comes before the first photo
        self._due = self.clock.now_ns() + self.period_ns
        self._timer = self.clock.start_timer("sensor-log", self._due, self._tick)

    def _tick(self, now: int) -> int:
        self._scan()
        self._due += self.period_ns
        now = self.clock.now_ns()
        if self._due <= now:  # the read took longer than a period: scan again at once, never in a burst
            self.n_late += 1
            self._due = now
        return self._due

    def _scan(self) -> None:
        b = _read(self.daq, self.clock)
        volts = tuple(float(v) for v in b.result)
        values, flags = sn.cells(self.sensors, self.ranges, volts)
        text = sn.flags_text(self.sensors, flags)
        with self._lock:
            index = self.n
            self.samples.write(csv_line([index, b.lo, b.hi, *values, text]))
            self._recent.append((index, b.lo, b.hi, values, text))
            self.n += 1
            self._span = [b.lo if self._span[0] is None else self._span[0], b.hi]
            for s, v, f in zip(self.sensors, volts, flags):
                c = self._counts[s.name]
                c["n_rail"] += f == sn.RAIL
                c["n_out_of_range"] += f == sn.OUT_OF_RANGE
                c["min_v"] = v if c["min_v"] is None else min(c["min_v"], v)
                c["max_v"] = v if c["max_v"] is None else max(c["max_v"], v)
        self._announce(index, volts, flags)

    def _announce(self, index: int, volts: tuple[float, ...], flags: list[str]) -> None:
        """A plain warning when a sensor's flag comes or goes during the series (the scans carry the flags)."""
        for k, (s, v, f) in enumerate(zip(self.sensors, volts, flags)):
            if f == self._last[k]:
                continue
            self._last[k] = f
            self._announced[k] += 1
            if self._announced[k] > MAX_CHANGE_WARNINGS:
                continue
            what = f"is flagged {f}" if f else "reads inside its range again"
            more = ("; further changes of this sensor are not announced (see the flags column of "
                    "sensors/samples.csv)" if self._announced[k] == MAX_CHANGE_WARNINGS else "")
            self.emit("warning", text=f"sensor {s.name} ({s.physical}) {what} from scan {index} on ({v:.3f} V); "
                                      f"every scan carries its flag in the record{more}")

    def marker(self, reason: str, wait: bool = True) -> None:
        """No clock-tie marker exists in a logging run: nothing is written to any line."""
        return None

    def checkpoint(self) -> None:
        """Make the scans and the photo rows written so far durable (each image's checkpoint, AS-04)."""
        with self._lock:
            for s in (self.samples, self.photos):
                if not s.closed:
                    s.flush(durable=True)

    def photo(self, frame_index: int, file_name: str, capture: ck.Bracket, timing: Any = ()) -> None:
        """One saved photo beside the scan nearest to it on the host clock (the earliest of equally near scans). The
        photo's time is the host bracket of the camera's release command where it gives one, else of the capture
        call."""
        lo, hi, basis = capture.lo, capture.hi, "capture call"
        for t in timing:
            if t.get("event") == "command_issued" and "lo" in t:
                lo, hi, basis = t["lo"], t["hi"], "release command"
        with self._lock:
            near = min(self._recent, key=lambda r: (abs(_gap_ns(r, lo, hi)), r[0]))
            self.photos.write(csv_line([frame_index, file_name, lo, hi, basis, near[0], near[1], near[2],
                                        f"{_gap_ns(near, lo, hi) / 1e6:.3f}", *near[3], near[4]]))

    def stop(self, *, clean: bool) -> dict:
        """End the log: a last scan after the last photo while the device still answers, then close the input task
        and the files. ``clean`` is the run's own end."""
        if self._timer is not None:
            self._timer.stop()
        if self.error is None:
            try:
                self._scan()
            except Exception as exc:  # recorded; the run is then not clean
                self.errors.append(f"closing scan: {type(exc).__name__}: {exc}")
        try:
            closed = dict(self.daq.close_sensor_log())
        except Exception as exc:
            closed = {"stop_error": f"{type(exc).__name__}: {exc}"}
        for s in (getattr(self, "samples", None), getattr(self, "photos", None)):
            if s is not None:  # a log whose start failed before its files were opened has none to close
                s.close()
        self.summary = {"scans": self.n, "late_scans": self.n_late, "rate_requested_hz": self.log.rate_hz,
                        "first_scan_host_lo_ns": self._span[0], "last_scan_host_hi_ns": self._span[1],
                        "channels": self._counts}
        return dict(closed, sensor_log=self.summary, errors=self.errors + list(closed.get("errors", [])),
                    timer_error=None if self.error is None else f"{type(self.error).__name__}: {self.error}")
