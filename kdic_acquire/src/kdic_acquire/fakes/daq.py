"""The fake DAQ for Training mode and tests (R_DAQ section 6.6): a USB-6212 layout (8 DIFF inputs, 400 kS/s,
int16 codes) on its own clock, with a planted epoch (the true AI start trigger lies inside the start call) and a
planted rate error against the host clock. DO writes on the tie line appear as edges on the tie AI channel at
their true DAQ times; edges can be dropped and the device can disconnect. Every ability is SIMULATED.
A sensor log (``open_sensor_log``) is read one scan at a time on the host clock, without the DAQ clock or the tie:
each named sensor reads inside its expected range, or the voltage planted on its input (``sensor_volts``, for
example {"ai0": 10.62} for an input at the rail).

Clock model: host_ns = epoch_host_ns + (1 + rate_ppm * 1e-6) * 1e9 * t_daq_s, with t_daq = 0 at the AI start
trigger. NI's own simulated devices return counter data as 0 and do not simulate timing, hence this fake.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .. import __version__
from ..clock import HostClock
from ..devices import AiBlock, Availability, BackendInfo, Capability, DeviceIdentity, DeviceLost, Status
from ..sensors import SOFTWARE_TIMED, check_channels

BACKEND_ID = "fake_daq"
MODEL = "K-DIC simulated DAQ (USB-6212 layout)"
CODE_V = 10.0 / 32768.0  # volts per code on the +-10 V range
TIMEBASE_HZ = 20e6


class FakeDaq:
    def __init__(self, clock: HostClock, *, rate_ppm: float = 120.0, seed: int = 7, start_latency_ns: int = 800_000,
                 trigger_fraction: float = 0.4, do_latency_ns: tuple[int, int] = (300_000, 1_000_000),
                 noise_v: float = 0.001, drop_edges: tuple[int, ...] = (), disconnect_at_s: float | None = None,
                 tie_high_v: float = 5.0, serial: str = "SIM-DAQ-0001", sensor_volts: dict | None = None,
                 scan_latency_ns: int = 1_000_000) -> None:
        self.clock = clock
        self.rate_ppm, self.noise_v, self.tie_high_v = float(rate_ppm), float(noise_v), float(tie_high_v)
        self.start_latency_ns, self.trigger_fraction = int(start_latency_ns), float(trigger_fraction)
        self.do_latency_ns, self.drop_edges = tuple(do_latency_ns), frozenset(drop_edges)
        self.disconnect_at_s = disconnect_at_s
        self.sensor_volts, self.scan_latency_ns = dict(sensor_volts or {}), int(scan_latency_ns)
        self._log, self._log_t0, self._step = None, 0, 0
        self.rng = np.random.default_rng(seed)
        self.identity = DeviceIdentity("daq", BACKEND_ID, MODEL, serial, firmware=f"sim {__version__}",
                                       driver="none (simulated)", simulated=True,
                                       token="sim-daq")
        self.readback: dict | None = None
        self.epoch_ns: int | None = None
        self.next_index = 0
        self._edges_t: list[float] = []
        self._edges_level: list[int] = []
        self._load: list[tuple[float, float]] = [(-math.inf, 0.0)]
        self._active_seq = -1
        self._dropping = False

    def capabilities(self) -> tuple[Capability, ...]:
        note = "simulated device: no hardware ability is claimed"
        names = ("ai:diff_16bit", "ai:one_task_one_rate", "ai:on_demand_scan", "do:static_tie_line",
                 "clock:onboard_oscillator",
                 "time_stamp:ai_start_trigger")
        return tuple(Capability(n, Status.SIMULATED, note=note) for n in names)

    def configure(self, plan: Any) -> dict:
        plan.validate(max_diff_inputs=8, max_aggregate_hz=400_000.0)
        chans = list(plan.all_ai_channels())
        rate = TIMEBASE_HZ / round(TIMEBASE_HZ / plan.rate_hz)
        padded = 1.0 / (2.5e-6 + 10e-6)  # fastest conversion plus 10 us padding (R_DAQ section 2.2)
        conv = padded if rate * len(chans) <= padded else rate * len(chans)
        self._plan, self._chans = plan, chans
        self.readback = {
            "device": "sim0", "rate_hz": rate, "ai_conv_rate_hz": conv, "sample_to_convert_s": 3 / TIMEBASE_HZ,
            "start_delay_s": 2 / TIMEBASE_HZ, "scan_order": chans, "terminal": "DIFF",
            "range_v": {c: 10.0 for c in chans}, "scaling": {c: [0.0, CODE_V] for c in chans}, "dtype": "int16",
            "input_buf_size": int(rate * 10), "tie": {"do_line": plan.tie_do_line, "ai_channel": plan.tie_ai_channel},
        }
        return dict(self.readback)

    def _t_daq(self, host_ns: float) -> float:
        return (host_ns - self.epoch_ns) / (1e9 * (1.0 + self.rate_ppm * 1e-6))

    def start(self) -> None:
        if self.readback is None:
            raise RuntimeError("configure before start")
        self.clock.sleep_ns(int(self.start_latency_ns * self.trigger_fraction))
        self.epoch_ns = self.clock.now_ns()
        self.clock.sleep_ns(self.start_latency_ns - int(self.start_latency_ns * self.trigger_fraction))

    def open_sensor_log(self, log: Any) -> dict:
        """The sensor log's on-demand scan: inputs only; nothing is written to the tie line."""
        check_channels(log, inputs=tuple(f"ai{i}" for i in range(7)), tie_channel="ai7", model=MODEL)
        self._log, self._log_t0 = log, self.clock.now_ns()
        return {"device": "sim0", "timing": SOFTWARE_TIMED, "units": "volts", "output_task": "none",
                "channels": [{"physical": s.physical, "terminal": s.terminal, "range_v": s.range_v,
                              "range_low_v": -s.range_v, "range_requested_v": s.range_v} for s in log.sensors]}

    def read_scan(self) -> tuple[float, ...]:
        if self._log is None:
            raise RuntimeError("open the sensor log before reading it")
        if self.disconnect_at_s is not None and (self.clock.now_ns() - self._log_t0) / 1e9 >= self.disconnect_at_s:
            raise DeviceLost(f"{MODEL}: simulated disconnect at {self.disconnect_at_s} s")
        self.clock.sleep_ns(self.scan_latency_ns)
        volts = []
        for s in self._log.sensors:
            planted = self.sensor_volts.get(s.physical)
            if planted is None:  # inside the expected range, a twentieth of it further with each step
                share = min(0.5 + 0.05 * self._step, 0.9)
                planted = s.volts(s.expected_min + share * (s.expected_max - s.expected_min))
            volts.append(float(planted + self.rng.normal(0.0, self.noise_v)))
        return tuple(volts)

    def close_sensor_log(self) -> dict:
        self._log = None
        return {"errors": []}

    def on_step(self, step_index: int, label: str) -> None:
        self._step = int(step_index)
        if self.epoch_ns is not None:
            self._load.append((self._t_daq(self.clock.now_ns()), 0.5 * step_index))

    def read(self) -> AiBlock | None:
        if self.epoch_ns is None:
            return None
        t_now = self._t_daq(self.clock.now_ns())
        if self.disconnect_at_s is not None and t_now >= self.disconnect_at_s:
            raise DeviceLost(f"{MODEL}: simulated disconnect at {self.disconnect_at_s} s")
        rb = self.readback
        fs, n_total = rb["rate_hz"], int(math.floor((t_now - rb["start_delay_s"]) * rb["rate_hz"])) + 1
        n = n_total - self.next_index
        if n <= 0:
            return None
        i = np.arange(self.next_index, n_total, dtype=np.float64)
        cols = []
        for k, ch in enumerate(self._chans):
            t = rb["start_delay_s"] + rb["sample_to_convert_s"] + k / rb["ai_conv_rate_hz"] + i / fs
            if ch == self._plan.tie_ai_channel:
                pos = np.searchsorted(np.array(self._edges_t), t, side="right")
                levels = np.concatenate([[0], np.array(self._edges_level, dtype=np.int64)])[pos]
                v = levels * self.tie_high_v
            else:
                lt = np.array([p[0] for p in self._load])
                v = np.array([p[1] for p in self._load])[np.searchsorted(lt, t, side="right") - 1]
            v = v + self.rng.normal(0.0, self.noise_v, v.shape)
            cols.append(np.clip(np.rint(v / CODE_V), -32768, 32767).astype(np.int16))
        block = AiBlock(self.next_index, np.stack(cols, axis=1))
        self.next_index = n_total
        return block

    def outputs_permitted(self) -> tuple[bool, str]:
        return True, "simulated device: outputs are always allowed"

    def write_tie(self, level: bool) -> None:
        lat = self.rng.uniform(*self.do_latency_ns)
        lam = self.rng.uniform(0.0, 1.0)
        self.clock.sleep_ns(int(lat * lam))
        t_true = self.clock.now_ns()
        self.clock.sleep_ns(int(lat) - int(lat * lam))
        if level:
            self._active_seq += 1
            self._dropping = self._active_seq in self.drop_edges
        if self._dropping or self.epoch_ns is None:
            return
        self._edges_t.append(self._t_daq(t_true))
        self._edges_level.append(1 if level else 0)

    def stop(self) -> dict:
        return {"samples_acquired": self.next_index, "errors": [], "overflows": 0}

    def simulation_truth(self) -> dict:
        return {"clock_model": "host_ns = epoch_host_ns + (1 + rate_ppm * 1e-6) * 1e9 * t_daq_s",
                "epoch_host_ns": self.epoch_ns, "rate_ppm": self.rate_ppm,
                "dropped_markers": sorted(self.drop_edges), "do_latency_ns": list(self.do_latency_ns),
                "load_steps_v": [[t, v] for t, v in self._load[1:]], "sensor_volts_planted": self.sensor_volts}

    def close(self) -> None:
        pass


def _open(clock: HostClock, **options: Any) -> FakeDaq:
    return FakeDaq(clock, **options)


def backend_info() -> BackendInfo:
    return BackendInfo(BACKEND_ID, "daq", MODEL, "Simulated DAQ (Training)", True,
                       probe=lambda: Availability("ready", "simulated DAQ, always available"), open=_open,
                       discover=lambda: [{"device": "sim0", "model": MODEL}], version=__version__)
