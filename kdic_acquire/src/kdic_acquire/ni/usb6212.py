"""The NI USB-6212 backend through nidaqmx (D-59c; R_DAQ sections 2, 3.3, 6; session 55's R1-R6).

One AI task at one rate per run (default 10 kS/s; the coerced rate is stored), every channel differential on
+-range, continuous with a host buffer of at least 10 s, the clock-tie AI channel first in the scan; the scan order,
``ai_conv_rate``, the sample-to-convert delay and the start-trigger delay are read back and stored so that K-DIC
can correct each channel's time by its scan index. Each delay is stored raw with its units and converted with its
own timebase (the sample-to-convert delay with the AI convert-clock timebase, which the driver names by nidaqmx's
MIOAIConvertTimebaseSource enum, the start delay with the sample-clock timebase; R_DAQ M0), and the input range
stored is the one the device reads back. DAQ t = 0 is the AI start
trigger. One DO line is reserved for the tie; its output task exists only on an NI simulated device, or when the
lead has entered the author's decision in ``kdic_acquire.approvals`` (never from a run plan), and on the real device
only on port1/line0 (D-69c), whatever line a plan names. No analog output task is ever created. Raw int16 codes are
read with the device's scaling coefficients stored. A sensor log (``open_sensor_log``, ni/ailog.py) is another AI
task, without a sample clock and without any output task: one on-demand scan per request, in volts.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__, approvals
from ..clock import HostClock
from ..devices import AiBlock, Availability, BackendInfo, Capability, DeviceIdentity, DeviceLost, Status
from ..refusal import Refusal, refuse
from . import ailog

BACKEND_ID = "ni_usb6212"
MODEL = "NI USB-6212"
PRODUCT_TYPE = "USB-6212"
DOWNLOAD = "https://www.ni.com/en/support/downloads/drivers/download.ni-daq-mx.html"
DRIVER_DLLS = ("nicaiu.dll", "nicai_utf8.dll")
SELF_TEST_EVIDENCE = "raw_data/2026-10-25_usb6212_selftest_s53_022434"   # the record, named under the records root
DIFF_CHANNELS = tuple(f"ai{i}" for i in range(8))  # DIFF pairs ai0/ai8 .. ai7/ai15
MAX_AGGREGATE_HZ = 400_000.0
GONE_CODES = {-201003, -50405, -200087, -201104}  # device not present / removed / not responding
LOST_SAMPLES_CODES = {-200279, -200222, -200010, -200361}  # host buffer or device FIFO overflow
NO_OUTPUT_REASON = ("DO output on the real NI USB-6212 waits for the author's approval; the clock tie is configured "
                    "(reserved line and channel) and not provided in this run")
RESERVED_TIE_LINE = "port1/line0"  # D-69c: the one line the real 6212 may drive, whatever a plan names
UNVERIFIED = ("ai:diff_16bit", "ai:one_task_one_rate", "ai:readback_conv_rate", "ai:on_demand_scan",
              "do:static_tie_line",
              "clock:onboard_oscillator_50ppm", "time_stamp:ai_start_trigger", "counter:h2_on_demand",
              "counter:edge_timestamp", "host_tie:h1_do_to_ai")


def _system_dir() -> Path:
    return Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32"


def probe(system_dir: Path | None = None) -> Availability:
    """From files only: the NI-DAQmx driver DLL and the bundled nidaqmx package. Never opens a device."""
    folder = Path(system_dir) if system_dir is not None else _system_dir()
    if not any((folder / dll).is_file() for dll in DRIVER_DLLS):
        return Availability("driver_missing", "NI USB-6212: driver missing (NI-DAQmx is not installed on this PC)",
                            fix="Install NI-DAQmx; it is installed separately on each lab PC.", link=DOWNLOAD)
    if importlib.util.find_spec("nidaqmx") is None:
        return Availability("package_missing", "NI USB-6212: the nidaqmx package is not in this build",
                            fix="Use a build that bundles nidaqmx (kdic-acquire[ni]).")
    return Availability("ready", "NI-DAQmx driver found")


def _nidaqmx(module: Any | None) -> Any:
    if module is not None:
        return module
    try:
        import nidaqmx  # noqa: PLC0415 (loaded only when the backend is used)
        import nidaqmx.stream_readers  # noqa: F401
        import nidaqmx.system  # noqa: F401
    except ImportError as exc:
        raise refuse("R-DRIVER", f"the nidaqmx package could not be loaded ({exc})") from exc
    return nidaqmx


def discover(nidaqmx_module: Any | None = None) -> list[dict]:
    """Devices the NI driver lists (a driver query; no device is operated)."""
    nx = _nidaqmx(nidaqmx_module)
    try:
        system = nx.system.System.local()
        return [{"device": d.name, "model": d.product_type, "simulated": bool(d.is_simulated),
                 "serial": format(int(d.serial_num), "X")} for d in system.devices]
    except nx.errors.Error as exc:
        raise refuse("R-DRIVER", f"the NI driver did not answer: {exc}") from exc


NAMED_TIMEBASES_HZ = {"20MHzTimebase": 20e6, "80MHzTimebase": 80e6, "100kHzTimebase": 100e3}  # NI terminal names
# nidaqmx MIOAIConvertTimebaseSource members with a fixed rate. The driver gives the AI convert timebase as this enum,
# never as a terminal name (bench 2026-10-26: TWENTY_MHZ_TIMEBASE);
# SAME_AS_SAMP_TIMEBASE is the sample-clock timebase; SAME_AS_MASTER_TIMEBASE gives no rate and is refused.
CONVERT_TIMEBASES_HZ = {"TWENTY_MHZ_TIMEBASE": 20e6, "EIGHTY_MHZ_TIMEBASE": 80e6, "ONE_HUNDRED_MHZ_TIMEBASE": 100e6,
                        "EIGHT_MHZ_TIMEBASE": 8e6}


def _timebase_hz(src: str | None, samp_src: str | None, samp_hz: float) -> float | None:
    """The rate of a timebase named by the read-back, or None when the read-back does not determine it."""
    if not src:
        return None
    if samp_src and src == samp_src:
        return samp_hz
    return NAMED_TIMEBASES_HZ.get(src.rsplit("/", 1)[-1])


def _conv_timebase(value: Any, samp_src: str | None, samp_hz: float) -> tuple[str | None, float | None]:
    """The AI convert timebase as read back (the driver's MIOAIConvertTimebaseSource enum, or a terminal name) and
    its rate, or None where the read-back does not give it (the delay is then refused, never guessed)."""
    if value is None:
        return None, None
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return str(value), samp_hz if name == "SAME_AS_SAMP_TIMEBASE" else CONVERT_TIMEBASES_HZ.get(name)
    return str(value), _timebase_hz(str(value), samp_src, samp_hz)


def _delay(nx: Any, what: str, value: float, units: Any, timebase_src: str | None, timebase_hz: float | None,
           rate_hz: float) -> tuple[float, dict]:
    """A delay in seconds, converted with its own timebase, and its raw read-back (R_DAQ M0)."""
    u = nx.constants.DigitalWidthUnits
    raw = {"value": float(value), "units": units.name, "timebase_src": timebase_src, "timebase_hz": timebase_hz}
    if units == u.SECONDS:
        return float(value), raw
    if units == u.TICKS:
        if not timebase_hz:
            raise refuse("R-DEVICE", f"the {what} is {value:g} ticks of the timebase {timebase_src or 'not read back'}, "
                                     "whose rate the read-back does not give; the delay is not guessed")
        return float(value) / timebase_hz, raw
    return float(value) / rate_hz, raw  # SAMPLE_CLOCK_PERIODS


class NiUsb6212:
    def __init__(self, clock: HostClock, *, device: str = "Dev1", nidaqmx_module: Any | None = None) -> None:
        self.clock, self.nx, self.device = clock, _nidaqmx(nidaqmx_module), device
        try:
            system = self.nx.system.System.local()
            devs = {d.name: d for d in system.devices}
            ver = system.driver_version
        except self.nx.errors.Error as exc:
            raise refuse("R-DRIVER", f"the NI driver did not answer: {exc}") from exc
        if device not in devs:
            raise refuse("R-DEVICE", f"NI-DAQmx lists no device {device!r} (listed: {', '.join(devs) or 'none'})")
        self.dev = devs[device]
        if self.dev.product_type != PRODUCT_TYPE:
            raise refuse("R-DEVICE", f"{device} is a {self.dev.product_type}, not an {MODEL}")
        version = f"{ver.major_version}.{ver.minor_version}.{ver.update_version}"
        self.identity = DeviceIdentity("daq", BACKEND_ID, MODEL, format(int(self.dev.serial_num), "X"),
                                       driver="NI-DAQmx", driver_version=version,
                                       simulated=bool(self.dev.is_simulated), token="usb6212",
                                       extra={"device_name": device,
                                              "nidaqmx": str(getattr(self.nx, "__version__", "unknown"))})
        self.ai_task = self.do_task = self.log_task = self.reader = None
        self.plan, self.readback, self.next_index, self.errors = None, None, 0, []

    def capabilities(self) -> tuple[Capability, ...]:
        if self.identity.simulated:
            return tuple(Capability(n, Status.SIMULATED, note="NI simulated device")
                         for n in ("self_test",) + UNVERIFIED)
        caps = [Capability("self_test", Status.SUPPORTED, evidence=SELF_TEST_EVIDENCE)]
        caps += [Capability(n, Status.UNVERIFIED, note="not yet proven on the lab's 6212 by a raw_data record")
                 for n in UNVERIFIED]
        return tuple(caps)

    def outputs_permitted(self) -> tuple[bool, str]:
        """Simulated device: yes. Real device: only by the lead's build table (``approvals``), never by a plan."""
        if self.identity.simulated:
            return True, "NI simulated device: outputs are allowed"
        decision = approvals.real_device_outputs(BACKEND_ID)
        if decision:
            return True, f"outputs approved by the author ({decision}), enabled in this build by the lead"
        return False, NO_OUTPUT_REASON

    def configure(self, plan: Any, *, tie_output: bool = True) -> dict:
        """One AI task for the plan, and the tie line's output task when ``tie_output`` and outputs are permitted.
        ``tie_output=False`` creates no output task (the read-only bring-up; the D-69c tie bring-up, which opens it
        with ``open_tie_output`` only after the tie input reads its pulled-down low level)."""
        plan.validate(max_diff_inputs=len(DIFF_CHANNELS), max_aggregate_hz=MAX_AGGREGATE_HZ)
        chans = list(plan.all_ai_channels())
        bad = [c for c in chans if c not in DIFF_CHANNELS]
        if bad:
            raise refuse("R-RATE", f"{', '.join(bad)} cannot be differential inputs; the 6212's DIFF inputs are "
                                   f"ai0 to ai7 (each paired with ai8 to ai15)")
        do_line = f"{self.device}/{plan.tie_do_line}"
        if do_line not in self.dev.do_lines.channel_names:
            raise refuse("R-TIE", f"{plan.tie_do_line} is not a digital output line of {self.device} (DO lines: "
                                  f"{', '.join(n.split('/', 1)[1] for n in self.dev.do_lines.channel_names)})",
                         fix=f"Set the DAQ plan's tie_do_line to {RESERVED_TIE_LINE}, the tie line of the 6212 (D-69c).",
                         next_step="Edit the DAQ plan, then check again.")
        if tie_output and self.outputs_permitted()[0]:
            self._check_output_line(plan.tie_do_line)
        self.close()
        self.plan = plan
        C = self.nx.constants
        ranges = {plan.tie_ai_channel: 10.0} | {c.physical: float(c.range_v) for c in plan.channels}
        try:
            task = self.ai_task = self.nx.Task(f"kdic_ai_{self.device}")
            for ch in chans:
                task.ai_channels.add_ai_voltage_chan(f"{self.device}/{ch}", terminal_config=C.TerminalConfiguration.DIFF,
                                                     min_val=-ranges[ch], max_val=ranges[ch])
            buf = int(max(plan.rate_hz * 10, 10_000))
            task.timing.cfg_samp_clk_timing(plan.rate_hz, sample_mode=C.AcquisitionType.CONTINUOUS,
                                            samps_per_chan=buf)
            task.in_stream.input_buf_size = buf
            task.control(C.TaskMode.TASK_COMMIT)
            rate, tb = float(task.timing.samp_clk_rate), float(task.timing.samp_clk_timebase_rate)
            st, tm = task.triggers.start_trigger, task.timing
            samp_src = self._prop(tm, "samp_clk_timebase_src")
            conv_src, conv_hz = _conv_timebase(self._prop(tm, "ai_conv_timebase_src", text=False), samp_src, tb)
            s2c, s2c_raw = _delay(self.nx, "sample-to-convert delay", tm.delay_from_samp_clk_delay,
                                  tm.delay_from_samp_clk_delay_units, conv_src, conv_hz, rate)
            start, start_raw = _delay(self.nx, "start-trigger delay", st.delay, st.delay_units, samp_src, tb, rate)
            self.readback = {
                "device": self.device, "rate_hz": rate, "ai_conv_rate_hz": float(task.timing.ai_conv_rate),
                "sample_to_convert_s": s2c, "start_delay_s": start, "samp_clk_timebase_hz": tb, "terminal": "DIFF",
                "timing_raw": {"delay_from_samp_clk": s2c_raw, "start_trigger_delay": start_raw,
                               "samp_clk_timebase_src": samp_src, "ai_conv_timebase_src": conv_src},
                "scan_order": [n.split("/", 1)[1] for n in task.ai_channels.channel_names],
                "range_v": {ch: float(task.ai_channels[i].ai_rng_high) for i, ch in enumerate(chans)},
                "range_low_v": {ch: float(task.ai_channels[i].ai_rng_low) for i, ch in enumerate(chans)},
                "range_requested_v": {ch: ranges[ch] for ch in chans},
                "scaling": {ch: [float(c) for c in task.ai_channels[i].ai_dev_scaling_coeff]
                            for i, ch in enumerate(chans)},
                "dtype": "int16", "input_buf_size": int(task.in_stream.input_buf_size),
                "tie": {"do_line": plan.tie_do_line, "ai_channel": plan.tie_ai_channel},
                "driver_version": self.identity.driver_version}
            self.reader = self.nx.stream_readers.AnalogUnscaledReader(task.in_stream)
            if tie_output and self.outputs_permitted()[0]:
                self._open_do()
        except self.nx.errors.DaqError as exc:
            self.close()
            raise refuse("R-DEVICE", f"NI-DAQmx refused the AI configuration (code {exc.error_code}): "
                                     f"{str(exc).splitlines()[0]}") from exc
        except Refusal:
            self.close()
            raise
        return dict(self.readback)

    def _check_output_line(self, line: str) -> None:
        """The real device drives only RESERVED_TIE_LINE (D-69c); an NI simulated device has no wires."""
        if not self.identity.simulated and line != RESERVED_TIE_LINE:
            raise refuse("R-OUTPUT", f"the real {MODEL} drives only {RESERVED_TIE_LINE} (D-69c); the plan names "
                                     f"{line} as the tie line, so no output task is created")

    def _open_do(self) -> None:
        """The output task on the plan's reserved tie line only (configure checked that the device lists it)."""
        self._check_output_line(self.plan.tie_do_line)
        self.do_task = self.nx.Task(f"kdic_tie_{self.device}")
        self.do_task.do_channels.add_do_chan(f"{self.device}/{self.plan.tie_do_line}")
        self.do_task.control(self.nx.constants.TaskMode.TASK_COMMIT)

    def open_tie_output(self) -> None:
        """Create the tie line's output task after ``configure(plan, tie_output=False)``; refused (R-OUTPUT) when
        outputs are not permitted, and a second call opens nothing more."""
        ok, why = self.outputs_permitted()
        if not ok:
            raise refuse("R-OUTPUT", why)
        if self.ai_task is None or self.plan is None:
            raise refuse("R-STATE", "the tie output is opened after the AI task is configured")
        if self.do_task is not None:
            return
        try:
            self._open_do()
        except self.nx.errors.DaqError as exc:
            self.close()
            raise refuse("R-DEVICE", f"NI-DAQmx refused the tie output task (code {exc.error_code}): "
                                     f"{str(exc).splitlines()[0]}") from exc

    def _prop(self, obj: Any, name: str, *, text: bool = True) -> Any:
        """A read-only property (as text, or as the driver gives it), or None when this driver or device does not
        give it."""
        try:
            value = getattr(obj, name)
        except (AttributeError, self.nx.errors.DaqError):
            return None
        return None if value is None else (str(value) if text else value)

    def _daq_call(self, fn: Any, *args: Any) -> Any:
        try:
            return fn(*args)
        except self.nx.errors.DaqError as exc:
            code = exc.error_code
            self.errors.append(code)
            if code in GONE_CODES:
                raise DeviceLost(f"NI USB-6212 {self.device} stopped answering (code {code})") from exc
            if code in LOST_SAMPLES_CODES:
                raise DeviceLost(f"NI USB-6212 {self.device}: samples were lost (code {code})") from exc
            raise

    def open_sensor_log(self, log: Any) -> dict:
        """The sensor log's on-demand analog-input task (ni/ailog.py): inputs only, no sample clock, no output."""
        return ailog.open_log(self, log)

    def read_scan(self) -> tuple[float, ...]:
        return ailog.read_scan(self)

    def close_sensor_log(self) -> dict:
        return ailog.close_log(self)

    def start(self) -> None:
        self._daq_call(self.ai_task.start)

    def read(self) -> AiBlock | None:
        n = int(self._daq_call(lambda: self.ai_task.in_stream.avail_samp_per_chan))
        if n <= 0:
            return None
        data = np.empty((len(self.readback["scan_order"]), n), dtype=np.int16)
        got = int(self._daq_call(self.reader.read_int16, data, n))
        block = AiBlock(self.next_index, np.ascontiguousarray(data[:, :got].T))
        self.next_index += got
        return block

    def write_tie(self, level: bool) -> None:
        ok, why = self.outputs_permitted()
        if not ok or self.do_task is None:
            raise refuse("R-OUTPUT", why)
        self._daq_call(self.do_task.write, bool(level))

    def stop(self) -> dict:
        acquired = None
        if self.ai_task is not None:
            try:
                acquired = int(self.ai_task.in_stream.total_samp_per_chan_acquired)
                self.ai_task.stop()
            except self.nx.errors.DaqError as exc:
                self.errors.append(exc.error_code)
        return {"samples_acquired": acquired, "samples_read": self.next_index, "errors": list(self.errors)}

    def close(self) -> None:
        for name in ("ai_task", "do_task", "log_task"):
            task = getattr(self, name, None)
            if task is not None:
                try:
                    task.close()
                except Exception:  # closing never hides the run's own outcome
                    pass
                setattr(self, name, None)


def _open(clock: HostClock, **options: Any) -> NiUsb6212:
    return NiUsb6212(clock, **options)


def backend_info() -> BackendInfo:
    return BackendInfo(BACKEND_ID, "daq", MODEL, "NI USB-6212 (NI-DAQmx)", False, probe=probe, open=_open,
                       discover=discover, version=__version__)
