"""The NI USB-6212's sensor log (X7-DAQLOG): one analog-input task WITHOUT a sample clock, read one scan at a time
on demand (nidaqmx ``Task.read``), in volts as the driver scales them.

Analog inputs only. This module adds AI voltage channels and reads them; it creates no digital, analog or counter
output channel and writes to no line, on a simulated device as on the real one (D-69c, D-77b). The reserved clock-tie
input ai7 is left alone (D-59c); sensors go on ai0 to ai6, each with the plan's own terminal configuration and input
range, and the range and terminal configuration the device reads back are what the record stores.
"""
from __future__ import annotations

from typing import Any

from ..refusal import Refusal, refuse
from ..sensors import SOFTWARE_TIMED, SensorLog, check_channels

LOG_INPUTS = tuple(f"ai{i}" for i in range(7))  # ai7 is the reserved clock-tie input
TIE_INPUT = "ai7"


def open_log(dev: Any, log: SensorLog) -> dict:
    """Create and start the on-demand AI task for the plan's sensors; returns the read-back."""
    check_channels(log, inputs=LOG_INPUTS, tie_channel=TIE_INPUT, model="NI USB-6212")
    dev.close()
    nx = dev.nx
    terminals = nx.constants.TerminalConfiguration
    try:
        task = dev.log_task = nx.Task(f"kdic_sensors_{dev.device}")
        for s in log.sensors:
            task.ai_channels.add_ai_voltage_chan(f"{dev.device}/{s.physical}", terminal_config=terminals[s.terminal],
                                                 min_val=-s.range_v, max_val=s.range_v)
        task.control(nx.constants.TaskMode.TASK_COMMIT)
        chans = []
        for i, s in enumerate(log.sensors):
            ch = task.ai_channels[i]
            chans.append({"physical": s.physical, "terminal": getattr(ch.ai_term_cfg, "name", str(ch.ai_term_cfg)),
                          "range_v": float(ch.ai_rng_high), "range_low_v": float(ch.ai_rng_low),
                          "range_requested_v": s.range_v})
        task.start()
    except nx.errors.DaqError as exc:
        dev.close()
        raise refuse("R-DEVICE", f"NI-DAQmx refused the sensor-log configuration (code {exc.error_code}): "
                                 f"{str(exc).splitlines()[0]}") from exc
    except Refusal:
        dev.close()
        raise
    return {"device": dev.device, "timing": SOFTWARE_TIMED, "units": "volts, scaled by the driver",
            "output_task": "none", "channels": chans, "driver_version": dev.identity.driver_version}


def read_scan(dev: Any) -> tuple[float, ...]:
    """One scan of the log's inputs, in volts, in the plan's sensor order."""
    if dev.log_task is None:
        raise refuse("R-STATE", "the sensor log is read after it is opened")
    values = dev._daq_call(dev.log_task.read)
    return tuple(float(v) for v in values) if hasattr(values, "__iter__") else (float(values),)


def close_log(dev: Any) -> dict:
    task = dev.log_task
    if task is not None:
        try:
            task.stop()
        except dev.nx.errors.DaqError as exc:
            dev.errors.append(exc.error_code)
        dev.close()
    return {"errors": list(dev.errors)}
