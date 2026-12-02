"""What a run tells its caller, moved from run.py (KR-155, at most 400 lines per module; a pure move plus the
check's sensor section): ``RunEvent``, an event of the run, and ``CheckReport``, what ``Acquisition.check`` found.
Both are still found in run.py, where the CLI, the window and the tests import them."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import gate
from .plan import Cost


@dataclass(frozen=True)
class RunEvent:
    kind: str
    t_host_ns: int
    data: dict


@dataclass(frozen=True)
class CheckReport:
    root: Path
    data_origin: str
    gate: gate.GateVerdict
    cost: Cost
    daq_readback: dict | None
    tie_outputs: tuple[bool, str] | None
    warnings: tuple[str, ...] = ()
    settings_written: tuple[dict, ...] = ()  # the plan's camera_writes, each read back (D-70a, FR-013a)
    sensors: dict | None = None  # a sensor log's check before the series: read-back, each channel's level, warnings

    def to_dict(self) -> dict:
        return {"root": str(self.root), "data_origin": self.data_origin, "gate": self.gate.to_dict(),
                "cost": self.cost.to_dict(), "daq_readback": self.daq_readback,
                "tie_outputs": list(self.tie_outputs) if self.tie_outputs else None, "warnings": list(self.warnings),
                "settings_written": list(self.settings_written), "sensors": self.sensors}
