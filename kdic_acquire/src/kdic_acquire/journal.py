"""The run journal: every user action and lifecycle step, in order, so that the run plan can be rebuilt from it
(FR-023). Entries made before the record folder exists are held and written first."""
from __future__ import annotations

import json
import threading
from pathlib import Path

from .clock import HostClock
from .plan import RunPlan
from .record import StreamFile


class Journal:
    def __init__(self, clock: HostClock) -> None:
        self.clock = clock
        self._pending: list[dict] = []
        self._stream: StreamFile | None = None
        self._lock = threading.Lock()
        self._seq = 0

    def add(self, kind: str, **data: object) -> dict:
        with self._lock:
            entry = {"seq": self._seq, "t_host_ns": self.clock.now_ns(), "utc_ns": self.clock.utc_ns(),
                     "kind": kind, "data": data}
            self._seq += 1
            if self._stream is not None and not self._stream.closed:
                self._write(entry)
            else:
                self._pending.append(entry)
            return entry

    def _write(self, entry: dict) -> None:
        self._stream.write((json.dumps(entry, ensure_ascii=False, default=str) + "\n").encode("utf-8"))
        self._stream.flush()

    def attach(self, stream: StreamFile) -> None:
        with self._lock:
            self._stream = stream
            for entry in self._pending:
                self._write(entry)
            self._pending.clear()

    def checkpoint(self) -> None:
        with self._lock:
            if self._stream is not None and not self._stream.closed:
                self._stream.flush(durable=True)

    def close(self) -> None:
        with self._lock:
            if self._stream is not None:
                self._stream.close()


def rebuild_plan(path: Path | str) -> RunPlan:
    """The run plan exactly as the journal holds it."""
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry["kind"] == "plan":
            return RunPlan.from_dict(entry["data"]["plan"])
    raise ValueError(f"{path} holds no plan entry")
