"""An append-only file of a record, hashed as it is written, moved from record.py (KR-155, at most 400 lines per
module; a pure move). ``record.StreamFile`` is still found there; ``RecordWriter.open_stream`` makes one."""
from __future__ import annotations

import hashlib
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .record import RecordWriter


class StreamFile:
    """An append-only file of the record, hashed as it is written (one writer thread). Every write reaches the file
    at once, so a killed process loses no row it wrote; ``flush(durable=True)`` also survives a power cut (AS-04)."""

    def __init__(self, writer: "RecordWriter", rel: str, fh: Any) -> None:
        self._writer, self.rel, self._fh = writer, rel, fh
        self._hash, self.size, self.closed, self.failed = hashlib.sha256(), 0, False, False

    def write(self, data: bytes) -> None:
        try:
            self._fh.write(data)
        except BaseException:  # review r2 W3: part of the block may be in the file, outside the hash
            self.failed = True
            raise
        self._hash.update(data)  # W3: before the flush, whose failure keeps the bytes pending for the next one
        self.size += len(data)
        self._fh.flush()

    def flush(self, durable: bool = False) -> None:
        self._fh.flush()
        if durable:
            os.fsync(self._fh.fileno())

    def close(self) -> str:
        if not self.closed:
            self.closed = True  # review r1 W2: a failed flush (a full disk) still frees the handle, and is not listed
            try:
                self.flush(durable=True)
            finally:
                self._fh.close()
            if not self.failed:  # W3: a stream whose write raised is not durable; the mark names it
                self._writer._register(self.rel, self._hash.hexdigest(), self.size, stream=self)
        return self._hash.hexdigest()
