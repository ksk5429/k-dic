"""Execution profile: how a run is executed, never part of `settings_id` (ARCH 4.2; KR-044, KR-120).

Provenance: written from KDIC_ARCHITECTURE.md 4.2 (specification level); no third-party code.

`reference`: float64, fastmath off; the only profile allowed in verification and in reported measurements.
`fast`: fastmath on, labelled in every output, refused by `k-dic report` and by the record builder.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

PROFILES = ("reference", "fast")


def _positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")


@dataclass(frozen=True)
class Execution:
    profile: str = "reference"
    threads: int | None = None          # None: numba's default
    chunk: int = 64
    cache_dir: str | None = None

    def __post_init__(self) -> None:
        if self.profile not in PROFILES:
            raise ValueError(f"profile must be one of {PROFILES}, got {self.profile!r}")
        if self.threads is not None:
            _positive_int("threads", self.threads)
        _positive_int("chunk", self.chunk)

    @property
    def record_eligible(self) -> bool:
        return self.profile == "reference"

    def applied(self) -> Execution:
        """The run's execution with the threads it uses: numba's pool caps a larger request (CRIT-6)."""
        if self.threads is None:
            return self
        import numba  # noqa: PLC0415  (this module stays import-light)
        return replace(self, threads=min(self.threads, int(numba.config.NUMBA_NUM_THREADS)))

    def to_dict(self) -> dict:
        return asdict(self)
