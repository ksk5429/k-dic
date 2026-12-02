"""Facts: every number a figure or its caption prints, with its value, unit, source and printed text (FR-031).

Provenance: written by the lane FIG builder from spec 004 FR-031 and contract §7, after figkit's idea that every
printed number is a recorded fact (`42:figkit\facts.py:1-9`, re-implemented); no third-party code. Standard library.

`fmt` is the one way a number is printed: integers as they are, floats with 6 significant digits (Python's %g, the
form K-DIC's own floor texts use), a true minus sign (U+2212). A test recomputes every value from the run folder
alone and checks `text == fmt(value)`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

MINUS = "−"


def fmt(value: Any) -> str:
    if isinstance(value, bool):
        raise TypeError("a fact is a number, not a bool")
    if isinstance(value, int):
        text = str(value)
    else:
        v = float(value)
        if not math.isfinite(v):
            raise ValueError(f"a printed fact must be finite, got {v!r}")
        text = f"{v:.6g}"                    # Python's %g, as K-DIC's own texts print (floors.py, records.py)
    return text.replace("-", MINUS)


@dataclass(frozen=True)
class Fact:
    name: str
    value: Any                 # int or float; recomputed exactly by the facts test
    unit: str
    source: str                # how the value comes from the run folder
    text: str = ""             # as printed (fmt of the value)

    def __post_init__(self) -> None:
        if isinstance(self.value, float) and not math.isfinite(self.value):
            raise ValueError(f"fact {self.name} is not finite")
        object.__setattr__(self, "text", fmt(self.value))

    def to_dict(self) -> dict:
        return {"name": self.name, "value": self.value, "unit": self.unit, "source": self.source, "text": self.text}


class Facts:
    """An ordered set of facts of one figure; a name is recorded once (a second, equal record is allowed)."""

    def __init__(self) -> None:
        self._items: dict[str, Fact] = {}

    def add(self, name: str, value: Any, unit: str, source: str) -> str:
        if isinstance(value, float) and value.is_integer() and unit in ("points", "count", "image index"):
            value = int(value)
        fact = Fact(name, value, unit, source)
        old = self._items.get(name)
        if old is not None and (old.value != fact.value or old.unit != unit):
            raise ValueError(f"fact {name} recorded twice with different values: {old.value!r}, {value!r}")
        self._items[name] = fact
        return fact.text

    def get(self, name: str) -> Fact:
        return self._items[name]

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def all(self) -> tuple[Fact, ...]:
        return tuple(self._items.values())

    def to_list(self) -> list[dict]:
        return [f.to_dict() for f in self._items.values()]
