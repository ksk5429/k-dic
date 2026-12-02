"""The units, the header words and the numbers of a testing machine's exported table (`post.machine_record`).

Provenance: written by the X3-LOADS builder (TRAIN8 extras, 11 Nov 2026) as part of post/machine_record.py and moved
here unchanged by LOADS-FIX (12 Nov 2026) to keep that module under the 400-line limit (KR-155); no third-party code.
A unit is read only as written (exactly, or ignoring case where that is not ambiguous); it is never guessed.
"""
from __future__ import annotations

import re

QUANTITIES = ("time", "stroke", "force")
BASE_UNIT = {"time": "s", "stroke": "mm", "force": "N"}
KEYWORDS = {"time": ("time", "시간", "時間"),
            "stroke": ("stroke", "crosshead", "disp", "extension", "position", "travel",
                       "스트로크", "변위", "ストローク", "変位"),
            "force": ("force", "load", "시험력", "하중", "試験力", "荷重")}
# a name with one of these is another quantity (stress, strain, a speed or a rate), never time, stroke or force
EXCLUDED = ("stress", "strain", "speed", "rate", "응력", "변형", "속도", "応力",
            "ひずみ", "速度")
_U = {  # unit as written -> (the name reported, the exact factor to the base unit)
    "time": {"s": ("s", 1.0), "sec": ("s", 1.0), "secs": ("s", 1.0), "second": ("s", 1.0), "seconds": ("s", 1.0),
             "초": ("s", 1.0), "秒": ("s", 1.0), "min": ("min", 60.0), "mins": ("min", 60.0),
             "minute": ("min", 60.0), "minutes": ("min", 60.0), "분": ("min", 60.0), "分": ("min", 60.0),
             "ms": ("ms", 0.001), "msec": ("ms", 0.001), "h": ("h", 3600.0), "hr": ("h", 3600.0),
             "hour": ("h", 3600.0), "hours": ("h", 3600.0)},
    "stroke": {"mm": ("mm", 1.0), "µm": ("µm", 0.001), "μm": ("µm", 0.001), "um": ("µm", 0.001),
               "cm": ("cm", 10.0), "m": ("m", 1000.0), "in": ("in", 25.4), "inch": ("in", 25.4)},
    "force": {"N": ("N", 1.0), "kN": ("kN", 1000.0), "mN": ("mN", 0.001), "kgf": ("kgf", 9.80665),
              "gf": ("gf", 0.00980665), "lbf": ("lbf", 4.4482216152605)},
}
_AMBIGUOUS = {"mn"}                  # mN or MN: read only as written, 'mN'
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_BRACKET = re.compile(r"(.*?)\s*[\(\[]\s*([^\(\)\[\]]*?)\s*[\)\]]\s*")


class MachineRecordError(ValueError):
    """The table cannot be read as asked; the text says what is missing and what to give."""


def known_units(quantity: str) -> str:
    return ", ".join(dict.fromkeys(name for name, _ in _U[quantity].values()))


def _unit(quantity: str, text: str) -> tuple[str, float]:
    """(name, factor) of a unit as written: exactly, else ignoring case where that is not ambiguous."""
    t = text.strip().strip("()[]").strip()
    table = _U[quantity]
    if t in table:
        return table[t]
    folded = {name for key, (name, _) in table.items() if key.casefold() == t.casefold()}
    if len(folded) == 1 and t.casefold() not in _AMBIGUOUS:
        return next(v for k, v in table.items() if k.casefold() == t.casefold())
    raise MachineRecordError(f"'{t}' is not a {quantity} unit K-DIC reads (known: {known_units(quantity)}); fix: "
                             f"give the unit with --{quantity}-unit")


def _split(cell: str) -> tuple[str, str | None]:
    """'Force (kN)' -> ('Force', 'kN'); a cell without a bracket -> (cell, None)."""
    m = _BRACKET.fullmatch(cell)
    return (m[1].strip(), m[2] or None) if m else (cell.strip(), None)


def _matches(quantity: str, cell: str) -> bool:
    name = _split(cell)[0].casefold()
    return any(k in name for k in KEYWORDS[quantity]) and not any(x in name for x in EXCLUDED)


def _number(cell: str, decimal: str) -> float | None:
    t = cell.strip()
    if decimal == ",":
        t = "x" if "." in t else t.replace(",", ".")
    return float(t) if _NUMBER.fullmatch(t) else None


def _is_unit(cell: str) -> bool:
    for q in QUANTITIES:
        try:
            _unit(q, cell)
            return True
        except MachineRecordError:
            continue
    return False
