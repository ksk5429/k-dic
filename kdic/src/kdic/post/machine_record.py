"""A testing machine's exported record, read as a table of time, stroke and force (X3-LOADS (a); D-167f X3).

Provenance: written by the X3-LOADS builder (TRAIN8 extras, 11 Nov 2026) from the unit's brief; no third-party code.
The Shimadzu Trapezium X export of the 11 Nov 2026 pulls was not in hand when this was written, so the reader is
tolerant and states what it did; kdic/docs/LOADS.md lists what a real export must be checked for.

The documented generic format: a text table with one header row `time (s),stroke (mm),force (N)` (the unit in round
or square brackets after the name) and one row of numbers per sample, time rising. Also read: a preamble of other
lines before the header, a units row under the header (`sec,mm,kN`), quoted cells, comma, semicolon or tab as the
separator, a decimal comma (with semicolons or tabs), UTF-8, UTF-16 and the Korean, Japanese and Western Windows code
pages, and header names in English, Korean and Japanese. A column is taken (1) as named by the user (`columns`: a
header name or `#N`, the Nth column), else (2) guessed from the header's name. A unit is the user's (`units`), else
the header's bracket, else the units row; a unit is never guessed, and a unit the user gives that contradicts the
file is refused. Rows whose cells are not numbers are skipped and counted. What cannot be decided is refused with
what to give (`MachineRecordError`); the option names in those texts are `k-dic loads`'s.
"""
from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from kdic.post.machine_units import (  # noqa: F401  (the names this module has always offered)
    BASE_UNIT, EXCLUDED, KEYWORDS, QUANTITIES, MachineRecordError, _is_unit, _matches, _number, _split, _unit,
    known_units)
from kdic.post.machine_stroke import _length_factor, _pick_stroke  # noqa: F401  (LOADS-FIX2)

_PAIRS = ((",", "."), (";", "."), (";", ","), ("\t", "."), ("\t", ","))
_DELIMITER_NAMES = {"comma": ",", "semicolon": ";", "tab": "\t", "\\t": "\t"}
_NO_HEADER = ("the table has no header row (its first row of numbers is line {line}); fix: give each column by "
              "number with its unit, for example --time-column #1 --stroke-column #2 --force-column #3 "
              "--time-unit s --stroke-unit mm --force-unit N")


@dataclass(frozen=True)
class ColumnUse:
    """One column as it was read: which (1-based), its header cell, its unit and where the unit was stated, how the
    column was found, and the exact factor to the base unit (s, mm or N)."""

    quantity: str
    position: int
    header: str | None
    unit: str
    unit_source: str
    found: str
    factor: float

    def document(self) -> dict:
        return {"position": self.position, "header": self.header, "unit": self.unit, "found": self.found,
                "unit_source": self.unit_source, f"factor_to_{BASE_UNIT[self.quantity]}": self.factor}


@dataclass(frozen=True, eq=False)
class MachineRecord:
    """The table in s, mm and N (stroke None when the file has no stroke column), with what the reader did."""

    time_s: np.ndarray
    force_n: np.ndarray
    stroke_mm: np.ndarray | None
    columns: Mapping[str, ColumnUse]
    file_name: str
    sha256: str
    encoding: str
    delimiter: str
    decimal: str
    n_rows: int
    n_skipped: int
    notes: tuple[str, ...]

    def document(self) -> dict:
        names = {",": "comma", ";": "semicolon", "\t": "tab"}
        return {"file_name": self.file_name, "sha256": self.sha256, "encoding": self.encoding,
                "delimiter": names.get(self.delimiter, self.delimiter), "decimal": self.decimal, "rows": self.n_rows,
                "skipped_rows": self.n_skipped, "time_first_s": float(self.time_s[0]),
                "time_last_s": float(self.time_s[-1]),
                "columns": {q: use.document() for q, use in self.columns.items()}, "notes": list(self.notes)}


# ------------------------------------------------------------------ text, separator and the table's rows
def _decode(raw: bytes, encoding: str | None) -> tuple[str, str, list[str]]:
    if encoding is not None:
        try:
            return raw.decode(encoding), encoding, []
        except (UnicodeDecodeError, LookupError) as exc:
            raise MachineRecordError(f"the file cannot be read as {encoding} ({exc}); fix: give its encoding with "
                                     "--encoding (for example utf-8, cp949, cp932)") from None
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return _decode(raw, "utf-16")
    try:
        return raw.decode("utf-8-sig"), "utf-8-sig", []
    except UnicodeDecodeError:
        pass
    best = None
    for enc in ("cp949", "cp932", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        score = sum(text.casefold().count(k) for words in KEYWORDS.values() for k in words)
        if best is None or score > best[0]:
            best = (score, text, enc)
    return best[1], best[2], [f"the file is not UTF-8; read as {best[2]} (guessed from its header words; state it "
                              "with --encoding)"]


def _cells(line: str, delimiter: str) -> list[str]:
    return [c.strip() for c in next(csv.reader([line], delimiter=delimiter))] if line.strip() else []


def _sniff(lines: list[str], delimiter: str | None, decimal: str | None) -> tuple[str, str]:
    """The (separator, decimal mark) under which most lines are rows of numbers; the first of `_PAIRS` on a tie."""
    if delimiter is not None:
        d = _DELIMITER_NAMES.get(delimiter, delimiter)
        if len(d) != 1:
            raise MachineRecordError(f"--delimiter {delimiter!r} is not one character (or comma, semicolon, tab)")
        pairs = tuple((d, m) for m in (".", ",") if m != d)
    else:
        pairs = _PAIRS
    pairs = tuple(p for p in pairs if decimal is None or p[1] == decimal)
    if not pairs:
        raise MachineRecordError(f"--decimal {decimal!r} cannot be used with the separator {delimiter!r}; fix: give "
                                 "--decimal . or , (a decimal comma needs a semicolon or tab separator)")
    strict, loose = [], []
    for d, m in pairs:
        rows = [[_number(c, m) for c in _cells(ln, d) if c] for ln in lines]
        strict.append(sum(len(r) >= 2 and None not in r for r in rows))
        loose.append(sum(sum(v is not None for v in r) >= 2 for r in rows))
    score = strict if max(strict) else loose
    if not max(score):
        raise MachineRecordError("the file holds no rows of numbers (two or more numbers on a line); fix: give the "
                                 "machine's exported table (text or CSV), or its separator with --delimiter")
    return pairs[score.index(max(score))]


def _blocks(rows: list[tuple[int, list[str]]], decimal: str) -> list[dict]:
    """The tables of the file: each a run of rows of numbers with the header rows just above it. A row with two or
    more numbers is a row of numbers; another row with two or more cells is a header row and starts a new table
    when rows of numbers follow it; a row with one cell (a remark) stays in its table and is skipped later."""
    blocks: list[dict] = []
    pending: list[int] = []
    tail: list[int] = []
    for i, (_, cells) in enumerate(rows):
        if sum(_number(c, decimal) is not None for c in cells) >= 2:
            if pending or not blocks:
                if blocks:
                    blocks[-1]["rows"] += [r for r in tail if r < pending[0]]
                blocks.append({"pending": pending, "rows": [], "n": 0})
                pending = []
            else:
                blocks[-1]["rows"] += tail
            tail = []
            blocks[-1]["rows"].append(i)
            blocks[-1]["n"] += 1
        else:
            tail.append(i)
            if sum(bool(c) for c in cells) >= 2:
                pending.append(i)
    if blocks:
        blocks[-1]["rows"] += tail
    for b in blocks:
        p, hits = b["pending"], lambda i: any(_matches(q, c) for q in QUANTITIES for c in rows[i][1])  # noqa: E731
        has_unit = lambda i: any(_is_unit(c) for c in rows[i][1])                                       # noqa: E731
        if len(p) >= 2 and hits(p[-2]) and not hits(p[-1]) and has_unit(p[-1]):
            b["header"], b["units"] = p[-2], p[-1]
        else:
            b["header"], b["units"] = (p[-1] if p else None), None
    return blocks


def _choose(blocks: list[dict], rows, header_line: int | None) -> dict:
    line = lambda b: None if b["header"] is None else rows[b["header"]][0]      # noqa: E731
    if header_line is not None:
        hit = [b for b in blocks if line(b) == header_line]
        if not hit:
            found = ", ".join(str(line(b)) for b in blocks if b["header"] is not None) or "none"
            raise MachineRecordError(f"--header-line {header_line}: that line is not a header row with rows of "
                                     f"numbers under it (header rows found at lines: {found})")
        return hit[0]
    rivals = [b for b in blocks if b["n"] >= 2]
    if not rivals:
        raise MachineRecordError("the file holds fewer than two rows of numbers under one header; fix: give the "
                                 "machine's exported table of the whole test")
    if len(rivals) > 1:
        at = ", ".join("the first line" if line(b) is None else f"line {line(b)}" for b in rivals)
        raise MachineRecordError(f"the file holds {len(rivals)} tables (header rows at: {at}); fix: name the one to "
                                 "read with --header-line N, or export one test per file")
    return rivals[0]


# ------------------------------------------------------------------ the column map
def _find(q: str, spec: str | None, header: list[str] | None, n_cells: int, first_line: int):
    """(0-based column, how it was found) of quantity `q`, or None when the header names none (the caller decides)."""
    option = f"--{q}-column"
    if spec is not None:
        m = re.fullmatch(r"#(\d+)", spec.strip())
        if m:
            if not 1 <= int(m[1]) <= n_cells:
                raise MachineRecordError(f"{option} {spec}: the table has {n_cells} columns (#1 to #{n_cells})")
            return int(m[1]) - 1, "column number given by the user"
        if header is None:
            raise MachineRecordError(_NO_HEADER.format(line=first_line))
        want = spec.strip().casefold()
        hits = [k for k, c in enumerate(header) if c and want in (c.casefold(), _split(c)[0].casefold())]
        if len(hits) != 1:
            what = f"no column named {spec!r}" if not hits else f"{len(hits)} columns are named {spec!r}"
            raise MachineRecordError(f"{option}: {what} in the header ({', '.join(header)}); fix: give a header "
                                     "name as written, or #N for the Nth column")
        return hits[0], "named by the user"
    if header is None:
        raise MachineRecordError(_NO_HEADER.format(line=first_line))
    hits = [k for k, c in enumerate(header) if _matches(q, c)]
    if len(hits) > 1:
        which = ", ".join(f"#{k + 1} {header[k]!r}" for k in hits)
        raise MachineRecordError(f"{len(hits)} columns match {q} ({which}); fix: name the one to read with {option} "
                                 "(a header name, or #N for the Nth column)")
    return (hits[0], "guessed from the header") if hits else None


def _column_unit(q: str, header_cell: str | None, unit_cell: str | None, user: tuple[str, float] | None, notes):
    """(unit, factor, where it was stated): the file's unit when it states one, else the user's; never a guess. The
    header's bracket is read first, then the units row: a bracket that is a name (`변위 (크로스헤드)` over `mm`) gives
    way to the units row's unit (LOADS-FIX2 3, q01)."""
    in_header = _split(header_cell)[1] if header_cell else None
    stated = [(u, w) for u, w in ((in_header, "stated in the file's header"),
                                  (unit_cell, "stated in the file's units row")) if u]
    if not stated:
        if user is None:
            raise MachineRecordError(f"the unit of the {q} column is not stated in the file; fix: give it with "
                                     f"--{q}-unit ({known_units(q)})")
        return (*user, "given by the user")
    refusal = None
    for text, where in stated:
        try:
            name, factor = _unit(q, text)
        except MachineRecordError as exc:
            refusal = refusal or exc
            continue
        if user is not None and user[0] != name:
            raise MachineRecordError(f"the file states {name} for the {q} column and the user gave {user[0]}; fix: "
                                     f"leave --{q}-unit out, or correct it")
        return name, factor, where
    if user is None:
        raise refusal
    notes.append(f"the file's unit of the {q} column, '{stated[0][0]}', is not one K-DIC reads; the user's {user[0]} "
                 "was used")
    return (*user, "given by the user")


def read_machine_record(path, *, columns: Mapping[str, str] | None = None, units: Mapping[str, str] | None = None,
                        delimiter: str | None = None, encoding: str | None = None, decimal: str | None = None,
                        header_line: int | None = None) -> MachineRecord:
    """Read a testing machine's exported table. `columns` maps time, stroke or force to a header name or '#N';
    `units` maps them to a unit; `header_line` (1-based) names the header row when the file holds several tables."""
    columns, units = dict(columns or {}), dict(units or {})
    for q in (*columns, *units):
        if q not in QUANTITIES:
            raise MachineRecordError(f"unknown quantity {q!r} in the column map (known: {', '.join(QUANTITIES)})")
    user = {q: _unit(q, u) for q, u in units.items()}
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise MachineRecordError(f"{Path(path).name} cannot be read ({exc.strerror or type(exc).__name__}); fix: "
                                 "give the machine's exported table file") from None
    text, encoding, notes = _decode(raw, encoding)
    lines = text.splitlines()
    delimiter, decimal = _sniff(lines, delimiter, decimal)
    rows = [(n, c) for n, c in ((n, _cells(ln, delimiter)) for n, ln in enumerate(lines, 1)) if any(c)]
    block = _choose(_blocks(rows, decimal), rows, header_line)
    header = None if block["header"] is None else rows[block["header"]][1]
    unit_row = None if block["units"] is None else rows[block["units"]][1]
    first = next(i for i in block["rows"] if sum(_number(c, decimal) is not None for c in rows[i][1]) >= 2)
    found = {q: _find(q, columns.get(q), header, len(rows[first][1]), rows[first][0])
             if q != "stroke" or q in columns or header is None
             else _pick_stroke(header, unit_row, [rows[i] for i in block["rows"]], decimal, notes) for q in QUANTITIES}
    for q in ("time", "force"):
        if found[q] is None:
            raise MachineRecordError(f"no {q} column found in the header ({', '.join(header)}); fix: name it with "
                                     f"--{q}-column (a header name as written, or #N for the Nth column)")
    use = {}
    for q in QUANTITIES:
        if found[q] is None:
            continue
        k, how = found[q]
        cell = lambda row: row[k] if row is not None and k < len(row) and row[k] else None    # noqa: E731
        name, factor, where = _column_unit(q, cell(header), cell(unit_row), user.get(q), notes)
        use[q] = ColumnUse(q, k + 1, cell(header), name, where, how, factor)
    values, line_of, skipped = [], [], 0
    for i in block["rows"]:
        n, cells = rows[i]
        got = [_number(cells[u.position - 1], decimal) if u.position <= len(cells) else None for u in use.values()]
        if None in got:
            skipped += 1
            continue
        values.append(got)
        line_of.append(n)
    if len(values) < 2:
        raise MachineRecordError("fewer than two rows hold a number in every column read; fix: check the columns "
                                 "named with --time-column, --stroke-column and --force-column")
    data = {q: np.array([v[j] for v in values]) * use[q].factor for j, q in enumerate(use)}
    back = np.flatnonzero(np.diff(data["time"]) < 0)
    if back.size:
        raise MachineRecordError(f"time goes backwards at line {line_of[back[0] + 1]} "
                                 f"({data['time'][back[0]]:g} s, then {data['time'][back[0] + 1]:g} s); fix: export "
                                 "one test per file, or name the time column with --time-column")
    if decimal == ",":
        notes.append("numbers are written with a decimal comma")
    if skipped:
        notes.append(f"{skipped} rows of the table hold no number in a column read and were skipped")
    if "stroke" not in use:
        notes.append("no stroke column was found in the header: the table gives time and force only")
    repeats = int(np.count_nonzero(np.diff(data["time"]) == 0))
    if repeats:
        notes.append(f"{repeats} rows repeat the time of the row before")
    unread = len(rows) - 1 - block["rows"][-1]
    if unread > 0:
        notes.append(f"{unread} lines after line {rows[block['rows'][-1]][0]} belong to no table read")
    return MachineRecord(data["time"], data["force"], data.get("stroke"), use, Path(path).name,
                         hashlib.sha256(raw).hexdigest(), encoding, delimiter, decimal, len(values), skipped,
                         tuple(notes))
