"""The choice of the stroke column of a testing machine's exported table (`post.machine_record`; LOADS-FIX 1).

Provenance: written by the LOADS-FIX builder (12 Nov 2026) as part of post/machine_record.py and moved here
unchanged by LOADS-FIX2 (12 Nov 2026) to keep that module under the 400-line limit (KR-155); no third-party code.
"""
from __future__ import annotations

from kdic.post.machine_units import MachineRecordError, _matches, _number, _split, _unit

NOT_A_LENGTH = ("%",)       # a unit known to be another quantity than a length (the machine's elongation in %)


def _not_a_length(text: str) -> bool:
    """True for a unit K-DIC knows and that is not a length: %, or a unit of time or of force (LOADS-FIX2 2)."""
    if text.strip().strip("()[]").strip() in NOT_A_LENGTH:
        return True
    for quantity in ("time", "force"):
        try:
            _unit(quantity, text)
            return True
        except MachineRecordError:
            continue
    return False


def _length_factor(header_cell: str, unit_cell: str | None):
    """The factor to mm of the first unit a column states that is a length; False when none is a length and one is
    a unit known not to be a length (the machine's elongation in %); else None: the column states no unit, or one
    K-DIC does not know, which the column's unit then refuses, or reads as the user's --stroke-unit (LOADS-FIX2 2,
    LOADS-FIXR W2: an unknown unit is not known to be 'not a length')."""
    stated = [u for u in (_split(header_cell)[1], unit_cell) if u]
    for u in stated:
        try:
            return _unit("stroke", u)[1]
        except MachineRecordError:
            continue
    return False if any(_not_a_length(u) for u in stated) else None


def _pick_stroke(header: list[str], unit_row: list[str] | None, table, decimal: str, notes: list[str]):
    """(0-based column, how it was found) of the stroke guessed from the header, or None (LOADS-FIX 1). A column
    named like a stroke whose stated unit is not a length (the machine's elongation in %) is left out; of the
    columns in a length unit, those equal in every row are one signal and the first is read; two that differ are
    refused. `table` holds the table's (line, cells)."""
    cell = lambda row, k: row[k] if row is not None and k < len(row) and row[k] else None    # noqa: E731
    name = lambda k: f"#{k + 1} {header[k]!r}"                                                 # noqa: E731
    hits = [k for k, c in enumerate(header) if _matches("stroke", c)]
    factor = {k: _length_factor(header[k], cell(unit_row, k)) for k in hits}
    lengths = [k for k in hits if factor[k] is not False]
    other = [f"{name(k)} in '{cell(unit_row, k) or _split(header[k])[1]}'" for k in hits if factor[k] is False]
    left_out = (f"{' and '.join(other)} {'is' if len(other) == 1 else 'are'} named like a stroke but not a length, "
                "so not read") if other else ""
    if not lengths:
        if other:
            notes.append(f"no stroke column in a length unit: {left_out}")
        return None
    first = lengths[0]
    if len(hits) == 1:
        return first, "guessed from the header"
    said = [f"the stroke column is {name(first)} (named like a stroke, in a length unit)"]
    for k in lengths[1:]:
        said.append(_compare(table, first, k, factor, decimal, cell, name))
    notes.append("; ".join(said + ([left_out] if left_out else [])))
    return first, "guessed from the header: its name and its length unit"


def _half_digit(text: str, decimal: str) -> float:
    """Half the last printed digit of a number cell: 0.05 for '0.7', 0.5 for '17', 5e-13 for '8.333333E-06'."""
    mantissa, _, exponent = text.strip().lstrip("+-").replace("E", "e").partition("e")
    places = len(mantissa.partition("," if decimal == "," else ".")[2])
    return 0.5 * 10.0 ** (int(exponent or 0) - places)


def _compare(table, first: int, k: int, factor, decimal: str, cell, name) -> str:
    """What column k is beside the stroke column `first`: equal in every row where both hold a number, within half
    the last printed digit of each in mm (N1), or blank in every row (N3); two that differ are refused. A blank cell
    against a number is not compared (q03)."""
    def value(cells, j):
        text = cell(cells, j)
        number = None if text is None else _number(text, decimal)
        scale = factor[j] or 1.0
        return None if number is None else (number * scale, _half_digit(text, decimal) * scale)
    compared = filled = 0
    for n, cells in table:
        a, b = value(cells, first), value(cells, k)
        filled += b is not None
        if a is None or b is None:
            continue
        compared += 1
        if abs(a[0] - b[0]) > a[1] + b[1]:
            raise MachineRecordError(
                f"two columns named like a stroke are lengths and differ: {name(first)} and {name(k)} (line {n}: "
                f"{a[0]!r} and {b[0]!r} mm, more than their printed digits allow); K-DIC does not choose between "
                "two different strokes; fix: name the one to read with --stroke-column (a header name, or #N for "
                "the Nth column)")
    if not filled:
        return f"{name(k)} is blank in every row (not read)"
    if not compared:
        return f"{name(k)} holds no number in a row where {name(first)} holds one (not compared, not read)"
    return f"{name(k)} is equal in every row within half its last printed digit (one signal)"
