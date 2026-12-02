"""The robust run's notes on what every value stands on: the noise and the match prefilter (TRAIN8 fix round, unit
FIX-STATIC; ruling 240 D4: "the run's notes say that the prefilter is on").

Provenance: written by the FIX-STATIC builder from ruling 240 D4 and RQ-BENCHRUN's report of 12 Nov 2026 (the
high-pass prefilter was on in 8 of 43 cases and only Table 5 of the benchmark said so); no third-party code.

`lines(record)` gives the summary's lines (`summary.summarise`), which `k-dic analyse` prints and which travel in
labels["warnings"] with every export: the noise sentence of `noise_choice` when a noise was stated, and one line
whenever a match prefilter is applied (the preflight's choice or the user's own), with what it does. When values
stand on a photo whose seed was ambiguous (`ambiguity`), the first line says that on a repeating pattern the field may
be off by whole periods (`repeating`; unit FIX-SEED2, the lead's item 3), and the summary's first sentence says so too.
"""
from __future__ import annotations

from kdic.robust import noise_choice

PREFILTER = ("match prefilter on: {what}; every point of the run and every rung of its ladder is matched on images "
             "with the light that changes inside a subset taken out, and the noise rule then reads those images")
CAVEAT = "on a repeating pattern the field may be off by whole periods"


def prefilter(record: dict) -> str | None:
    """The match prefilter the run applies, in words; None when none is applied or the preflight could not tell."""
    chosen = (record.get("preflight") or {}).get("chosen") or {}
    what = chosen.get("prefilter")
    return None if what in (None, "none") else str(what)


def repeating(record: dict) -> str | None:
    """The notes' line on values that stand on an ambiguous photo (a repeating pattern); None when none does."""
    amb = [fr for fr in record.get("frames", ()) if fr.get("ambiguity") and fr["kept"]]
    carried = [fr for fr in record.get("frames", ()) if fr.get("carried")]
    if not amb and not carried:
        return None
    named = lambda frs: ", ".join(str(fr["frame"]) for fr in frs)  # noqa: E731
    period = next((fr["ambiguity"]["period_px"] for fr in amb), None)
    said = (f"repeating pattern: the values of photo(s) {named(amb)} stand on ambiguous seeds" if amb else
            "repeating pattern: some values stand on ambiguous seeds")
    said += f" (period about {period:.3g} px)" if period is not None else ""
    said += f", and values of photo(s) {named(carried)} were started from them" if carried else ""
    redone = [fr for fr in amb if fr["ambiguity"]["agreed"] is False]
    said += (f"; photo(s) {named(redone)} moved by more than half a period and were solved again from the motion of "
             "the photos before" if redone else "")
    return (f"{said}; {CAVEAT}: every such value is marked doubtful (KEPT_LOW_QUALITY) with a stated sigma of at "
            "least one period for each ambiguous photo it stands on")


def lines(record: dict) -> list[str]:
    out = [line for line in (repeating(record),) if line]
    noise = record.get("noise")
    said = None if noise is None else noise_choice.sentence(noise)
    if said:
        out.append(said)
    what = prefilter(record)
    if what is not None:
        out.append(PREFILTER.format(what=what))
    return out
