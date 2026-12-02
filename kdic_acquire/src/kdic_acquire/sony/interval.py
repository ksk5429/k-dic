"""The a7 II's shortest interval for a timed series (ACQ-FIX 3; X4-CONT Q1, the lead's decision of 12 Nov 2026).

A timed photo's wait for its planned time starts only after the photo before it is saved and its exposure checked,
so the shortest interval the body can keep is its cycle AT THE PLANNED SHUTTER plus the in-line exposure check of
each file. The planning value of the cycle (``a7ii.CYCLE``) was measured at 1/20 s; a longer shutter adds its
difference. On 11 Nov 2026 the cycle at 1/2 s was 4.2 to 4.8 s per uncompressed RAW (X4-CONT's notes), and the
check of one full-size ARW takes about 0.45 s (X2-GLARER's review).
"""
from __future__ import annotations

CYCLE_SHUTTER_S = 1 / 20  # the shutter at which the planning value of the cycle was measured (DESIGN_UX J1)
EXPOSURE_CHECK_S = 0.45  # [prop] the in-line exposure check of one full-size ARW (X2-GLARER, 12 Nov 2026)


def _seconds(shutter_s: object) -> float | None:
    """The planned shutter in seconds; None for one left open or not a number (the text "1/2": the gate refuses it
    later, R-PLAN, as before ACQ-FIX 3; ACQ-FIX2 1)."""
    try:
        return None if shutter_s is None else float(shutter_s)
    except (TypeError, ValueError):
        return None


def floor_s(cycle: tuple[float, str], shutter_s: float | None) -> tuple[float, str]:
    """(the shortest interval in s, its basis in words) for the planned shutter; a shutter left open or not a number
    is taken as the 1/20 s of the planning value."""
    shutter_s = _seconds(shutter_s)
    planning = float(cycle[0])
    shutter = CYCLE_SHUTTER_S if shutter_s is None else float(shutter_s)
    photo = round(planning - CYCLE_SHUTTER_S + shutter, 2)
    floor = round(photo + EXPOSURE_CHECK_S, 2)
    at = ("the shutter is not planned, so 1/20 s is taken" if shutter_s is None
          else f"at the planned shutter of {shutter:g} s")
    return floor, (f"{at}: {photo:g} s for the photo, the planning value of {planning:g} s per RAW measured at "
                   f"1/20 s with the longer shutter added, and {EXPOSURE_CHECK_S:g} s for the exposure check of each "
                   "file before the next photo's wait starts")
