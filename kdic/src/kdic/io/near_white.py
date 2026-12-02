"""The reader's sentence about pixels at or near the camera's white level, in plain words (D-166e, D-167a).

Provenance: written by lane robust-q7 (unit RQ7a, item 4) from the author's directions D-166 to D-166e and D-167a of
11 Nov 2026 and the demo report of that day (specification level); no third-party code.

The a7 II reader flags an analysis pixel (one 2 x 2 RGGB cell) when any of its four colour values lies at or near the
camera's white level (`raw_arw.saturation_mask`, `superpixel_any`). Its warning used to give the count of such
"superpixels" and the threshold in DN, with no share and no word on what follows. This module builds the sentence a
member can act on: the share of the image in percent with the count behind it, the cause in plain words, and what
K-DIC does about it. The words "may be saturated" stay, so that a reader of an older log finds the same warning.

What K-DIC does depends on the profile of the analysis (D-167a), and this module is the one place that says it:
- "robust" (D-166e): the measurement points there are kept and marked SATURATED; only a pixel clipped in every
  colour, whose grey value no longer carries the pattern, leaves its subset, and a point is left out only when most
  of its subset is clipped;
- "strict" (the rule before D-166e, D-75c): every point whose subset, with its margin, touches such a pixel is left
  out (status masked, flag SATURATED).
Reading an image is the same under both, and the reader does not know which profile the analysis will use, so its
warning names both (`profile=None`); a caller that knows the profile gets that profile's words alone. Nothing here
assumes which of the two is the default.
"""
from __future__ import annotations

import math

PROFILES = ("robust", "strict")
WHAT_KDIC_DOES = {
    "robust": ("K-DIC keeps the measurement points there and marks them SATURATED, so check those points before you "
               "rely on them; a pixel clipped in every colour carries no pattern and leaves its subset, and a point "
               "is left out only when most of its subset is clipped."),
    "strict": ("K-DIC leaves out every measurement point whose subset, with its margin, touches such a pixel (status "
               "masked, mark SATURATED)."),
}
BOTH = ("What K-DIC does there depends on the profile of the analysis. Robust: it keeps the measurement points there "
        "and marks them SATURATED, so check those points before you rely on them; only a pixel clipped in every "
        "colour leaves its subset. Strict: it leaves out every point whose subset, with its margin, touches such a "
        "pixel.")
WHAT_HELPS = "Less light, a diffuser or a shorter exposure removes it."


def share_text(part: int, whole: int) -> str:
    """`part` of `whole` as a percent with one decimal: "8.1 %". A share above none never reads "0" ("less than
    0.1 %") and a share below all never reads "100" ("99.9 %"); none is "0 %" and all is "100 %"."""
    part, whole = int(part), int(whole)
    if whole <= 0 or not 0 <= part <= whole:
        raise ValueError(f"a share needs 0 <= part <= whole and whole > 0, got {part} of {whole}")
    if part == 0:
        return "0 %"
    if part == whole:
        return "100 %"
    percent = 100.0 * part / whole
    if percent < 0.1:
        return "less than 0.1 %"
    return f"{min(round(percent, 1), 99.9):.1f} %"


def what_kdic_does(profile: str | None = None) -> str:
    """The words for one profile ("robust" or "strict"), or for both when the profile is not known (None)."""
    if profile is None:
        return BOTH
    if profile not in WHAT_KDIC_DOES:
        raise ValueError(f"profile {profile!r} is not one of {PROFILES}")
    return WHAT_KDIC_DOES[profile]


def sentence(name: str, flagged: int, total: int, threshold_dn: float, profile: str | None = None) -> str:
    """The warning for the image `name`: `flagged` of its `total` analysis pixels hold a colour value at or above
    `threshold_dn` (the lowest of the four colours' thresholds, in raw counts); then what K-DIC does under `profile`
    (None: the reader's own call, which names both profiles)."""
    return (f"{name}: {share_text(flagged, total)} of the image ({int(flagged)} of {int(total)} pixels) is at or near "
            f"the camera's white level in at least one colour (raw value {math.ceil(float(threshold_dn))} or more) "
            f"and may be saturated: glare or over-exposure. {what_kdic_does(profile)} {WHAT_HELPS}")
