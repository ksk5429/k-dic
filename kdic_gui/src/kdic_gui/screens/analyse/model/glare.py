# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Bright pixels of the opened images, said in plain words (RQ7a item 4; D-166, D-166e).

The reader flags a pixel that lies at or near the camera's white level (an a7 II RAW carries the reader's own map,
`saturated`; another integer image counts its pixels at the full scale). The window used to show nothing of it. Here
are the counts per image (made once, on the engine worker, when the images are read), the sentence of step 1 (how
many images, the share of the image in percent, the reference image's own share, and what K-DIC does) and the share
inside the ROI of the reference image for step 2. No engine maths: counts of the reader's own flags.

What K-DIC does depends on the profile of the analysis (D-167a): "robust" keeps the measurement points there and
marks them SATURATED (D-166e); "strict", the rule before it, leaves out every point whose subset, with its margin,
touches such a pixel. `PROFILE` is the profile the window's runs use: `runspec.USER_DEFAULT_PROFILE` (robust, the
window's default; D-167a, unit T8-DEFAULT); `note` names both profiles when it is given none. The engine's reader
words its own warning by the same rule (kdic.io.near_white).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kdic_gui.screens.analyse.model.runspec import USER_DEFAULT_PROFILE

PROFILES = ("robust", "strict")
PROFILE: str | None = USER_DEFAULT_PROFILE      # the profile the window's runs use (runspec.run_kwargs)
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
WHAT_HELPS = "Less light, a diffuser or a shorter exposure removes the glare."


def what_kdic_does(profile: str | None = None) -> str:
    """The words for one profile ("robust" or "strict"), or for both when the profile is not known (None)."""
    if profile is None:
        return BOTH
    if profile not in WHAT_KDIC_DOES:
        raise ValueError(f"profile {profile!r} is not one of {PROFILES}")
    return WHAT_KDIC_DOES[profile]


@dataclass(frozen=True)
class NearWhite:
    name: str
    flagged: int
    total: int


def share_text(part: int, whole: int) -> str:
    """`part` of `whole` as a percent with one decimal; never "0" above none ("less than 0.1 %"), never "100" below
    all ("99.9 %"). The engine's reader words its own warning by the same rule (kdic.io.near_white)."""
    part, whole = int(part), int(whole)
    if part <= 0 or whole <= 0:
        return "0 %"
    if part >= whole:
        return "100 %"
    percent = 100.0 * part / whole
    if percent < 0.1:
        return "less than 0.1 %"
    return f"{min(round(percent, 1), 99.9):.1f} %"


def bright_map(image, frame) -> np.ndarray | None:
    """The bright pixels of one image as the engine read it: the reader's own map when the image carries one, else
    the pixels at the full scale of an integer image; None when neither is known (nothing is guessed)."""
    own = getattr(image, "saturated", None)
    if own is not None:
        return np.asarray(own, dtype=bool)
    data, full = np.asarray(image.data), getattr(frame, "full_scale", None)
    if full is None or data.dtype.kind not in "ui":
        return None
    return data >= full


def counts(info) -> tuple[NearWhite, ...]:
    """Per image of the engine's SeriesInfo (file order) its bright pixels; () when no image says."""
    rows = []
    for frame, image in zip(info.frames, info.series.images):
        m = bright_map(image, frame)
        if m is not None:
            rows.append(NearWhite(frame.name, int(np.count_nonzero(m)), int(m.size)))
    return tuple(rows)


def note(rows, reference: str | None, profile: str | None = None) -> str:
    """Step 1's sentence; "" when no image holds a bright pixel (or none says). `profile`: the profile of the
    analysis when the caller knows it (None: both are named)."""
    hit = [r for r in rows if r.flagged > 0]
    if not hit:
        return ""
    shares = sorted(hit, key=lambda r: r.flagged / r.total)
    low, high = share_text(shares[0].flagged, shares[0].total), share_text(shares[-1].flagged, shares[-1].total)
    span = high if low == high else f"{low} to {high}"
    if len(rows) == 1:
        head = ("the image holds pixels at or near the camera's white level (glare or over-exposure): "
                f"{span} of the image")
    else:
        head = (f"{len(hit)} of {len(rows)} images hold pixels at or near the camera's white level (glare or "
                f"over-exposure): {span} of the image")
        ref = next((r for r in rows if r.name == reference), None)
        if ref is not None:
            head += f"; in the reference image {ref.name} " + (share_text(ref.flagged, ref.total) if ref.flagged
                                                                else "none")
    return f"Bright pixels: {head}. {what_kdic_does(profile)} {WHAT_HELPS}"


def roi_share(bright, roi) -> tuple[int, int] | None:
    """(bright pixels inside the ROI, the ROI's pixels); `roi` None is the whole image; None without a map."""
    if bright is None:
        return None
    bright = np.asarray(bright, dtype=bool)
    if roi is None:
        return int(np.count_nonzero(bright)), int(bright.size)
    roi = np.asarray(roi, dtype=bool)
    return int(np.count_nonzero(bright & roi)), int(np.count_nonzero(roi))


def roi_text(share: tuple[int, int] | None) -> str:
    if share is None or share[0] <= 0 or share[1] <= 0:
        return ""
    return f"Bright pixels in the ROI of the reference image: {share_text(*share)}."
