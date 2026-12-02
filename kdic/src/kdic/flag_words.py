"""The register of the per-point flag bits in plain words (TRAIN8 unit T8-FLAGS; D-166, D-167; lead ruling 247 (e)6).

Provenance: written by the T8-FLAGS builder from the lead's decisions for stage 6 (notes_r227/T8-FLAGS.md) and the
words the robust summary and the window used before (robust/summary.py, kdic_gui model/quality.py); no third-party
code.

Every bit of `kdic.status.Flag` is of one of two classes, read at call time from `status.WARNING_FLAGS` and
`status.INFORMATION_FLAGS` (never a copy here):
- a WARNING mark says the value may be off by more than its look suggests (D-167e: "no doubtful value is shown
  without a mark"); a point that carries one is MARKED in every export, figure, report and window reader;
- an INFORMATION bit says how the value was solved; it is counted, never drawn as a mark.

Beside its class each bit has short `words` (a legend or the window), a `sentence` (a clause the readers join into
their own lines; it ends with no full stop) and its role in strain. The role is not the class: the strict strain
leaves out `status.STRAIN_EXCLUDED_FLAGS`, and the robust fields weight down the bits of `post.quality.DOUBT_FLAGS`
(the strain weights, derived from this register at each use by `post.quality.doubt_flags`: the warning marks but
JUMP, plus LOW_ZNCC_INFO; unit T8-READERS, lead ruling 251 (b)6), so LOW_ZNCC_INFO is information but down-weighted,
and JUMP is a warning kept out of every strain. "Marked" (a warning mark) and "down-weighted in strain" are two
different things.

'valid' keeps the KR-024 rule (status CONVERGED and finite u, v): a marked point is valid AND marked.
"""
from __future__ import annotations

import numpy as np

import kdic.status as status_mod  # by full name: the two lists are read at call time
from kdic.status import Flag

WARNING, INFORMATION = "warning", "information"
STRAIN_ROLES = {
    "out": "kept out of strain",
    "strict_out": "kept out of the strict strain; down-weighted in the robust strain",
    "down": "down-weighted in the robust strain; full weight in the strict strain",
    "full": "full weight in strain",
    "strain_own": "a mark of a PLS1 strain value itself; no displacement point carries it",    # T9-PLSREAD
}
WORDS = {
    "REDUCED_WINDOW": "reduced window",
    "REDUCED_ORDER": "reduced order",
    "RETRY_USED": "second try",
    "GUIDE_FAR": "far from its guide point",
    "SATURATED": "glare",
    "LOW_ZNCC_INFO": "weak match",
    "RECOVERED": "came back after a loss",
    "JUMP": "sudden jump",
    "SEED_DOUBTFUL": "doubtful seed",
    "SPARSE_PATTERN": "thin pattern",
    "ADAPTED_SUBSET": "enlarged subset",
    "KEPT_LOW_QUALITY": "poor match, kept",
    "HIGH_UNCERTAINTY": "large uncertainty",
    "REBUILT_CHANNELS": "rebuilt grey",
    "OCCLUDED": "something in front",           # T9-OCCL-F (lead ruling 282 (b))
    "OFF_CENTRE_WINDOW": "off-centre strain window",    # T9-PLSWARN (D-199c, lead ruling 297 (e))
}
SENTENCES = {
    "REDUCED_WINDOW": "a strain value from a smaller window than the full one (a neighbour was missing)",
    "REDUCED_ORDER": "solved with a lower-order shape function than the run's",
    "RETRY_USED": "solved by a retry",
    "GUIDE_FAR": "far from its guide node",
    "SATURATED": "the subset holds saturated or left-out pixels",
    "LOW_ZNCC_INFO": "its match score is low but within the acceptance",
    "RECOVERED": "back after a frame that lost it",
    "JUMP": "a jump across the subset: its value kept, sigma enlarged, out of strain",
    "SEED_DOUBTFUL": "grown from a seed whose place is in doubt, out of strict strain",
    "SPARSE_PATTERN": "its subset holds fewer than three pattern features while the field bends inside it beyond its "
                      "noise: its value may be off by more than its stated sigma",
    "ADAPTED_SUBSET": "solved with a larger subset than the run's",
    "KEPT_LOW_QUALITY": "doubtful: kept under the relaxed acceptance or from an ambiguous seed, sigma enlarged, out "
                        "of strict strain",
    "HIGH_UNCERTAINTY": "its stated uncertainty admits half a pixel (3 sigma >= 0.5 px)",
    "REBUILT_CHANNELS": "its subset holds superpixels whose grey was rebuilt from fewer photosites (the channel "
                        "rebuild option): its sigma is a lower bound",
    "OCCLUDED": "part of this point's subset did not show the specimen (something in front of it, or a local change "
                "of light)",                    # lead ruling 283 (b), T9-OCCL-F Q5: a glare halo is not 'in front'
    "OFF_CENTRE_WINDOW": "a strain value from a window whose points are not centred on its node (for example "
                         "one-sided at an edge): on a field whose strain varies it is off by the strain's gradient "
                         "times the window's offset",
}


def _bits() -> list[Flag]:
    return sorted(Flag, key=int)


def kind(bit: Flag) -> str:
    """"warning" or "information"; ValueError for a bit in neither of status's lists or in both."""
    w, i = bool(bit & status_mod.WARNING_FLAGS), bool(bit & status_mod.INFORMATION_FLAGS)
    if w == i:
        raise ValueError(f"flag {bit.name} is in {'both' if w else 'neither'} of status.WARNING_FLAGS and "
                         "status.INFORMATION_FLAGS: every bit must be of exactly one class")
    return WARNING if w else INFORMATION


def _strain(bit: Flag) -> str:
    from kdic.post.quality import DOUBT_FLAGS  # noqa: PLC0415  (the robust strain's weights, by name)
    if bit is Flag.OFF_CENTRE_WINDOW:      # set on the strain field's own flags only: nothing is weighted by it
        return STRAIN_ROLES["strain_own"]
    if bit & status_mod.STRAIN_EXCLUDED_FLAGS:
        return STRAIN_ROLES["strict_out" if bit.name in DOUBT_FLAGS else "out"]
    return STRAIN_ROLES["down" if bit.name in DOUBT_FLAGS else "full"]


def row(bit: Flag) -> dict:
    """One bit of the register: bit index, value, name, class, words, sentence, out_of_strain, strain."""
    return {"bit": int(bit).bit_length() - 1, "value": int(bit), "name": bit.name, "class": kind(bit),
            "words": WORDS[bit.name], "sentence": SENTENCES[bit.name],
            "out_of_strain": bool(bit & status_mod.STRAIN_EXCLUDED_FLAGS), "strain": _strain(bit)}


def table() -> list[dict]:
    """Every bit's `row`, in bit order: the `flag_register` block of the exports' metadata."""
    return [row(bit) for bit in _bits()]


def warning_mask() -> int:
    return int(status_mod.WARNING_FLAGS)


def warning_names() -> tuple[str, ...]:
    """The warning marks, in bit order."""
    return tuple(b.name for b in _bits() if kind(b) == WARNING)


def information_names() -> tuple[str, ...]:
    return tuple(b.name for b in _bits() if kind(b) == INFORMATION)


def label(name: str) -> str:
    """A bit in words with its engine name, "glare (SATURATED)"; a name the register does not hold, by itself."""
    return f"{WORDS[name]} ({name})" if name in WORDS else name


def warning_names_of(value: int) -> list[str]:
    """The warning marks a flag value carries, in bit order."""
    return [b.name for b in _bits() if int(value) & int(b) and kind(b) == WARNING]


def information_names_of(value: int) -> list[str]:
    return [b.name for b in _bits() if int(value) & int(b) and kind(b) == INFORMATION]


def marked(flags: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """Bool, the shape of `flags`: the kept points that carry a warning mark."""
    return np.asarray(kept, bool) & ((np.asarray(flags).astype(np.int64) & warning_mask()) != 0)


def _counts(flags: np.ndarray, kept: np.ndarray, names: tuple[str, ...]) -> list[dict[str, int]]:
    flags, kept = np.atleast_2d(np.asarray(flags).astype(np.int64)), np.atleast_2d(np.asarray(kept, bool))
    out = []
    for f, k in zip(flags, kept):
        row_counts = {name: int(np.count_nonzero(k & ((f & int(Flag[name])) != 0))) for name in names}
        out.append({name: n for name, n in row_counts.items() if n})
    return out


def mark_counts(flags: np.ndarray, kept: np.ndarray) -> list[dict[str, int]]:
    """Per frame (row of `flags`): warning mark -> kept points that carry it (a point with two marks counts under
    both; a mark no point carries is left out)."""
    return _counts(flags, kept, warning_names())


def information_counts(flags: np.ndarray, kept: np.ndarray) -> list[dict[str, int]]:
    return _counts(flags, kept, information_names())
