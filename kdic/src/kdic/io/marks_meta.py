"""The marks of a result in its exports' metadata (TRAIN8 unit T8-FLAGS, item 2; D-166: "flags travel into every
export"; D-167e: no doubtful value is shown without a mark).

Provenance: written by the T8-FLAGS builder from the lead's decisions for stage 6 (notes_r227/T8-FLAGS.md); no
third-party code.

`block` counts, per frame, the valid points (KR-024: status CONVERGED and finite u, v; 'valid' keeps its rule), the
marked ones among them (a warning mark of the register, `kdic.flag_words`), each warning mark by name and each
information bit by name (counted, not a mark). `csv_lines` gives the two comment lines of a CSV that say the same;
`point_marks` and `record_flag_names` name the bits of one point.
"""
from __future__ import annotations

import numpy as np

import kdic.flag_words as flag_words  # by full name: `from kdic import` would load kdic.api (kdic.__getattr__)
from kdic.status import Flag

RULE = ("a point is marked when it is valid (status CONVERGED and finite u, v; KR-024) and carries a warning mark of "
        "flag_register; information bits say how a value was solved, are counted apart and are not marks")


def point_marks(value: int) -> str:
    """The warning marks of one flag value, joined with "|" in bit order ("" for none)."""
    return "|".join(flag_words.warning_names_of(int(value)))


def record_flag_names(value: int) -> str:
    """Every set bit of one record flag value (`kdic.status.Flag`) by name, joined with "|" in bit order."""
    return "|".join(b.name for b in sorted(Flag, key=int) if int(value) & int(b))


def block(flags, valid, frame_index) -> dict:
    """The `marks` block: the rule and, per frame, its index, valid, marked, unmarked, by_mark and information."""
    flags = np.atleast_2d(np.asarray(flags))
    valid = np.atleast_2d(np.asarray(valid, bool))
    by_mark = flag_words.mark_counts(flags, valid)
    info = flag_words.information_counts(flags, valid)
    marked = flag_words.marked(flags, valid).sum(axis=1)
    n_valid = valid.sum(axis=1)
    per = [{"frame": int(fi), "valid": int(v), "marked": int(m), "unmarked": int(v - m), "by_mark": b,
            "information": i}
           for fi, v, m, b, i in zip(np.asarray(frame_index).ravel(), n_valid, marked, by_mark, info)]
    return {"rule": RULE, "per_frame": per}


def _listed(counts: dict) -> str:
    return ", ".join(f"{name} {n}" for name, n in counts.items())


def csv_lines(marks: dict) -> list[str]:
    """'# marks: ...' (the warning marks with their sentences, and the rule) and '# marks per frame: ...'."""
    names = "; ".join(f"{name} ({flag_words.SENTENCES[name]})" for name in flag_words.warning_names())
    frames = "; ".join(f"frame {p['frame']}: {p['marked']} of {p['valid']} valid points marked"
                       + (f" ({_listed(p['by_mark'])})" if p["by_mark"] else "") for p in marks["per_frame"])
    return [f"# marks: the warning marks (column 'marks'): {names}. Rule: {marks['rule']}",
            f"# marks per frame: {frames}"]
