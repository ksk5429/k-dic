"""The report's "## Analysis profile and marks" section (TRAIN8 unit T8-FLAGS, items 3 and 7; the red team's B3;
RQ-REAL2 Q3: "`k-dic report` ... must show the robust profile and the marks").

Provenance: written by the T8-FLAGS builder from the lead's decisions for stage 6 (notes_r227/T8-FLAGS.md); no
third-party code.

`section(root)` reads a run folder: its analysis profile (`kdic.analysis_profile`), the result file's flags over its
valid points (each warning mark of the register with its count and sentence, each information bit with its count,
named "not a mark"), and, for a robust run, robust.json's sentences of what the robust profile filled ("settings:
...", unit T8-ENTRY) and the robust summary's mark lines ("marked: ..." and "information (not a warning): ...").
It never raises over what the folder holds: an unreadable part is stated.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import kdic.flag_words as flag_words  # by full name (kdic.__getattr__ would load kdic.api)
from kdic.analysis_profile import ROBUST_JSON, analysis_profile, sentence

RESULT_NPZ = "result_refresults2.npz"
HEAD = "## Analysis profile and marks"
SUMMARY_MARK_LINES = ("marked: ", "information (not a warning): ")


def _listed(counts: dict, words: bool) -> str:
    return ", ".join(f"{name} {n}" + (f" ({flag_words.SENTENCES[name]})" if words else "")
                     for name, n in counts.items())


def _totals(root: Path) -> tuple[dict, dict] | str:
    path = root / RESULT_NPZ
    if not path.is_file():
        return f"the run folder has no {RESULT_NPZ}: no mark can be counted"
    try:
        with np.load(path, allow_pickle=False) as z:
            if "flags" not in z.files or "valid" not in z.files:
                return f"{RESULT_NPZ} holds no flags: no mark can be counted"
            flags, valid = np.asarray(z["flags"]), np.asarray(z["valid"], bool)
    except (OSError, ValueError) as exc:
        return f"{RESULT_NPZ} could not be read ({exc}): no mark can be counted"
    flat_f, flat_v = flags.reshape(1, -1), valid.reshape(1, -1)
    return flag_words.mark_counts(flat_f, flat_v)[0], flag_words.information_counts(flat_f, flat_v)[0]


def _summary_lines(root: Path) -> list[str]:
    path = root / ROBUST_JSON
    if not path.is_file():
        return []
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        lines, filled = doc["summary"]["lines"], doc.get("filled", [])
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return [f"{ROBUST_JSON} could not be read ({exc}): the robust summary's mark lines are not in this report"]
    return ([f"settings: {ln}" for ln in filled]               # what the robust profile filled (unit T8-ENTRY, W5)
            + [f"robust summary: {ln}" for ln in lines if str(ln).startswith(SUMMARY_MARK_LINES)])


def section(root) -> str:
    """The section's markdown (module docstring)."""
    root = Path(root)
    lines = [HEAD, "", f"- {sentence(analysis_profile(root))}"]
    totals = _totals(root)
    if isinstance(totals, str):
        lines.append(f"- {totals}")
    else:
        warned, told = totals
        lines.append("- warning marks over all valid point results: "
                     + (_listed(warned, True) if warned else "no valid point carries a warning mark"))
        if told:
            lines.append(f"- information (not a mark): {_listed(told, False)}")
    lines += [f"- {ln}" for ln in _summary_lines(root)]
    return "\n".join(lines) + "\n"
