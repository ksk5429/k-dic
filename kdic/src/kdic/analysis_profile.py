"""Which analysis profile made a result: the ONE reader the report, the figure notes and the exports use (TRAIN8
unit T8-FLAGS, item 7; lead ruling 247; D-167 question 1: the robust profile is the users' default, the strict
profile the known-answer tests' named one).

Provenance: written by the T8-FLAGS builder from the lead's decisions for stage 6 (notes_r227/T8-FLAGS.md); no
third-party code.

`analysis_profile(source)` gives "robust" or "strict" for
- a result (`kdic.analyse`'s, with `blocks`): "robust" when it holds blocks["robust"] (the robust driver's record);
- a run folder (a path): "robust" when it holds robust.json (`robust.summary.JSON_NAME`), else what its
  run_info.json records under FIELD (the strict runs' record that unit T8-DEFAULT adds; the integrator's seam);
- an exported meta (a dict, `meta_json` read back): its FIELD, else "robust" when its labels name the robust profile.
Anything else is "strict": a strict run records no profile of its own before T8-DEFAULT. The field is
"analysis_profile", never the bare "profile", which already names the execution profile (reference or fast).
"""
from __future__ import annotations

import json
from pathlib import Path

FIELD = "analysis_profile"
ROBUST, STRICT = "robust", "strict"
ROBUST_JSON, RUN_INFO = "robust.json", "run_info.json"
_ROBUST_LABEL = "robust profile ("                          # robust.run's labels.warnings prefix


def _folder(root: Path) -> str:
    if (root / ROBUST_JSON).is_file():
        return ROBUST
    try:
        info = json.loads((root / RUN_INFO).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return STRICT
    return ROBUST if isinstance(info, dict) and info.get(FIELD) == ROBUST else STRICT


def _meta(meta: dict) -> str:
    if meta.get(FIELD) in (ROBUST, STRICT):
        return meta[FIELD]
    warned = (meta.get("labels") or {}).get("warnings") or ()
    return ROBUST if any(str(w).startswith(_ROBUST_LABEL) for w in warned) else STRICT


def analysis_profile(source) -> str:
    """"robust" or "strict" of a result, a run folder or an exported meta (module docstring)."""
    if isinstance(source, (str, Path)):
        return _folder(Path(source))
    if isinstance(source, dict):
        return _meta(source)
    blocks = getattr(source, "blocks", None) or {}
    return ROBUST if blocks.get("robust") is not None else STRICT


def sentence(profile: str) -> str:
    """The profile in one plain line for a report, a figure note or a CSV comment."""
    if profile == ROBUST:
        return ("analysis profile: robust (doubtful values are kept with a warning mark and their stated sigma, the "
                "fallback ladder retries lost points; every mark is named)")
    return "analysis profile: strict (a point that fails a test is left without a value; no fallback)"
