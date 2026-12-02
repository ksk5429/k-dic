"""The ROI mask image of a mask-ROI run, for the exact sigma form (lead ruling 58 1.28 (e); plan S8 rule 3, track A).

Provenance: written by the S8 track A builder from the ruling, the plan's rule 3 and kdic's own run folder records
(`api_run`'s run_info.json, the settings' `ROI.mask(sha256)`); no oracle or third-party code.

The exact form solves the run's points again on the run's images, and a mask ROI needs its mask image there. The
mask comes from the run folder: run_info.json's `roi_mask_image` (path and sha256, written by `kdic.run_analysis`),
or roi_mask.json (kdic-roi-mask/1: only the path and sha256, written by `k-dic analyse --roi-mask` through
`record_mask`; lead rulings 112 (b)(5) and 118 (b) CW-1, so a CLI mask run gets no full run_info.json and behaves
downstream as a rectangle run does), checked against the settings' ROI sha256; or from the user (`--mask PATH`),
whose file sha256 must equal the settings'. Anything else is refused with rule, cause, the fix "--mask PATH" and the
next step.
"""
from __future__ import annotations

import json
from pathlib import Path

RUN_INFO, ROI_MASK, ROI_MASK_SCHEMA = "run_info.json", "roi_mask.json", "kdic-roi-mask/1"
RULE = ("the exact form solves the run's points again on its images, so a mask ROI needs the run's mask image (plan S8 "
        "rule 3)")
FIX = "give the mask image the run used: --mask PATH"
NEXT = "run k-dic strain --sigma exact again with --mask PATH, or use --sigma stationary, which needs no mask"


class MaskRefused(ValueError):
    """A refusal with its rule, cause, fix and next step."""

    def __init__(self, cause: str) -> None:
        super().__init__(f"rule: {RULE}; cause: {cause}; fix: {FIX}; next step: {NEXT}")
        self.rule, self.cause, self.fix, self.next_step = RULE, cause, FIX, NEXT


def _sha256_of(path: Path) -> str:
    from kdic.io.images import read_image
    return read_image(path).info.sha256


def record_mask(run_dir, mask) -> Path:
    """Write roi_mask.json (kdic-roi-mask/1) into a complete run folder: the mask file's resolved path and its file
    sha256, the entry kdic.run_analysis records as run_info.json's `roi_mask_image`; never rewritten."""
    from kdic.io.runstore import sha256_file
    path = Path(run_dir) / ROI_MASK
    doc = {"schema": ROI_MASK_SCHEMA, "path": str(Path(mask).resolve()), "sha256": sha256_file(mask)}
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    return path


def _recorded(run_dir) -> dict:
    """The run folder's mask record: run_info.json's `roi_mask_image`, else roi_mask.json's; {} when neither."""
    info_path, mask_path = Path(run_dir) / RUN_INFO, Path(run_dir) / ROI_MASK
    if info_path.is_file():
        return json.loads(info_path.read_text(encoding="utf-8")).get("roi_mask_image") or {}
    if mask_path.is_file():
        doc = json.loads(mask_path.read_text(encoding="utf-8"))
        return doc if doc.get("schema") == ROI_MASK_SCHEMA else {}
    return {}


def mask_of_run(run_dir, settings: dict, given=None) -> Path | None:
    """The mask image path of a mask-ROI run (None when the run's ROI is not a mask). settings: the run's effective
    settings dict (its "roi" entry); given: the user's --mask PATH, else the path run_info.json or roi_mask.json
    records."""
    roi = (settings.get("settings", settings) or {}).get("roi") or {}
    if roi.get("kind") != "mask":
        return None
    want = roi.get("sha256")
    if given is not None:
        path = Path(given)
        if not path.is_file():
            raise MaskRefused(f"--mask {path} is not a file")
        got = _sha256_of(path)
        if got != want:
            raise MaskRefused(f"--mask {path} has sha256 {got}, but the run's ROI names {want}: another mask")
        return path
    rec = _recorded(run_dir)
    if "path" not in rec:
        raise MaskRefused(f"the run folder {Path(run_dir).name} records no mask image path (neither {RUN_INFO}'s "
                          f"roi_mask_image.path nor {ROI_MASK}: the run was not made through kdic.run_analysis or "
                          "k-dic analyse with a mask file)")
    path = Path(rec["path"])
    if not path.is_file():
        raise MaskRefused(f"the recorded mask image {path} is absent")
    got = _sha256_of(path)
    if got != want or rec.get("sha256") != want:
        raise MaskRefused(f"the recorded mask image {path} has sha256 {got} (recorded {rec.get('sha256')}), but the "
                          f"run's ROI names {want}")
    return path
