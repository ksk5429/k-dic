"""`replay_run` of the `kdic.api` facade (contracts/kdic_engine_api.md 10, FR-027, SC-003): a complete run made
again from its run_info.json, every array compared. `kdic.api_run` re-exports every name here; the run record
(RUN_INFO) and the run itself (`_run`) stay `kdic.api_run`'s, imported when a replay runs (api_run imports this
module).

Provenance: moved unchanged in behaviour by the TRAIN9 T9-SPLIT builder (gap G18, ruling 4361 q6) from `api_run.py`
(written by the lane API builder from spec 002 FR-027 and the contract, specification level); no third-party code.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kdic.api_measures import _quiet
from kdic.api_refusals import RunRefused, make
from kdic.commands import analyse as an
from kdic.execution import Execution
from kdic.io.images import read_series
from kdic.io.runstore import MANIFEST, RunStore, sha256_file
from kdic.io.schema import load_npz
from kdic.robust import profile as robust_profile
from kdic.settings import AnalysisSettings


# ------------------------------------------------------------------ replay_run (contract 10, FR-027, SC-003)
@dataclass(frozen=True)
class ReplayResult:
    identical: bool
    differing: tuple[str, ...]               # arrays of result_refresults2.npz that differ (meta_json excluded)
    missing_or_changed: tuple[str, ...]      # images missing or whose sha256 differs; nothing ran


def _refuse_replay(cause: str):
    raise RunRefused([make("replay", cause)])


def _replay_inputs(run: Path) -> dict:
    from kdic.api_run import RUN_INFO, RUN_INFO_SCHEMA  # noqa: PLC0415  (api_run imports this module)
    if not (run / RUN_INFO).is_file():
        _refuse_replay(f"{run.name} has no {RUN_INFO}: it was not made through kdic.run_analysis, so its noise and "
                       "mask inputs are not recorded")
    if an.run_state(run) != "complete":
        _refuse_replay(f"{run.name} is {an.run_state(run)}; only a complete run is re-created")
    info = json.loads((run / RUN_INFO).read_text(encoding="utf-8"))
    if info.get("schema") != RUN_INFO_SCHEMA or info.get("manifest_sha256") != sha256_file(run / MANIFEST):
        _refuse_replay(f"{run.name}/{RUN_INFO} does not name this run's manifest (schema or sha256 differs)")
    if info["noise"]["kind"] == "model":
        _refuse_replay(f"{run.name} used a noise model ({info['noise']['type']}), which is not re-created from "
                       f"{RUN_INFO} in this build")
    mask = info.get("roi_mask_image")
    if mask is not None and "path" not in mask:
        _refuse_replay(f"{run.name} took its ROI mask as an array, which {RUN_INFO} does not hold")
    return info


def replay_run(run_dir, *, out, progress=None, cancel=None) -> ReplayResult:
    """Re-create a complete run into `out` (FR-027): every image's sha256 is checked first, and when one is missing
    or differs nothing runs and the images are named; otherwise the run is made again with its settings, inputs,
    labels, record and analysis profile (interface "replay"; a run_info.json without "analysis_profile" was made
    strict) and every array of its record is compared with the old run's."""
    from kdic.api_run import _run  # noqa: PLC0415  (api_run imports this module)
    run = Path(run_dir)
    info = _replay_inputs(run)
    entries = RunStore.open(run).entries
    bad = tuple(e.name for e in entries if not Path(e.path).is_file() or sha256_file(e.path) != e.sha256)
    mask = info.get("roi_mask_image")
    if mask is not None and (not Path(mask["path"]).is_file() or sha256_file(mask["path"]) != mask["sha256"]):
        bad += (Path(mask["path"]).name,)
    if bad:
        return ReplayResult(False, (), bad)
    settings = _quiet(lambda: AnalysisSettings.from_document(
        json.loads((run / "settings.json").read_text(encoding="utf-8"))))
    paths = [e.path for e in entries]
    images = read_series(paths, allow_mixed_depth=True) if info["mixed_depth_confirmed"] else paths
    noise = info["noise"].get("value")
    new = _run(images, settings, roi_mask_image=None if mask is None else mask["path"], noise=noise,
               execution=Execution(**info["execution"]), out=out, export=tuple(info["export"]), progress=progress,
               cancel=cancel, full_scale=info["full_scale"], record=info["record"], labels=tuple(info["labels"][1:]),
               interface="replay", replay_of=str(run),
               profile=info.get("analysis_profile", robust_profile.STRICT))      # before T8-DEFAULT: strict
    name = an.RESULT_FILES["npz"]
    old_arrays, new_arrays = load_npz(run / name), load_npz(Path(out) / name)
    keys = sorted((set(old_arrays) | set(new_arrays)) - {"meta_json"})
    differing = tuple(k for k in keys if k not in old_arrays or k not in new_arrays
                      or not np.array_equal(old_arrays[k], new_arrays[k], equal_nan=old_arrays[k].dtype.kind == "f"))
    if not differing and new.blocks["result_digest"] != info["result_digest"]:
        differing = ("result_digest",)
    return ReplayResult(not differing, differing, ())
