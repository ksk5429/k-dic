"""How a robust run ends: the result with the ladder's points, the cancelled run folder and the crashed one (TRAIN8
unit RQ8; `assemble` and `cancelled` moved from `kdic.robust.run` unchanged by unit T8-ENTRY to keep that module
under KR-155's 400 lines; `crashed` is T8-ENTRY's item 3).

Provenance: `assemble` and `cancelled` are `kdic.robust.run`'s `_assemble` and `_cancelled` of lane/robust a5ec15bc,
moved by the T8-ENTRY builder (lead ruling 252); `crashed` written by the T8-ENTRY builder from ruling 251 (b)8 over
T8-NS's crash record (`core.run_record`, `commands._analyse_run._crash`); no third-party code.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from kdic.core import field
from kdic.core.fieldtypes import Cancelled
from kdic.io.schema import result_digest
from kdic.robust import ladder, matching
from kdic.robust import marks as warning_marks
from kdic.robust.profile import SCHEMA
from kdic.status import Flag, Status


def assemble(result, frames: list[ladder.Frame], record: dict):
    """The result with the ladder's points: an untouched point keeps every value of the engine's solve bit for bit."""
    stack = lambda name: np.stack([getattr(fr, name) for fr in frames])  # noqa: E731
    status, flags = stack("status"), stack("flags")
    touched = (status != result.status) | (flags != result.flags) | warning_marks.moved(stack, result)   # SIGMA

    def merged(old, new):
        out = np.array(old, copy=True)
        out[touched] = new[touched]
        return out
    big_f = stack("F")
    changes = {"status": status, "flags": flags, "u": merged(result.u, stack("u")), "v": merged(result.v, stack("v")),
               "zncc": merged(result.zncc, stack("zncc")), "znssd_ratio": merged(result.znssd_ratio, stack("ratio")),
               "iterations": merged(result.iterations, stack("iterations")),
               "sf_dudx": merged(result.sf_dudx, big_f[:, :, 0, 0] - 1.0), "sf_dudy": merged(result.sf_dudy, big_f[:, :, 0, 1]),
               "sf_dvdx": merged(result.sf_dvdx, big_f[:, :, 1, 0]), "sf_dvdy": merged(result.sf_dvdy, big_f[:, :, 1, 1] - 1.0),
               "sigma_u": merged(result.sigma_u, stack("sigma_u")), "sigma_v": merged(result.sigma_v, stack("sigma_v")),
               "cov_uv": merged(result.cov_uv, stack("cov_uv"))}
    if result.params is not None:
        changes["params"] = merged(result.params, stack("params"))
    if result.gradient_cov is not None:
        changes["gradient_cov"] = merged(result.gradient_cov, stack("gradient_cov"))
    blocks, diag = matching.noted(dict(result.blocks)), dict(result.blocks["diagnostics"])
    gained = touched & (status == Status.CONVERGED) & (result.status != Status.CONVERGED)
    masks = dict(diag["masks"])
    masked = stack("masked") & (status == Status.MASKED)
    masks.update(saturated=masked, saturated_share=merged(masks["saturated_share"], stack("share")),
                 masked_points=int(np.count_nonzero(masked)),
                 flagged_points=int(masks["flagged_points"]) + int(np.count_nonzero(
                     gained & ((flags & np.uint16(Flag.SATURATED)) != 0))))
    diag.update(exit_reason=merged(diag["exit_reason"], stack("exit_reason")), masks=masks,
                parent=np.where(gained, -1, diag["parent"]), rank=np.where(gained, -1, diag["rank"]))
    for a in (diag["exit_reason"], diag["parent"], diag["rank"], masks["saturated"], masks["saturated_share"]):
        a.setflags(write=False)
    blocks["diagnostics"] = diag
    if blocks["reference"].get("lost_at_frame") is not None:       # the frame of the latest loss, -1 while alive
        alive = status == Status.CONVERGED
        last = np.where(alive.any(axis=0), alive.shape[0] - 1 - np.argmax(alive[::-1], axis=0), -1)
        blocks["reference"] = {**blocks["reference"], "lost_at_frame": np.where(alive[-1], -1, last + 2)}
    arrays = {"rung": stack("rung"), "subset": stack("subset"), "agree": stack("agree")}
    for a in arrays.values():
        a.setflags(write=False)
    blocks["robust"] = {**record, "arrays": arrays}
    blocks["labels"] = {**blocks["labels"], "warnings": list(blocks["labels"].get("warnings", ())) + [
        f"robust profile ({SCHEMA}): {line}" for line in record["summary"]["lines"]]}
    out = dataclasses.replace(result, **changes, blocks=blocks)
    present = {k: getattr(out, k) for k in field.REPORTED if getattr(out, k, None) is not None}
    return dataclasses.replace(out, blocks={**out.blocks, "result_digest": result_digest(present)})


def crashed(ar, out, images, settings, image_base, exc: BaseException, phase: str, t0: float, *,
            solved: bool) -> None:
    """crash.json of a robust run that ended in `exc` with a run folder `out` (unit T8-ENTRY; T8-NS's finish line 3:
    no traceback, no folder left half written): the folder is opened when the run had not written it yet (index.json,
    settings.json: `settings`) and closed with crash.json (`commands._analyse_run._crash`, which adds the note
    `k-dic analyse` names the record by). Before the series was `solved` an OSError, ValueError, TypeError or
    held-back list is a refusal of the inputs, which writes nothing (as `commands.analyse.end_of_run` reads it),
    unless a solve had already written the folder; after it every exception is a crash. Cancelled is not a crash
    (`cancelled`). Writing the record never replaces the run's own exception: a failure here is not raised."""
    from kdic.io.heldout import HeldOutListError  # noqa: PLC0415
    from kdic.io.runstore import INDEX  # noqa: PLC0415
    root = None if out is None else Path(out)
    if root is None or isinstance(exc, Cancelled) or not isinstance(exc, Exception):
        return
    written = (root / INDEX).is_file()
    if not (solved or written) and isinstance(exc, (OSError, ValueError, TypeError, HeldOutListError)):
        return
    try:
        store = ar.RunStore.open(root) if written else ar.RunStore.create(root)
        if not written:
            ar._open(store, field.inputs(images), settings, image_base)
    except Exception:  # noqa: BLE001  (the record must never replace the run's own exception)
        return
    ar._crash(store, exc, phase, None, settings, t0)


def cancelled(ar, out, images, settings, image_base, t0: float) -> None:
    """FR-019, as the strict run: a cancelled run leaves cancelled.json and no manifest (a folder the solve already
    wrote, cancelled while frame 1 was seeded, is left as it is)."""
    if out is None:
        return
    try:
        store = ar.RunStore.create(out)
    except FileExistsError:
        return
    ar._open(store, field.inputs(images), settings, image_base)
    ar._cancelled(store, t0)
