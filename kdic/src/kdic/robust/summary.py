"""The plain end-of-run summary of a robust run and its files in the run folder (TRAIN8 unit RQ8 (c), (d); D-166).

Provenance: written by the RQ8 builder from the unit's brief of 11 Nov 2026 ("a plain end-of-run summary: frames with
a field, share of points kept, flagged by flag, lost by reason, and what the mode changed") and D-166's "nothing
doubtful is presented as good"; no third-party code.

`frame_record` counts one frame after its ladder; `summarise` adds the frames up and writes the lines that
`k-dic analyse` prints and that travel in labels["warnings"] with every export; `write` puts robust.json (the record
without its arrays) and robust.npz (rung int8, subset int16, agree float64, each (F, P)) into the run folder.
"""
from __future__ import annotations

import json

import numpy as np

import kdic.flag_words as flag_words  # by full name: `from kdic import` would load kdic.api (kdic.__getattr__)
from kdic.robust import notes
from kdic.status import Flag, Status

JSON_NAME, NPZ_NAME = "robust.json", "robust.npz"
NPZ_SCHEMA = "kdic-robust-run-arrays/1"
# The words and the class of every flag bit are the register's (`kdic.flag_words`, unit T8-FLAGS; lead ruling 247
# (e)6): a warning mark says the value may be off by more than its look suggests; every other bit is information
# about how the value was solved. Both names stay for their readers; `summarise` reads the class at call time.
FLAG_WORDS = flag_words.SENTENCES
WARNINGS = flag_words.warning_names()
STATUS_WORDS = {
    "MASKED": "more than half of the subset clipped",
    "OUT_OF_BOUNDS": "the subset left the image or the ROI",
    "REJECTED_NOISE": "a poor match that no rung could keep",
    "DISCONTINUITY": "a jump across the subset",
    "NOT_REACHED": "no solved point near enough to start from",
    "MAX_ITER": "no convergence",
    "DIVERGED": "no convergence",
    "FLAT": "no pattern in the subset",
    "DEGENERATE": "the pattern does not fix the motion",
    "SINGULAR": "the pattern does not fix the motion",
    "NAN_INPUT": "no finite pixel",
}


def _flag_counts(flags: np.ndarray) -> dict[str, int]:
    out = {}
    for bit in Flag:
        n = int(np.count_nonzero(flags & np.uint16(bit)))
        if n:
            out[bit.name] = n
    return out


def _status_counts(status: np.ndarray) -> dict[str, int]:
    codes, n = np.unique(status, return_counts=True)
    return {Status(int(c)).name: int(k) for c, k in zip(codes, n)}


def frame_record(fr, frame: int, image: str, before: int, tried: list[dict], marks: list[str], dropped: int) -> dict:
    """One frame after its ladder. frame: 1-based; before: the points the run's own solve kept."""
    from kdic.robust.ladder import RUNGS  # noqa: PLC0415  (ladder imports the engine)
    alive = fr.alive
    kept, points = int(np.count_nonzero(alive)), int(alive.size)
    rungs, n = np.unique(fr.rung[alive], return_counts=True)
    rec = {"frame": frame, "image": image, "points": points, "kept_by_the_run": before, "kept": kept,
           "share": kept / points, "field": kept > 0, "rungs": tried,
           "by_rung": {RUNGS[int(r)]: int(k) for r, k in zip(rungs, n)},
           "flags": _flag_counts(fr.flags[alive]), "lost": _status_counts(fr.status[~alive]), "marks": list(marks),
           "given_back": int(dropped)}
    if kept == 0:
        why = ", ".join(f"{name} {k}" for name, k in sorted(rec["lost"].items()))
        refused = " / ".join(sorted({t["refused"].split(";")[0][:200] for t in tried if t.get("refused")}))
        rec["sentence"] = (f"frame {frame} ({image}): no point could be solved ({why})"
                           + (f"; the whole-image search was refused ({refused})" if refused else "")
                           + "; the run went on with the next frame")
    return rec


def _add(total: dict, part: dict) -> None:
    for name, n in part.items():
        total[name] = total.get(name, 0) + n


def _listed(counts: dict, words: dict) -> str:
    return ", ".join(f"{name} {n}" + (f" ({words[name]})" if name in words else "")
                     for name, n in sorted(counts.items(), key=lambda kv: -kv[1]))


def summarise(record: dict, n_points: int) -> dict:
    """The run's summary from its per-frame records, with the plain `lines`."""
    frames = record["frames"]
    flagged, lost, by_rung = {}, {}, {}
    for fr in frames:
        _add(flagged, fr["flags"]), _add(lost, fr["lost"]), _add(by_rung, fr["by_rung"])
    n_f, total = len(frames), max(len(frames) * n_points, 1)
    kept, own = sum(fr["kept"] for fr in frames), sum(fr["kept_by_the_run"] for fr in frames)
    with_field = sum(fr["field"] for fr in frames)
    least = min(frames, key=lambda fr: fr["share"])
    changed = [f"{c['field']} {c['from']} -> {c['to']} ({c['why']})" for c in record["preflight"]["changes"]]
    changed += [f"run-level fallback: {a['attempt']}" for a in record["attempts"][1:] if a["outcome"] == "solved"]
    climbed = sum(1 for fr in frames if any(t["rung"] != 4 for t in fr["rungs"]))
    lines = [f"{with_field} of {n_f} frame(s) have a field; {kept / total:.1%} of the {total} point results hold a "
             f"value ({own / total:.1%} from the run's own solve; the fallback ladder was climbed on {climbed} "
             f"frame(s))" + (f"; {notes.CAVEAT}" if notes.repeating(record) else ""),   # FIX-SEED2 (item 3)
             f"least covered: frame {least['frame']} ({least['image']}) with {least['share']:.1%} of its points"]
    warnings_now = flag_words.warning_names()
    warned = {name: n for name, n in flagged.items() if name in warnings_now}
    told = {name: n for name, n in flagged.items() if name not in warnings_now}
    lines.append("marked: " + (_listed(warned, FLAG_WORDS) if warned else "no point carries a warning mark"))
    if told:
        lines.append("information (not a warning): " + _listed(told, FLAG_WORDS))
    lines.append("lost: " + (_listed(lost, STATUS_WORDS) if lost else "no point was lost"))
    lines.append("the mode changed: " + ("; ".join(changed) if changed else "no setting"))
    lines += notes.lines(record)                        # FIX-STATIC: the noise and the match prefilter (D4)
    lines += [fr["sentence"] for fr in frames if not fr["field"]]
    lines += [m if m.startswith("frame") else f"frame {fr['frame']}: {m}" for fr in frames for m in fr["marks"]]
    if record["preflight"]["error"]:
        lines.append(record["preflight"]["advice"][0])
    return {"frames": n_f, "frames_with_field": int(with_field), "points": n_points, "share_kept": kept / total,
            "share_kept_by_the_run": own / total, "least_share": least["share"], "least_frame": least["frame"],
            "flagged": flagged, "warned": warned, "information": told, "lost": lost, "by_rung": by_rung, "changed": changed, "lines": lines}


def printed(record: dict) -> list[str]:
    """What `k-dic analyse` prints for a robust run: the preflight's advice, then the summary's lines."""
    return ([f"preflight: {line}" for line in record["preflight"]["advice"]]
            + [f"summary: {line}" for line in record["summary"]["lines"]])


def write(store, result) -> list[str]:
    """robust.json and robust.npz of a robust run's result into its run folder; [] for a result without the block."""
    record = result.blocks.get("robust")
    if record is None:
        return []
    from kdic.commands._analyse_run import _plain, _run_id  # noqa: PLC0415  (the run path's JSON rule and run id)
    from kdic.io.schema import save_npz  # noqa: PLC0415
    from kdic.release import release_identity  # noqa: PLC0415
    head = {"run_id": _run_id(store), "result_digest": result.blocks["result_digest"], "release": release_identity()}
    store.write_json(JSON_NAME, _plain({**{k: v for k, v in record.items() if k != "arrays"}, **head}))
    meta = json.dumps(_plain({"schema": NPZ_SCHEMA, **head, "rungs": record["rungs"]}), sort_keys=True)
    save_npz(store.root / NPZ_NAME, {**record["arrays"], "meta_json": np.array(meta)})
    return [JSON_NAME, NPZ_NAME]
