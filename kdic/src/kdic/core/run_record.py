"""What a run folder records when a run does not end as planned: a named refusal or a crash (TRAIN8 unit T8-NS;
D-166, D-166a, D-166b; spec 002 FR-019, FR-020; KR-042, KR-216).

Provenance: written by the TRAIN8 T8-NS builder from plans/train8/TRAIN8_PLAN.md section 2.2 (specification level) and
the R8-CODE and R8-BENCH findings of the 11 Nov 2026 real-specimen demo; no third-party code.

The author's rule (D-166b): a run gives what it can and says plainly what it could not. This module holds the words
and the records; it computes no number of a result. All of it belongs to the robust profile (D-167a): `goes_on` is
the unit's one switch, and with it off (the strict profile) nothing below is written and every run ends exactly as
before T8-NS.
- `NoPointAccepted` is FR-020 (no point accepted in any frame) as a ValueError that carries the run's outcome, so
  `commands._analyse_run` still writes the complete run folder, with every point's status, and refusal.json.
- `refusal_doc` is refusal.json (kdic-run-refusal/1): the rule, one plain sentence (the top reason and one piece of
  advice), the engine's own full text and the status counts per frame.
- `crash_doc` is crash.json (kdic-run-crash/1), written for any exception after the run folder exists: the phase, the
  last progress step (frame and stage), the exception with its traceback and a short summary of the settings. The
  GUI facade's error.json (kdic-api-error/1, `kdic.api_run`) stays as it is; crash.json is the engine's own record.
- `Stage` wraps the caller's progress callable and remembers the last step, so a crash names its frame and stage.
- `frame_note` and `frame_events`: a frame the run went on from (an ambiguous seed after frame 1, `core.seed_track`)
  is a sentence in labels.warnings and a structured item in labels.frame_events.
- `outcome` reads a run folder's end: "complete", "cancelled", "refused", "crashed" or "incomplete" (a power cut).
  `kdic.run_state` and its three states are unchanged (test_s7_interfaces pins them).

REASONS gives each exit reason (`kdic.status.Status`) its plain words and one piece of advice [prop]: wording only.
"""
from __future__ import annotations

import time
import traceback
from pathlib import Path

import numpy as np

from kdic.status import Status

REFUSAL, CRASH = "refusal.json", "crash.json"
REFUSAL_SCHEMA, CRASH_SCHEMA = "kdic-run-refusal/1", "kdic-run-crash/1"
OUTCOMES = ("complete", "cancelled", "refused", "crashed", "incomplete")
PHASES = ("prepare", "frames", "outputs")           # crash.json's phase: frame 1's seeding, the frame loop, the files
EVENTS = ("refused", "solved_from_track")           # labels.frame_events[...]["event"]
FRAME_REFUSED = "refused: ambiguous seed"           # the words of a refused frame's sentence, after "frame <f> "
TRACEBACK_LINES = 40                                # crash.json keeps the last lines of the traceback [prop]
CRASH_NOTE = "k-dic: this error is recorded in"     # the note on an exception whose crash.json was written
REFUSAL_NOTE = "k-dic: the run folder is complete; the refusal is recorded in"   # on an FR-020 error, likewise

# exit reason -> (what happened, in plain words; one piece of advice) [prop]
REASONS = {
    "MASKED": ("their subsets touch clipped (saturated) pixels",
               "lower the exposure or the light until no pixel clips, or keep the glare outside the ROI"),
    "REJECTED_NOISE": ("their match was not better than the image noise allows",
                       "use a larger subset, or check the focus and the contrast of the pattern"),
    "NOT_REACHED": ("no accepted starting point (seed) or neighbour gave them a first guess",
                    "check that the ROI lies on the speckle pattern, or place a seed on clear texture "
                    "(Seeding.positions)"),
    "MAX_ITER": ("the solver did not settle within its iteration limit",
                 "use a larger subset or a pattern of higher contrast"),
    "DIVERGED": ("the solver moved away from a match",
                 "use a larger subset, or an incremental reference when the motion between frames is large"),
    "FLAT": ("their subsets hold too little pattern contrast",
             "use a larger subset or a finer pattern of higher contrast"),
    "SINGULAR": ("the pattern in their subsets does not fix the motion", "use a larger subset"),
    "DEGENERATE": ("the pattern in their subsets fixes the motion in one direction only", "use a larger subset"),
    "OUT_OF_BOUNDS": ("their subsets leave the image or the ROI",
                      "use a smaller subset, or an ROI further inside the image"),
    "DISCONTINUITY": ("they lie on a jump of the field (a crack or an edge)",
                      "keep the crack or the edge outside the ROI"),
    "NAN_INPUT": ("the images hold pixels that are not numbers", "check the image files"),
}


def goes_on(context) -> bool:
    """THE ONE SWITCH of unit T8-NS (D-167a): whether this run belongs to the robust profile, in which a run goes on
    and records what it could not do. It reads `FrameContext.never_stop` (False, the strict profile: exactly the
    behaviour before T8-NS, at every place this unit touches). Every decision of the unit asks this function, through
    the module, and nothing in the unit assumes which profile is the default: that is decided where the context is
    made (`commands._analyse_options.context_from`, `core.frame_context.context_for`)."""
    return bool(getattr(context, "never_stop", False))


class NoPointAccepted(ValueError):
    """FR-020: no point was accepted in any frame. A ValueError with the engine's full text, as before T8-NS; `counts`
    (exit reason name -> points, over all frames), `frames` and `refused_seeds` are its numbers. `outcome` is the
    frame loop's own return value for this run (result, guides, extras), every value NaN and every status the
    point's exit reason, or None when the caller gave none: `commands._analyse_run` writes the run folder from it."""

    rule = "FR-020"

    def __init__(self, message: str, *, counts, frames: int, refused_seeds: int = 0, outcome=None) -> None:
        super().__init__(message)
        self.counts = {str(k): int(v) for k, v in dict(counts).items()}
        self.frames, self.refused_seeds, self.outcome = int(frames), int(refused_seeds), outcome


def status_counts(status) -> dict[str, int]:
    """Exit reason name -> points of a status array (any shape)."""
    codes, n = np.unique(np.asarray(status, dtype=np.int64), return_counts=True)
    return {Status(int(c)).name: int(k) for c, k in zip(codes, n)}


def top_reason(counts) -> tuple[str, int, int] | None:
    """(exit reason, its points, all points) of the most frequent reason that is not CONVERGED. NOT_REACHED is a
    consequence (no seed, or a point lost earlier), so it is the top reason only when no other one exists; ties go
    to the lower status code. None when `counts` holds no failed point."""
    failed = {k: int(v) for k, v in dict(counts).items() if k != Status.CONVERGED.name and int(v) > 0}
    if not failed:
        return None
    primary = {k: v for k, v in failed.items() if k != Status.NOT_REACHED.name} or failed
    name = min(primary, key=lambda k: (-primary[k], int(Status[k])))
    return name, primary[name], int(sum(int(v) for v in dict(counts).values()))


def _cause(exc: BaseException) -> BaseException:
    """The seeding refusal behind "the analysis cannot start" (`_analyse_run.run` chains it), else `exc` itself."""
    cause = exc.__cause__
    return cause if cause is not None and getattr(cause, "rule", None) in ("KR-216", "KR-042") else exc


def seeding_refusal(exc: BaseException) -> bool:
    """Whether `exc` is "the analysis cannot start" for a seeding refusal of frame 1 (KR-216 or KR-042)."""
    return _cause(exc) is not exc


def robust_refused(exc: BaseException) -> bool:
    """Whether `exc` is the robust run's refusal after every run-level fallback (`kdic.robust.run.RobustRefused`, a
    ValueError with its list of `attempts`; this module imports nothing of the robust package)."""
    return isinstance(exc, ValueError) and isinstance(getattr(exc, "attempts", None), list)


def no_field(exc: BaseException) -> bool:
    """Whether `exc` ends a run that started and gave no field: FR-020 (`NoPointAccepted`) or the robust run's
    refusal (`robust_refused`). `k-dic analyse` ends both with its exit code 4 under the robust profile (unit
    T8-DEFAULT, MERGE3R's W3)."""
    return isinstance(exc, NoPointAccepted) or robust_refused(exc)


def _robust_sentence(exc: BaseException) -> str:
    body = str(exc).removeprefix("robust run: ").removeprefix("no frame of the series could be solved, ")
    what, _, advice = body.partition("; check ")
    return (f"No frame of the series could be solved (FR-020): {what}; advice: "
            f"{'check ' + advice if advice else 'check the ROI and the images'}.")


def plain_sentence(exc: BaseException, *, folder=None, record: bool | None = None) -> str:
    """One plain sentence for the end of a run: what happened (the top reason) and one piece of advice. FR-020
    (`NoPointAccepted`), the robust run's refusal after every fallback (`robust_refused`), the seeding refusals of
    frame 1 (KR-216, KR-042), and any other exception as a crash, which names crash.json in `folder` when given.
    A crash's advice names what the user can send (unit T8-TIDY): "that file" where a record is at hand (`record`;
    by default when `folder` names it), else the sentence itself, because no file was named."""
    exc = _cause(exc)
    if robust_refused(exc):
        return _robust_sentence(exc)
    rule = getattr(exc, "rule", None)
    if isinstance(exc, NoPointAccepted):
        top = top_reason(exc.counts)
        frames = f"{exc.frames} frame" + ("" if exc.frames == 1 else "s")
        if top is None:
            return f"No point was measured in any of the {frames} (FR-020); advice: check the ROI and the images."
        name, n, total = top
        what, advice = REASONS.get(name, (f"they ended as {name}", "check the ROI, the subset size and the images"))
        return (f"No point was measured in any of the {frames} (FR-020): for {n} of {total} point solutions "
                f"({name}) {what}; advice: {advice}.")
    if rule == "KR-216":
        frame = getattr(exc, "frame", None)
        where = "" if frame is None else f" at frame {frame}"
        return (f"The analysis did not start (KR-216): the pattern repeats{where}, so the first match could be off "
                "by one period; advice: place a seed on a feature that occurs once (Seeding.positions).")
    if rule == "KR-042":
        return (f"The analysis did not start (KR-042): no starting point (seed) matched at frame "
                f"{getattr(exc, 'frame', 1)}; advice: check the contrast of the pattern and the subset size "
                "(k-dic advise).")
    where = "" if folder is None else f"; the run folder {folder} keeps the record in {CRASH}"
    if isinstance(exc, KeyboardInterrupt):
        return f"The run was interrupted from the keyboard before it ended{where}."
    send = "that file" if (folder is not None if record is None else record) else "this sentence"
    if isinstance(exc, MemoryError):    # unit T9-OCCL-G (review HIGH-2): the likely cause and what the user can do
        return (f"The run stopped on an internal error ({type(exc).__name__}: {exc}): the PC ran out of memory, most "
                "likely because many points were lost under an object in front of the specimen on a large photo"
                f"{where}; advice: run again with a larger step between the points or a smaller region; if it "
                f"stops again, send {send} with the settings to the developer.")
    return (f"The run stopped on an internal error ({type(exc).__name__}: {exc}){where}; advice: send {send} "
            "with the settings to the developer, and run again with a single reference to see which frame fails.")


def os_sentence(exc: OSError, *, folder=None) -> str:
    """One plain sentence for an operating-system error: the path, the reason in the system's words and the error's
    class, and the fix. An error raised with K-DIC's own words ("image not found: ...") keeps them. `folder` names
    the crash.json that records it, when one does. Unit T8-RUNX2's words of `k-dic run`, moved here by unit T9-CRASH
    (G17) so that `k-dic analyse`, `k-dic run`, the facade and the window say an OSError alike: an error of the
    system (a full disk, a path that may not be written), never an internal error."""
    where = "" if folder is None else f"; the run folder {folder} keeps the record in {CRASH}"
    if exc.strerror is None:
        return f"{exc}{where}"
    path = "a file or folder" if exc.filename is None else exc.filename
    return (f"{path} cannot be read or written: {exc.strerror} ({type(exc).__name__}); fix: check that the path "
            f"exists and may be read and written, and that the disk has space{where}")


# ------------------------------------------------------------------ frames the run went on from
class FrameNote(str):
    """A run warning (a sentence of labels.warnings) that also carries its structured item: `item`."""

    item: dict

    def __new__(cls, text: str, item: dict) -> FrameNote:
        note = super().__new__(cls, text)
        note.item = dict(item)
        return note


def frame_note(frame: int, event: str, rule: str, reason: str, text: str) -> FrameNote:
    """The sentence `text` of frame `frame` with its item {frame, event, rule, reason}; event: one of EVENTS."""
    if event not in EVENTS:
        raise ValueError(f"event must be one of {EVENTS}, got {event!r}")
    return FrameNote(text, {"frame": int(frame), "event": event, "rule": rule, "reason": reason})


def frame_events(notes) -> dict:
    """{"frame_events": [...]} of the run's notes for the labels block, frame order; {} when no frame has an event,
    so a run without one keeps exactly its former labels block."""
    items = [dict(n.item) for n in notes if isinstance(n, FrameNote)]
    return {"frame_events": sorted(items, key=lambda i: i["frame"])} if items else {}


# ------------------------------------------------------------------ refusal.json
def refusal_doc(exc: BaseException, *, status=None, release: dict | None = None) -> dict:
    """refusal.json (kdic-run-refusal/1) of a run that ended in the named refusal `exc`: FR-020 (`NoPointAccepted`;
    status: the result's (F, P) status array, for the counts per frame) or a frame-1 seeding refusal (KR-216, KR-042;
    no frame was solved, so "frames" is empty). "detail" is the engine's own full text."""
    cause = _cause(exc)
    rule = getattr(cause, "rule", None)
    doc = {"schema": REFUSAL_SCHEMA, "state": "refused", "rule": rule, "sentence": plain_sentence(exc),
           "detail": str(exc), "frame": getattr(cause, "frame", None), "frames": [], "top_reason": None,
           "advice": None, "release": release}
    for name in ("cause", "fix", "next_step"):               # the structured seeding refusals carry them
        if isinstance(getattr(cause, name, None), str):
            doc[name] = getattr(cause, name)
    if isinstance(cause, NoPointAccepted):
        top = top_reason(cause.counts)
        if top is not None:
            name, n, total = top
            what, advice = REASONS.get(name, (f"they ended as {name}", None))
            doc.update(top_reason={"status": name, "points": n, "of": total, "meaning": what}, advice=advice)
        doc["status_counts"] = dict(sorted(cause.counts.items()))
        if status is not None:
            doc["frames"] = [{"frame": f, "accepted": int(np.count_nonzero(row == Status.CONVERGED)),
                              "status": status_counts(row)} for f, row in enumerate(np.asarray(status), 1)]
    return doc


# ------------------------------------------------------------------ crash.json
class Stage:
    """The caller's progress callable (or None), remembering the last step it was given: `frame`, `n_frames`,
    `stage`. Every step is passed on unchanged; an exception of the caller's callable passes through."""

    def __init__(self, progress=None) -> None:
        self._progress = progress
        self.frame: int | None = None
        self.n_frames: int | None = None
        self.stage: str | None = None

    def __call__(self, step) -> None:
        self.frame, self.n_frames, self.stage = int(step.frame), int(step.n_frames), str(step.stage)
        if self._progress is not None:
            self._progress(step)


def settings_summary(settings) -> dict:
    """The few settings that tell one run from another, for crash.json (settings.json holds them all)."""
    doc = settings.to_dict()
    qoi = doc.get("qoi") or {}
    return {"settings_id": settings.settings_id, "subset": doc.get("subset"), "points": doc.get("points"),
            "shape_function": doc.get("shape_function"), "interpolant": doc.get("interpolant"),
            "reference": doc.get("reference"), "strain_method": qoi.get("strain_method")}


def crash_doc(exc: BaseException, *, phase: str, stage: Stage | None, settings, t0: float | None = None,
              release: dict | None = None) -> dict:
    """crash.json (kdic-run-crash/1): the exception `exc` that ended the run after its folder existed. phase: one of
    PHASES; stage: the run's `Stage` (the last progress step before the exception); t0: `time.perf_counter()` at the
    run's start."""
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
    lines = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip().splitlines()
    return {"schema": CRASH_SCHEMA, "state": "crashed", "phase": phase,
            "stage": None if stage is None else stage.stage, "frame": None if stage is None else stage.frame,
            "n_frames": None if stage is None else stage.n_frames,
            "exception": {"type": type(exc).__name__, "message": str(exc), "traceback": lines[-TRACEBACK_LINES:]},
            "sentence": plain_sentence(exc, record=True), "settings": settings_summary(settings),   # this record
            "elapsed_s": None if t0 is None else time.perf_counter() - t0, "release": release}


def write_crash(store, exc: BaseException, *, phase: str, stage: Stage | None, settings, t0: float | None = None,
                release=None) -> bool:
    """Write crash.json into the run folder of `store` (an `io.runstore.RunStore` with its index); release: the
    release identity, or a callable giving it. Returns False, and writes nothing, when the folder is complete or
    already has one, or when the record itself cannot be made or written (a full or removed disk, say): the run's
    own exception is the one the caller raises again, never this record's, so that failure is not raised."""
    try:
        root = Path(store.root)
        if not root.is_dir() or (root / "manifest.json").exists() or (root / CRASH).exists():
            return False
        store.write_json(CRASH, crash_doc(exc, phase=phase, stage=stage, settings=settings, t0=t0,
                                          release=release() if callable(release) else release))
    except Exception:  # noqa: BLE001  (the record must never replace the run's own exception)
        return False
    return True


def _noted(exc: BaseException, words: str) -> str | None:
    for note in getattr(exc, "__notes__", ()):
        if isinstance(note, str) and note.startswith(words + " "):
            return note[len(words) + 1:]
    return None


def recorded_crash(exc: BaseException) -> str | None:
    """The path of the crash.json that records `exc` (the note `commands._analyse_run` adds to it), else None."""
    return _noted(exc, CRASH_NOTE)


def recorded_refusal(exc: BaseException) -> str | None:
    """The path of the refusal.json of the complete run folder written for the FR-020 error `exc` (the note
    `commands._analyse_run` adds to it under the robust profile), else None."""
    return _noted(exc, REFUSAL_NOTE)


# ------------------------------------------------------------------ how a run folder ended
def outcome(folder) -> str:
    """One of OUTCOMES: "complete" (manifest.json: every file listed; an FR-020 run is complete and also holds
    refusal.json), "cancelled" (cancelled.json), "crashed" (crash.json; also when an FR-020 run crashed while its
    files were written, after refusal.json), "refused" (refusal.json without a manifest: a run refused at frame 1,
    no result), else "incomplete" (no closing record: a power cut or a killed process)."""
    p = Path(folder)
    if not p.is_dir():
        raise FileNotFoundError(f"no run folder at {p}")
    for name, state in (("manifest.json", "complete"), ("cancelled.json", "cancelled"), (CRASH, "crashed"),
                        (REFUSAL, "refused")):
        if (p / name).is_file():
            return state
    return "incomplete"
