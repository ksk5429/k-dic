"""Camera drop-outs (X5-DROP, D-167f): a camera that stops answering in the middle of a series no longer ends the run.

On 11 Nov 2026 the a7 II dropped off USB twice (power save, battery or cable) and the run refused. Now:
- before a series, the check reads what the body reports of its power and says it in one line (``preflight``): the
  battery level, or that it is not readable, with the camera's own reminders (for the a7 II: Power Save Start Time, and
  that the body does not charge over USB while it is on);
- during a series, when the camera stops answering, the photo under way is recorded as missed with its reason, the
  run tells the operator what to check, tries to connect again every ``RETRY_S`` seconds for the plan's
  ``camera_reconnect_wait_s`` (120 s when the plan does not say; 0: do not wait) and goes on with the next photo.
  Every photo already saved is kept. A timed plan keeps its time grid: a photo whose planned time passed while the
  camera was away is recorded as missed too, never taken late and never renumbered;
- when the camera does not come back, the run ends as a lost device ends it: the record is incomplete, with every
  file written so far and its checksum list.

A camera can be waited for when it can open its link again: it has ``reopen`` (not None) and ``reconnect()``, which
must come back to the same body (``sony/relink.py`` for the a7 II). Any other camera, and a plan with a wait of 0,
runs exactly as before this unit, and its record is written exactly as before. A DAQ that stops answering still ends
the run.

What a run that can wait adds to its record: frame_times.csv ``COLUMNS`` after the others, with one row per missed
photo (no file name and no time; ``photo_note`` says why); run_end.json ``camera_dropouts`` (each gap) and, per
missed photo, an image row of status "lost" with the reason; manifest.json ``camera_dropouts`` (the rule and where
the gaps are listed: the start manifest is written before the first photo) and ``camera_power``; README lines; the
journal entries ``camera_power``, ``camera_dropout``, ``photo_missed``, ``camera_back`` and ``camera_not_back``.
"""
from __future__ import annotations

from typing import Any, Callable

from . import clock as ck
from . import recordtexts as texts
from .devices import DeviceLost
from .record import csv_line
from .refusal import Refusal

DEFAULT_WAIT_S = 120.0  # the wait of a plan that states none (the author's brief, 11 Nov 2026)
RETRY_S = 2.0  # [prop] seconds between two tries to connect again
SAY_EVERY = 5  # a "still waiting" line every this many tries
COLUMNS = ("photo_status", "photo_note")
SAVED, MISSED = "saved", "missed"
EVENTS = ("camera_dropout", "camera_waiting", "camera_back")  # each carries ``text``, a sentence for the operator
BACK, NOT_BACK, WAITING = "back", "not back", "the run ended while it waited"
DROPPED = "missed: the camera dropped out at this photo (camera drop-out {n}): {cause}"
PASSED = "missed: its planned time passed while the camera was away (camera drop-out {n})"
AFTER = "first photo after camera drop-out {n} (the camera was away {away:.1f} s; {frames} missed)"
GENERIC_CHECK = "the camera is switched on, has power, and its cable is seated at both ends"
LISTED_IN = "run_end.json (camera_dropouts), frame_times.csv (photo_status, photo_note), journal.jsonl and README.md"
RULE = ("a camera that stops answering during the series is waited for and connected again (the same body); the "
        "photo under way and, in a timed series, every photo whose planned time passes meanwhile are recorded as "
        "missed, never taken late and never renumbered; the photos already saved are kept; a camera that does not "
        "come back within the wait ends the run, and the record is then incomplete with what it holds")
KEPT = ("Every photo saved before and after a drop-out is kept; a timed series keeps its time grid (no photo is "
        "moved to a missed time).")


def _frames(frames: list[int]) -> str:
    return f"frame {frames[0]}" if len(frames) == 1 else "frames " + ", ".join(str(f) for f in frames)


def _words(exc: BaseException) -> str:
    cause = exc.__cause__ if isinstance(exc, ck.BracketedError) and exc.__cause__ else exc
    return f"{cause.rule_id}: {cause.cause}" if isinstance(cause, Refusal) else f"{type(cause).__name__}: {cause}"


class Dropouts:
    """The camera's power line and drop-outs of one run (``run.Acquisition.dropouts``)."""

    def __init__(self, plan: Any) -> None:
        wait = plan.camera_reconnect_wait_s
        self.wait_s = DEFAULT_WAIT_S if wait is None else float(wait)
        self.gaps: list[dict] = []
        self.power: dict | None = None  # the pre-flight reading, None for a camera that reports no power
        self._skip: set[int] = set()  # frames already recorded as missed (their planned time passed)
        self._fault: BaseException | None = None  # the last failure of a camera call inside take_image
        self._fresh: dict | None = None  # the gap whose first photo afterwards is still to come

    def on(self, camera: Any) -> bool:
        """Whether this run waits for its camera: the plan's wait is above 0 and the camera can open its link again."""
        return self.wait_s > 0 and getattr(camera, "reopen", None) is not None and hasattr(camera, "reconnect")

    def columns(self, camera: Any) -> list[str]:
        return list(COLUMNS) if self.on(camera) else []

    # ---- before the series ---------------------------------------------------------------------------------------
    def preflight(self, acq: Any, cost: Any) -> list[str]:
        """The camera's power at the check: R-POWER as before (ruling 115 (b)(1)), then the line for the operator,
        returned as one of the check's warnings ([] for a camera that reports no power) and kept for the record."""
        cam = acq.camera
        if hasattr(cam, "power_check"):
            cam.power_check()
        if not hasattr(cam, "battery_pct"):
            return []
        notes, pct, low = getattr(cam, "operator_notes", {}), cam.battery_pct, False
        if pct is None:
            said = (f"the {cam.identity.model} did not report its battery level over the cable (not readable): read "
                    "it on the body's screen")
        else:
            said = f"the {cam.identity.model} reports its battery at {pct} %"
            drain, floor = notes.get("drain_pct_per_hour"), notes.get("battery_floor_pct", 0)
            need = drain[1] * cost.duration_s / 3600 if drain else 0.0
            low = bool(drain) and pct - need < floor
            if low:
                said += (f", LOW for this plan: its planned {cost.duration_s:.0f} s use about {need:.0f} % at the "
                         f"bench rate, and a run stops below {floor} %")
        after = (f"if the camera stops answering during the series, the run waits up to {self.wait_s:g} s for it "
                 "and keeps every photo already saved" if self.on(cam) else
                 "if the camera stops answering during the series, the run ends there and the record stays "
                 "incomplete with the photos saved")
        text = "; ".join(part for part in (said, notes.get("power"), after) if part)
        self.power = {"battery_pct": pct, "readable": pct is not None, "low": low, "text": text}
        acq.journal.add("camera_power", **self.power)
        return [f"camera power: {text}"]

    def manifest(self, doc: dict, camera: Any) -> dict:
        """The start manifest with what is known before the first photo: the power reading and the drop-out rule."""
        if self.power is not None:
            doc["camera_power"] = dict(self.power)
        if self.on(camera):
            doc["camera_dropouts"] = {"wait_s": self.wait_s, "rule": RULE, "listed_in": LISTED_IN}
        return doc

    # ---- during the series ---------------------------------------------------------------------------------------
    def camera_call(self, fn: Callable[..., Any], *args: Any) -> Any:
        """A call of the camera inside ``take_image`` (the settings read-back, the capture). Its failure is
        remembered as the camera's own, so a DAQ lost at the tie marker between the two is never waited for as a
        camera."""
        try:
            return fn(*args)
        except BaseException as exc:
            self._fault = exc
            raise

    def take(self, take_image: Callable[[Any, int, dict], None], acq: Any, frame: int, step: dict) -> None:
        """One photo of the programme through ``take_image``. A camera lost at it starts a gap: the photo is recorded
        as missed and the run waits for the camera (``_wait``). Anything else goes on as it did."""
        if not self.on(acq.camera):
            take_image(acq, frame, step)
            return
        if frame in self._skip:  # already recorded as missed: its planned time passed while the camera was away
            return
        before, self._fault = len(acq.images), None
        try:
            take_image(acq, frame, step)
            return
        except (DeviceLost, ck.BracketedError) as exc:
            cause = exc.__cause__ if isinstance(exc, ck.BracketedError) else exc
            row = acq.images[-1] if len(acq.images) > before else None
            fault = self._fault  # the camera's own failure: the error raised, or the cause take_image raised from it
            camera_lost = isinstance(cause, DeviceLost) and fault is not None and cause in (fault, fault.__cause__)
            if not camera_lost or (acq.session is not None and acq.session.error is not None):
                raise  # not the camera, not a lost device, or the DAQ is lost as well: the run ends as before
        self._lost(acq, frame, step, cause, row)

    def _miss(self, acq: Any, frame: int, step: dict, note: str, gap: dict, row: dict | None = None) -> None:
        """Record a photo that was not taken: its image row (status "lost"), its frame_times row and the journal."""
        if row is None:
            row = {"frame_index": frame, "file_name": None, "camera_file_name": None, "sha256": None,
                   "sidecar_sha256": None, "transferred": False, "durable": False, "status": "lost", "reason": None,
                   **step}
            acq.images.append(row)
        row.update(reason=note, missed={"gap": gap["gap"]})
        gap["missed_frames"].append(frame)
        cells = [frame, "", "", step["step_index"], step["step_label"], step["image_in_hold"], ck.CLOCK_HOST,
                 "", "", "", "", "", "", "", "not provided", texts.daq_time_reason(acq.plan, acq.report.tie_outputs)]
        acq.frames.write(csv_line(cells + acq.timed.missed(step, note) + [MISSED, note]))
        acq.frames.flush(durable=True)
        acq.journal.add("photo_missed", frame_index=frame, gap=gap["gap"], note=note, **step)
        acq.journal.checkpoint()

    def _lost(self, acq: Any, frame: int, step: dict, cause: BaseException, row: dict | None) -> None:
        n = len(self.gaps) + 1
        gap = {"gap": n, "frame_index": frame, "cause": str(cause), "lost_host_ns": acq.clock.now_ns(),
               "lost_utc_ns": acq.clock.utc_ns(), "wait_s": self.wait_s, "tries": 0, "outcome": WAITING,
               "missed_frames": []}
        self.gaps.append(gap)
        self._miss(acq, frame, step, DROPPED.format(n=n, cause=cause), gap, row)
        check = getattr(acq.camera, "operator_notes", {}).get("dropout", GENERIC_CHECK)
        acq.journal.add("camera_dropout", gap=n, frame_index=frame, cause=str(cause), wait_s=self.wait_s)
        acq.emit("camera_dropout", gap=n, frame_index=frame, wait_s=self.wait_s,
                 text=f"CAMERA DROP-OUT at frame {frame}: {cause}. The run goes on: it waits up to {self.wait_s:g} s "
                      f"for the camera and tries to connect again every {RETRY_S:g} s; every photo already saved is "
                      f"kept. Check now: {check}. Do not close K-DIC.")
        self._wait(acq, gap, frame, step, cause)

    def _wait(self, acq: Any, gap: dict, frame: int, step: dict, cause: BaseException) -> None:
        """Try to connect again until the camera is back or the wait is over. The operator's Stop and a lost DAQ are
        seen between two tries (``acq._alive``) and end the run as they always do."""
        clock, deadline = acq.clock, gap["lost_host_ns"] + round(self.wait_s * 1e9)
        while True:
            gap["tries"] += 1
            try:
                acq.camera.reconnect()
                break
            except (Refusal, DeviceLost, ck.BracketedError, OSError) as exc:
                if isinstance(exc, ck.BracketedError) and not isinstance(exc.__cause__, Exception):
                    raise  # Ctrl+C inside a device call is an interrupt, never a failed try (AS-14)
                last = _words(exc)
            now = clock.now_ns()
            if now >= deadline:
                gap.update(outcome=NOT_BACK, last_answer=last, gave_up_host_ns=now)
                acq.journal.add("camera_not_back", gap=gap["gap"], tries=gap["tries"], last_answer=last)
                raise DeviceLost(f"{cause}; the camera did not come back within {self.wait_s:g} s ({gap['tries']} "
                                 f"tries; the last answer: {last})")
            if gap["tries"] % SAY_EVERY == 0:
                acq.emit("camera_waiting", gap=gap["gap"],
                         text=f"still waiting for the camera: {(now - gap['lost_host_ns']) / 1e9:.0f} s of "
                              f"{self.wait_s:g} s; the last answer: {last}")
            clock.wait(acq._stop, min(RETRY_S, (deadline - now) / 1e9))
            acq._alive()
        back = clock.now_ns()
        gap.update(outcome=BACK, back_host_ns=back, away_ns=back - gap["lost_host_ns"])
        self._passed(acq, gap, frame, step, back)
        self._fresh = gap
        missed = gap["missed_frames"]
        acq.journal.add("camera_back", gap=gap["gap"], tries=gap["tries"], away_ns=gap["away_ns"],
                        missed_frames=list(missed))
        acq.journal.checkpoint()
        left = "the series goes on with frame " + str(missed[-1] + 1) if missed[-1] + 1 < acq.plan.programme.n_images \
            else "no photo of the plan is left"
        acq.emit("camera_back", gap=gap["gap"], missed_frames=list(missed),
                 text=f"the camera is back after {gap['away_ns'] / 1e9:.1f} s ({gap['tries']} tries); "
                      f"{_frames(missed)} {'was' if len(missed) == 1 else 'were'} missed; {left}")

    def _passed(self, acq: Any, gap: dict, frame: int, step: dict, back: int) -> None:
        """A timed series keeps its grid: every later photo of the timed step whose planned time is already past
        when the camera is back is recorded as missed now, and its turn in the programme is skipped."""
        t = acq.timed
        if step["step_index"] != t.index or t.mark is None:
            return
        first = step["image_in_hold"] + 1
        for k in range(first, acq.plan.programme.steps[t.index].n_images):
            if t.mark["t_host_ns"] + k * t.every_ns >= back:
                break
            self._miss(acq, frame + k - first + 1, dict(step, image_in_hold=k), PASSED.format(n=gap["gap"]), gap)
            self._skip.add(frame + k - first + 1)

    def after_gap(self, acq: Any, side: dict, row: dict) -> list:
        """The frame_times cells of a saved photo ([] in a run that does not wait); the first photo after a gap
        says so in its note ``side`` and its run_end ``row`` too."""
        if not self.on(acq.camera):
            return []
        gap, self._fresh = self._fresh, None
        if gap is None:
            return [SAVED, ""]
        block = {"gap": gap["gap"], "away_ns": gap["away_ns"], "missed_frames": list(gap["missed_frames"])}
        side["after_camera_dropout"] = row["after_camera_dropout"] = block
        gap["resumed_frame"] = row["frame_index"]
        return [SAVED, AFTER.format(n=gap["gap"], away=gap["away_ns"] / 1e9, frames=_frames(gap["missed_frames"]))]

    # ---- the record ----------------------------------------------------------------------------------------------
    @staticmethod
    def step_counts(planned: int, saved: int) -> dict:
        """What a completed step's entry adds when a drop-out cost it photos (nothing for a step with all saved)."""
        return {} if saved >= planned else {"n_images_saved": saved, "n_images_missed": planned - saved}

    def missed_in(self, images: list[dict], step_index: int) -> int:
        return sum(1 for r in images if r["step_index"] == step_index and "missed" in r)

    def summary(self, camera: Any) -> dict | None:
        """The ``camera_dropouts`` block of run_end.json (None in a run that does not wait for its camera)."""
        if not self.on(camera):
            return None
        return {"wait_s": self.wait_s, "retry_s": RETRY_S, "gaps": [dict(g) for g in self.gaps],
                "photos_missed": sum(len(g["missed_frames"]) for g in self.gaps), "rule": RULE}

    def run_end(self, camera: Any) -> dict:
        summary = self.summary(camera)
        return {} if summary is None else {"camera_dropouts": summary}

    def ended(self) -> dict:
        """What the run's last event adds when photos were missed (the command line says it)."""
        missed = sum(len(g["missed_frames"]) for g in self.gaps)
        return {"photos_missed": missed, "camera_dropouts": len(self.gaps)} if missed else {}

    def _gap_text(self, g: dict, n_saved: int) -> str:
        missed = g["missed_frames"]
        head = f"Drop-out {g['gap']}: the camera stopped answering at frame {g['frame_index']} ({g['cause']})"
        not_taken = f"{_frames(missed)} {'was' if len(missed) == 1 else 'were'} not taken"
        if g["outcome"] == BACK:
            return (f"{head} and was back after {g['away_ns'] / 1e9:.1f} s ({g['tries']} tries); {not_taken} "
                    f"(missed) and {'is a row' if len(missed) == 1 else 'are rows'} of frame_times.csv with the "
                    "reason.")
        if g["outcome"] == NOT_BACK:
            return (f"{head} and did not come back within {g['wait_s']:g} s ({g['tries']} tries; the last answer: "
                    f"{g['last_answer']}); {not_taken}, and the {n_saved} photos saved before it are kept.")
        return f"{head}; the run ended while it waited for the camera ({g['tries']} tries); {not_taken}."

    def readme_lines(self, camera: Any, n_saved: int) -> list[str]:
        lines = [] if self.power is None else [f"- Camera power before the series: {self.power['text']}"]
        if not self.on(camera):
            return lines
        if not self.gaps:
            return lines + [f"- Camera drop-outs: none (the run waits up to {self.wait_s:g} s for a camera that "
                            "stops answering)"]
        return lines + [f"- Camera drop-outs: {len(self.gaps)}. "
                        + " ".join(self._gap_text(g, n_saved) for g in self.gaps) + f" {KEPT}"]
