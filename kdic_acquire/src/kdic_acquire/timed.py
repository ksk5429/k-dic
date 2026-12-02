"""The run side of a timed (continuous) programme (X4-CONT, D-167f; the plan's rules are in ``timedplan``).

N reference photos at rest; then the run waits for the operator's go (Enter on the command line), given at the same
moment as the testing machine's Start. That go is the start mark: the journal's ``operator_continue`` entry, whose
own host time is THE mark (one time in the record; the engine's loads reader takes the same entry). Photo k of the
timed step is then due at mark + k x every_s, on a grid fixed to the mark, so the cadence does not drift with the
camera's cycle. A photo whose planned time has passed because the camera was still busy is taken at once and marked
late; no photo is skipped and no time is invented. K-DIC never drives the testing machine: the operator runs it by
hand, and the machine's speed is the operator's statement in the plan.

What a timed run adds to its record (a run without a timed step is written exactly as before):
- frame_times.csv: the columns ``COLUMNS`` after the others (empty for the photos at rest, with the reason);
- each image note: ``timed`` (the mark, the planned time, the capture call's bracket since the mark, late or not);
- run_end.json: ``timed`` (the mark, the late photos, the stated speed and the stroke per photo derived from it);
- README: the series, the mark, the late photos, the speed as the operator's statement, the stroke as derived.
The start prompt shows the stated speed, so the operator checks it against the machine before the go.
"""
from __future__ import annotations

import datetime as dt
import json
from typing import Any

from . import timedplan
from .plan import CameraSettings, Programme, RunPlan
from .refusal import refuse

COLUMNS = ("start_mark_host_ns", "timed_photo", "planned_since_mark_ns", "started_since_mark_ns",
           "capture_since_mark_lo_ns", "capture_since_mark_hi_ns", "since_mark_note")
AT_REST_REASON = "taken at rest, before the operator's start mark"
AT_REST = f"not provided: {AT_REST_REASON}"
ON_TIME = "on time"
LATE = "late: the camera was still busy at the planned time, so the photo was taken at once"
TIME_RULE = ("each time since the mark is a host_mono (QPC) time in integer ns minus the start mark; the capture "
             "call (release to file received) is given as a bracket, never a mid-point: the exposure lies inside it")
MARK_WHAT = ("the operator's go, given together with the testing machine's Start; the machine's own start is not "
             "recorded, so the two differ by the operator's reaction time")
NOT_REACHED = "not reached: the run ended before the operator's go"
SPEED_BASIS = ("the operator's statement in the plan, shown at the start prompt; not measured, not set and not "
               "checked by K-DIC")
STROKE_BASIS = "derived from the operator's stated speed and the planned interval; not a measurement"
NO_SPEED = "not stated in the plan (K-DIC does not read or drive the testing machine)"
NO_SPEED_WARNING = ("the plan states no machine speed (machine_speed_mm_per_min): the record will hold no stroke at each "
                    "photo, and none can be added to a sealed record; a rehearsal needs none, otherwise stop and add "
                    "the speed set on the testing machine to the plan")  # ACQ-FIX2 2 (W1): warned, not refused
CLOSE_FACTOR = 1.25  # [prop] an interval under this many cycles gets the "close to the camera's cycle" warning
LATE_LISTED = 5  # the README names this many late photos; run_end.json lists them all
_LAST_NS = 2_000_000  # the float wait may end a little early: the rest, at most this, is slept on the clock itself


def _span(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest} s" if minutes else f"{rest} s"


def utc_text(utc_ns: int) -> str:
    """A host_utc time in words, to the millisecond (for dating only; ordering uses host_mono)."""
    seconds, ns = divmod(int(utc_ns), 10**9)
    return f"{dt.datetime.fromtimestamp(seconds, dt.timezone.utc):%Y-%m-%dT%H:%M:%S}.{ns // 10**6:03d}Z"


class TimedSeries:
    """The timed step of one run: its start mark, each photo's planned time and what the record says of it. Inert
    (``step`` None) for a plan without a timed step."""

    def __init__(self, plan: RunPlan) -> None:
        steps = plan.programme.steps
        self.index = next((i for i, s in enumerate(steps) if s.every_s is not None), None)
        self.step = None if self.index is None else steps[self.index]
        self.every_ns = 0 if self.step is None else round(self.step.every_s * 1e9)
        self.n_reference = sum(s.n_images for s in steps[:self.index or 0])
        self.speed = plan.machine_speed_mm_per_min
        self.mark: dict | None = None  # the journal's operator_continue entry of the timed step
        self._late = False  # the photo about to be taken found its planned time already passed

    # ---- before the run ----------------------------------------------------------------------------------------
    def check_interval(self, cycle_s: float, basis: str, model: str) -> tuple[str, ...]:
        """Refuse (R-CAP) an interval shorter than the camera's cycle for one photo; warn when it is close to it."""
        if self.step is None:
            return ()
        every = self.step.every_s
        if every < cycle_s:
            raise refuse("R-CAP", f"the plan asks for one photo every {every:g} s, but the {model} needs about "
                                  f"{cycle_s:g} s for one photo ({basis}), so it cannot keep that interval",
                         {"every_s": every, "cycle_s": cycle_s, "cycle_basis": basis},
                         fix=f"Plan every_s of {cycle_s:g} s or longer; a longer interval leaves the camera time to "
                             "hand over and save each file.",
                         next_step="Edit every_s in the plan, then check again.")
        if every < CLOSE_FACTOR * cycle_s:
            return (f"the interval of {every:g} s is close to the camera's cycle of about {cycle_s:g} s ({basis}); a "
                    "photo whose planned time has passed is taken at once and marked late, and its real time is "
                    "recorded",)
        return ()

    def speed_warnings(self) -> tuple[str, ...]:
        """A timed plan without a machine speed runs (a rehearsal needs none), warned with what its record misses."""
        return (NO_SPEED_WARNING,) if self.step is not None and self.speed is None else ()

    def columns(self) -> list[str]:
        return [] if self.step is None else list(COLUMNS)

    # ---- the start mark ----------------------------------------------------------------------------------------
    def prompt(self, index: int, step: Any) -> str | None:
        """The operator prompt of the timed step (None for any other step: the run's own text)."""
        if index != self.index:
            return None
        last = _span((step.n_images - 1) * step.every_s)
        stated = ("The plan states no machine speed. The record will then hold no stroke at each photo: stop this run "
                  "and add machine_speed_mm_per_min to the plan if you want it.") if self.speed is None else (
            f"The plan states a machine speed of {self.speed:g} mm/min: check it on the machine before the go, and "
            "stop this run if it differs.")
        return (f"Timed series '{step.label}': give the go (Enter here; Continue in the window) at the same moment "
                f"as you press the testing machine's Start. The go is the start mark; then {step.n_images} photos, "
                f"one every {step.every_s:g} s, follow (the last one {last} after the mark). {stated} K-DIC does not "
                "drive the machine.")

    def operator_continue(self, acq: Any, index: int) -> None:
        """The operator's go, written to the journal. For the timed step that entry is the start mark, made safe on
        disk at once and announced (event ``start_mark``)."""
        if index != self.index:
            acq.journal.add("operator_continue", step_index=index)
            return
        self.mark = acq.journal.add("operator_continue", step_index=index, mark="start of the timed series")
        acq.journal.checkpoint()
        acq.emit("start_mark", step_index=index, label=self.step.label, host_mono_ns=self.mark["t_host_ns"],
                 utc_ns=self.mark["utc_ns"],
                 text=f"start mark set at {utc_text(self.mark['utc_ns'])}; {self.step.n_images} photos follow, one "
                      f"every {self.step.every_s:g} s")

    # ---- the pace ----------------------------------------------------------------------------------------------
    def paced(self, index: int, step: Any, j: int) -> bool:
        """Whether image ``j`` of the step waits first: for its planned time (timed step), or the step's gap."""
        return index == self.index or bool(j > 0 and step.interval_s)

    def wait(self, acq: Any, index: int, step: Any, j: int) -> bool:
        """Wait before image ``j`` of the step; True when the operator's Stop came first. The timed step waits for
        mark + j x every_s; a time already passed means no wait and a late photo (never the first one)."""
        if index != self.index:
            return acq.clock.wait(acq._stop, step.interval_s)
        due = self.mark["t_host_ns"] + j * self.every_ns
        left = due - acq.clock.now_ns()
        self._late = j > 0 and left < 0
        if left > 0 and acq.clock.wait(acq._stop, left / 1e9):
            return True
        left = due - acq.clock.now_ns()
        if left > 0:
            acq.clock.sleep_ns(min(left, _LAST_NS))
        return False

    # ---- the record --------------------------------------------------------------------------------------------
    def note(self, step: dict, rb: Any, cb: Any, side: dict, row: dict) -> list:
        """One image of a timed run: ``timed`` into its note ``side`` and, for a photo after the mark, into its
        run_end ``row``; returns its frame_times cells. ``rb`` and ``cb`` are the read-back's and the capture call's
        brackets. Nothing, and no cell, in a run without a timed step."""
        if self.step is None:
            return []
        if step["step_index"] != self.index or self.mark is None:
            side["timed"] = {"since_mark": "not provided", "reason": AT_REST_REASON}
            return [""] * (len(COLUMNS) - 1) + [AT_REST]
        mark, k = self.mark["t_host_ns"], step["image_in_hold"]
        block = {"start_mark_host_ns": mark, "photo": k, "every_s": self.step.every_s,
                 "planned_since_mark_ns": k * self.every_ns, "started_since_mark_ns": rb.lo - mark,
                 "capture_since_mark_ns": {"lo": cb.lo - mark, "hi": cb.hi - mark}, "late": self._late,
                 "note": LATE if self._late else ON_TIME}
        side["timed"], row["timed"] = dict(block, rule=TIME_RULE), block
        return [mark, k, block["planned_since_mark_ns"], block["started_since_mark_ns"], cb.lo - mark, cb.hi - mark,
                block["note"]]

    def missed(self, step: dict, note: str) -> list:
        """X5-DROP: the frame_times cells of a photo that was not taken (a camera drop-out). A timed photo keeps
        its planned time on the grid, no other time is given, and ``note`` says why (for a photo at rest too). No
        cell in a run without a timed step."""
        if self.step is None:
            return []
        if step["step_index"] != self.index or self.mark is None:
            return [""] * (len(COLUMNS) - 1) + [note]
        k = step["image_in_hold"]
        return [self.mark["t_host_ns"], k, k * self.every_ns, "", "", "", note]

    def summary(self, images: list[dict]) -> dict | None:
        """The ``timed`` block of run_end.json (None in a run without a timed step)."""
        if self.step is None:
            return None
        mine = [r["timed"] | {"frame_index": r["frame_index"]} for r in images
                if r["status"] == "saved" and "timed" in r]
        late = [{"frame_index": t["frame_index"], "photo": t["photo"],
                 "started_after_planned_ns": t["started_since_mark_ns"] - t["planned_since_mark_ns"]}
                for t in mine if t["late"]]
        mark = NOT_REACHED if self.mark is None else {
            "host_mono_ns": self.mark["t_host_ns"], "utc_ns": self.mark["utc_ns"], "journal_seq": self.mark["seq"],
            "what": MARK_WHAT}
        speed, stroke = NO_SPEED, f"not provided: {NO_SPEED}"
        if self.speed is not None:
            speed = {"mm_per_min": self.speed, "basis": SPEED_BASIS}
            stroke = {"mm": timedplan.stroke_per_photo_mm(self.speed, self.step.every_s), "basis": STROKE_BASIS}
        return {"step_index": self.index, "every_s": self.step.every_s, "photos_planned": self.step.n_images,
                "photos_saved": len(mine), "start_mark": mark, "late_photos": late, "machine_speed": speed,
                "stroke_per_photo": stroke, "rule": TIME_RULE}

    def run_end(self, images: list[dict]) -> dict:
        summary = self.summary(images)
        return {} if summary is None else {"timed": summary}


def check_interval(plan: RunPlan, cycle_s: float, basis: str, model: str) -> tuple[str, ...]:
    return TimedSeries(plan).check_interval(cycle_s, basis, model)


def interval_floor(camera: Any, plan: RunPlan) -> tuple[float, str]:
    """ACQ-FIX 3 (X4 Q1): the shortest interval of a timed photo, (s, basis): the camera's own floor at the planned
    shutter where it states one (the a7 II: its cycle there plus the exposure check of each file), else its cycle.
    A plan without a timed step has no such photo: its cycle, and the planned shutter is not read (ACQ-FIX2 1)."""
    floor = getattr(camera, "interval_floor_s", None)
    if floor is None or TimedSeries(plan).step is None:
        return camera.cycle_s()
    return floor(plan.camera_settings.shutter_s)


def template_json(plan: RunPlan) -> str:
    """The timed template as printed: a speed not typed is printed empty with its one-line hint next to it, for the
    operator to fill (ACQ-FIX2 2, W1); the plan reader drops the hint."""
    d = plan.to_dict()
    if plan.machine_speed_mm_per_min is None:
        d.update({"machine_speed_mm_per_min": None, timedplan.SPEED_HINT_KEY: timedplan.SPEED_HINT})
    return json.dumps(d, indent=2, sort_keys=True, ensure_ascii=False)


def _late_text(saved: int, late: list[dict]) -> str:
    if not late:
        return f"none of {saved}"
    named = ", ".join(f"photo {p['photo']}, {p['started_after_planned_ns'] / 1e9:g} s after its planned time"
                      for p in late[:LATE_LISTED])
    more = f"; {len(late) - LATE_LISTED} more are listed in run_end.json" if len(late) > LATE_LISTED else ""
    return f"{len(late)} of {saved} ({named}{more})"


def readme_lines(plan: RunPlan, summary: dict | None = None) -> list[str]:
    """The README lines of a timed run ([] for any other plan). ``summary`` is the run's ``TimedSeries.summary``;
    without it (a record recovered after a kill) the lines say what the plan says and where the mark is kept."""
    series = TimedSeries(plan)
    if series.step is None:
        return []
    step, every = series.step, series.step.every_s
    planned = f"; planned for {step.duration_s:g} s" if step.duration_s is not None else ""
    lines = [f"- Timed series: {series.n_reference} photos at rest, then the operator's go as the start mark (given "
             "together with the testing machine's Start; the operator runs the machine by hand, K-DIC never drives "
             f"it), then {step.n_images} photos, one every {every:g} s counted from the mark (planned at 0 to "
             f"{(step.n_images - 1) * every:g} s{planned})"]
    if summary is None:
        lines.append("- Start mark: kept in journal.jsonl (the entry operator_continue), if the run reached it")
    elif isinstance(summary["start_mark"], str):
        lines.append(f"- Start mark: {summary['start_mark']}")
    else:
        mark = summary["start_mark"]
        lines.append(f"- Start mark: {utc_text(mark['utc_ns'])} (UTC, this PC's clock), host_mono "
                     f"{mark['host_mono_ns']} ns; {MARK_WHAT}; frame_times.csv gives each photo's time since the mark")
        if summary["photos_saved"]:
            lines.append(f"- Photos late: {_late_text(summary['photos_saved'], summary['late_photos'])}")
    if plan.machine_speed_mm_per_min is None:
        return lines + [f"- Machine speed: {NO_SPEED}"]
    speed = plan.machine_speed_mm_per_min
    return lines + [f"- Machine speed: {speed:g} mm/min, {SPEED_BASIS}",
                    f"- Stroke per photo: {timedplan.stroke_per_photo_mm(speed, every):.4g} mm, {STROKE_BASIS} "
                    f"({speed:g} mm/min x {every:g} s)"]


def template(*, simulated: bool = False, n_reference: int = 3, every_s: float = 14.6, n_images: int | None = None,
             duration_s: float | None = None, machine_speed_mm_per_min: float | None = None) -> RunPlan:
    """The shipped timed plan: the open-hole and double-notch pulls of 11 Nov 2026 (the a7 II without a DAQ at
    1/2 s, f/8, ISO 100 in M; 3 photos at rest, the operator's go with the machine's Start, then 35 photos 14.6 s
    apart). ``simulated``: the same programme on the simulated camera in Training, a rehearsal. The lab plan ticks
    no checklist item: the operator confirms them after setting the body. It states NO machine speed (X4 Q3): the
    operator types the speed set on the machine, for example 2 mm/min as on 11 Nov; a speed left in the template
    would give a wrong stroke per photo without a word when the machine runs at another speed."""
    if n_images is None and duration_s is None:
        n_images = 35
    common = {"programme": Programme.timed(n_reference, every_s, n_images=n_images, duration_s=duration_s),
              "machine_speed_mm_per_min": machine_speed_mm_per_min, "operator": {"role": "operator"}}
    if simulated:
        return RunPlan(mode="training", purpose="timed-pull-rehearsal", camera="fake_camera",
                       camera_options={"width": 640, "height": 480}, checklist_confirmed=("raw_type",),
                       camera_settings=CameraSettings(shutter_s=0.8, f_number=8.0, iso=100), **common)
    return RunPlan(mode="lab", purpose="timed-pull", camera="sony_a7ii",
                   camera_settings=CameraSettings(shutter_s=0.5, f_number=8.0, iso=100, program="M"), **common)
