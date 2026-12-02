# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The stages of a run, in order, with what each does (RQ7b; D-166: "the user doesnt fully understand what's going
on while running"). No engine maths and no Qt: the board is fed the pipeline's step names (`pipeline.stage`) and the
engine's progress events (stage, frame, units of the stage) and says, for each stage, done, running, waiting or not
in this run. The engine's `done of total` are units of its stage (search steps, coarse-grid points, blocks of fine
points, files): they are named as such, never as points.
"""
from __future__ import annotations

from dataclasses import dataclass

WAITING, RUNNING, DONE = "waiting", "running", "done"
# key, title, what the stage does (one plain sentence)
STAGES = (
    ("prepare", "Prepare",
     "names the run's folder, checks the images, the settings and the free disk space, and looks for the first "
     "starting points in the first image."),
    ("seeding", "Find starting points",
     "for each image, finds a few points by searching for their pattern over the whole image, with no first guess; "
     "every other point starts from them."),
    ("guide", "Coarse grid",
     "solves a coarse grid of points outward from the starting points, so that each fine point gets a first guess "
     "close to its answer."),
    ("dense", "All points",
     "solves every point of the grid from the coarse grid's guess and judges it: kept, kept with a flag, or lost "
     "with its reason."),
    ("export", "Save the result",
     "writes the displacement field and the run's record into the run folder; only then can the folder read "
     "complete."),
    ("strain", "Strain", "computes strain from the kept displacement points with the chosen method."),
    ("noise_floor", "Noise floor",
     "analyses the static images with the same settings: how much the result scatters when nothing moves."),
    ("report", "Report", "writes the run's report from the run folder (settings, inputs, uncertainty, labels)."),
)
PER_IMAGE = ("seeding", "guide", "dense")           # repeated for every image, in this order
UNITS = {"seeding": "search step", "guide": "coarse-grid point", "dense": "block", "export": "file"}
STAGE_WORDS = {"seeding": "finding starting points", "guide": "coarse grid", "dense": "all points",
               "export": "saving the result"}
# the pipeline's step -> the stage it belongs to
STEP_STAGE = {"folder": "prepare", "check": "prepare", "analyse": "seeding", "strain": "strain",
              "noise_floor": "noise_floor", "floor_record": "noise_floor", "report": "report"}


@dataclass(frozen=True)
class Row:
    number: int
    key: str
    title: str
    state: str
    sentence: str

    def text(self) -> str:
        return f"{self.number}. {self.title} [{self.state}]: {self.sentence}"


def duration(seconds: float) -> str:
    """"42 s", "3 min 05 s", "1 h 02 min": a time a person reads at a glance."""
    s = int(round(max(0.0, float(seconds))))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60:02d} s"
    return f"{s // 3600} h {(s % 3600) // 60:02d} min"


def progress_line(p, n_points: int | None = None) -> str:
    """One engine progress event in words: the stage, image k of N, and the stage's own units; for the fine points
    also about how many points that is (blocks are equal shares of the frame's points)."""
    stage = str(p.stage)
    words, unit = STAGE_WORDS.get(stage, stage), UNITS.get(stage, "step")
    text = f"Stage: {words}, image {int(p.frame)} of {int(p.n_frames)}, {unit} {int(p.done)} of {int(p.total)}"
    if stage == "dense" and n_points and int(p.total) > 0:
        text += f" (about point {round(n_points * int(p.done) / int(p.total))} of {n_points})"
    return text


# Where each per-image stage lies within one image's share of the analysis (display only [prop]: the fine points
# take most of an image's time); an unknown stage counts its own units over the whole share.
SHARE = {"seeding": (0.0, 0.05), "guide": (0.05, 0.25), "dense": (0.25, 1.0), "export": (1.0, 1.0)}
BAR_CHECK, BAR_ANALYSE, BAR_FULL = 30, 950, 1000    # the bar's ends for the check and the analysis (of 1000)


def fraction(p) -> float:
    """How far the analysis is, 0 to 1, from one engine progress event: the images before this one, plus this
    stage's place within the image."""
    n, total = max(1, int(p.n_frames)), max(1, int(p.total))
    lo, hi = SHARE.get(str(p.stage), (0.0, 1.0))
    within = lo + (hi - lo) * min(max(int(p.done) / total, 0.0), 1.0)
    return min(max(((int(p.frame) - 1) + within) / n, 0.0), 1.0)


def bar_value(step: str | None, p) -> int:
    """The progress bar (0 to 1000): the check's search fills its first part, the analysis the long middle, and the
    steps after it (strain, noise floor, report) the rest, which is full only when the run is complete."""
    if step == "check":
        return int(BAR_CHECK * min(max(int(p.done) / max(1, int(p.total)), 0.0), 1.0))
    if step == "analyse":
        return BAR_CHECK + int((BAR_ANALYSE - BAR_CHECK) * fraction(p))
    return BAR_ANALYSE


def check_line(p) -> str:
    """A progress event of the check: the search for the first image's starting points."""
    return (f"Stage: check (finding the first starting points), {UNITS['seeding']} {int(p.done)} of "
            f"{int(p.total)}")


def floor_line(p) -> str:
    """A progress event of the noise-floor step: the static images are analysed like a run of their own."""
    words = STAGE_WORDS.get(str(p.stage), str(p.stage))
    return f"Stage: noise floor, static image {int(p.frame)} of {int(p.n_frames)} ({words})"


def ended_line(state: str) -> str:
    """The stage line once a run has ended: no stage runs any more."""
    return "Stage: cancelled." if state == "cancelled" else f"Stage: none, the run has ended ({state})."


class StageBoard:
    """The ordered stages of one run and the state of each (module docstring)."""

    def __init__(self) -> None:
        self._state = {key: WAITING for key, _t, _s in STAGES}
        self._frame: tuple[int, int] | None = None      # (image k, of N) of the engine's latest event
        self._engine_stage: str | None = None
        self._step: str | None = None

    def begin(self, *, has_strain: bool, has_statics: bool) -> None:
        """A run starts: everything waits, the first stage runs; a stage this run does not have says why."""
        self.__init__()
        self._state["prepare"] = RUNNING
        if not has_strain:
            self._state["strain"] = "not in this run: no strain method is chosen"
        if not has_statics:
            self._state["noise_floor"] = "not in this run: no static images are marked"

    def _run_only(self, key: str) -> None:
        """`key` runs; every stage before it that ran or waited is done; a stage not in this run stays so."""
        order = [k for k, _t, _s in STAGES]
        for k in order[:order.index(key)]:
            if self._state[k] in (WAITING, RUNNING):
                self._state[k] = DONE
        self._state[key] = RUNNING

    def step(self, name: str) -> None:
        """The pipeline starts one of its steps (folder, check, analyse, strain, noise_floor, floor_record, report)."""
        key = STEP_STAGE.get(name)
        if key is None or (self._step == name):
            return
        self._step, self._engine_stage = name, None
        if name == "analyse":
            self._frame = None
        self._run_only(key)

    def progress(self, p) -> None:
        """An engine progress event. During the check it belongs to "Prepare" (the first image's starting points);
        during the analysis it moves the per-image stages."""
        if self._step != "analyse":
            return
        stage = str(p.stage) if str(p.stage) in self._state else "dense"    # an unknown stage: the fine points' row
        self._engine_stage, self._frame = stage, (int(p.frame), int(p.n_frames))
        if stage == "export":
            self._run_only("export")

    def end(self, state: str, *, done: dict[str, bool] | None = None) -> None:
        """The run ended (complete, cancelled, incomplete, error, refused). `done`: for the steps after the analysis
        (strain, noise_floor, report), whether each gave its result; one that did not says so."""
        stopped = {"cancelled": "stopped: cancelled by you", "refused": "refused (the refusals above say why)",
                   "error": "stopped: error (the run state below says why)"}.get(state, "did not finish")
        if state != "complete" and self._step == "analyse" and self._frame is not None:
            for key in PER_IMAGE:                       # each per-image stage keeps how far it came
                s = self._per_image(key)
                if s.startswith(RUNNING):
                    s = f"{stopped} (at image {self._frame[0]} of {self._frame[1]})"
                elif s.startswith(WAITING):
                    s = "not run"
                elif WAITING in s:
                    s = s.split(f", {WAITING}")[0] + ", then not run"
                self._state[key] = s
        for key, s in list(self._state.items()):
            if s.startswith("not in this run"):
                continue
            if state == "complete":
                gave = (done or {}).get(key, True)
                self._state[key] = DONE if gave else "did not finish (the notes below say why)"
            elif s == RUNNING:
                self._state[key] = stopped
            elif s == WAITING:
                self._state[key] = "not run"
        self._frame = self._engine_stage = self._step = None

    def _per_image(self, key: str) -> str:
        """A per-image stage while the analysis goes: running for image k, or done up to which image."""
        k, n = self._frame
        now = PER_IMAGE.index(self._engine_stage) if self._engine_stage in PER_IMAGE else len(PER_IMAGE)
        mine = PER_IMAGE.index(key)
        if mine == now:
            return f"{RUNNING}, image {k} of {n}"
        upto = k if mine < now else k - 1
        if upto <= 0:
            return f"{WAITING} for image 1 of {n}"
        if upto >= n:
            return DONE
        which = "image 1" if upto == 1 else f"images 1 to {upto}"
        return f"{DONE} for {which} of {n}" + ("" if mine < now else f", {WAITING} for image {k}")

    def rows(self) -> list[Row]:
        out = []
        for number, (key, title, sentence) in enumerate(STAGES, 1):
            state = self._state[key]
            if self._step == "analyse" and self._frame is not None and key in PER_IMAGE:
                state = self._per_image(key)
            out.append(Row(number, key, title, state, sentence))
        return out

    def state(self, key: str) -> str:
        return next(r.state for r in self.rows() if r.key == key)

    def text(self) -> str:
        return "Stages of a run, in order, and what each does:\n" + "\n".join(r.text() for r in self.rows())
