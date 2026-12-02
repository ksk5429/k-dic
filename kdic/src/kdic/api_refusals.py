"""Structured refusals for the `kdic.api` facade (spec 002 FR-018; lead ruling 2 of plan.md: rule id, cause, fix and
next step, the engine's refusal strings wrapped by rule id).

Provenance: written by the lane API builder from spec 002 FR-018, contracts/kdic_engine_api.md 4 and the refusal
sentences of `commands/analyse.py`, `core/reference.py`, `core/grid.py`, `io/heldout.py` and `io/raw_arw.py`
(specification level); no third-party code.

The engine's sentences have the form "<rule id>: <cause>; fix: <fix>" (S7, RAW keep the ids stable, lead ruling 2).
`refusal_from_engine` splits one into a `Refusal` and adds the rule in words and the next step from `RULES`; the
cause and the fix stay the engine's words. A sentence of a reader names its file first ("<file>: <cause>"); it gets
the rule id "image file" (or the RAW and held-back ids), with the file as subject. A sentence with an id that is not
in `RULES` keeps its whole text as the cause under UNKNOWN_RULE, never a guessed rule.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePath

from kdic.io import heldout

UNKNOWN_RULE = "engine refusal"
POINT_LIST_RULE = "point list in a run folder"   # the engine's id is "run folder"; this rule has its own words
_NEXT_SERIES = "Open the series again."
# Next steps read right in the GUI (its Check button) and in a script (kdic.check_run): no button names (R1-G7).
_NEXT_CHECK = "Change the settings, then check the run again."
_NEXT_RUN = "Check the run again."
NO_FIELD_RULE, CRASH_RULE = "no field (FR-020)", "internal error"   # a run that started and gave no field (W3)
_CANNOT_START = "the analysis cannot start:"

# rule id -> (the rule in words, the fix when the engine gives none, the next step)
RULES: dict[str, tuple[str, str, str]] = {
    "images": ("a run needs the reference image and at least one deformed image, as image files in order",
               "Give the reference image first, then the deformed images.", _NEXT_SERIES),
    "image file": ("every image is a readable grey image file that K-DIC reads exactly",
                   "Use uncompressed or losslessly compressed TIFF, PNG or BMP files.", _NEXT_SERIES),
    "image size": ("every image of a series has one size; K-DIC never pads or resamples (KR-003)",
                   "Crop every image to one size before opening the series.", _NEXT_SERIES),
    "bit depth": ("every image of a series has one bit depth, unless you confirm the mix (KR-002)",
                  "Use images of one bit depth, or confirm the mixed bit depths.", _NEXT_SERIES),
    "colour": ("grey (monochrome) images only: K-DIC refuses a colour image rather than convert it (FR-009)",
               "Save grey images from the camera, or convert them yourself and record how.", _NEXT_SERIES),
    "lossy compression": ("no lossy-compressed images (JPEG, WebP, JPEG 2000, lossy TIFF): their errors are not "
                          "camera noise (FR-009)",
                          "Save uncompressed TIFF (or PNG) images from the camera.", _NEXT_SERIES),
    "listed twice": ("each image appears once in a series, by path and by content: a copy would fake a still pair",
                     "Remove the second copy from the series.", _NEXT_SERIES),
    "crop": ("a crop is applied by the engine, which takes none in Lab Release 1.0 (deferrable item 1)",
             "Crop the images to one size with another tool and record how.", "Open the series without a crop."),
    "held-back image (D-64d)": (f"images held back to score K-DIC fairly are {heldout.GUARD}",
                                "Analyse your own images, the training project or the development images.",
                                "Remove the image from the series and open it again."),
    "a7 II RAW input": ("a7 II RAW (ARW) files need the optional RAW reader (rawpy, LGPL LibRaw)",
                        "Use a build with the RAW reader; do not convert the RAW files yourself (User Manual 4.11).",
                        _NEXT_SERIES),
    "a7 II RAW file": ("an a7 II RAW file is analysed only as an uncompressed 14-bit measurement image (KR-307)",
                       "Take the images again as the a7 II study sets the camera.", _NEXT_SERIES),
    "reference image (GPG row A3)": ("the reference is the image you put first, passed to the engine as frame 0; "
                                     "a fixed reference other than frame 0 is not in this build (D-64e)",
                                     "Put the chosen reference image first and use single(frame 0).", _NEXT_CHECK),
    "propagation": ("Lab Release 1.0 propagates by reliability only",
                    "Use the default reliability-guided propagation.", _NEXT_CHECK),
    "image filtering (GPG row A2)": ("the engine applies no Gaussian pre-filter in Lab Release 1.0 and refuses one "
                                     "rather than ignore it", "Remove the pre-filter.", _NEXT_CHECK),
    "preprocessing settings": ("the analysis reads every position (ROI, points, seeds) in the analysed image, so "
                               "settings with a crop op declare positions_frame = \"analysed\" (spec 003 contract "
                               "1.2, 7; PREP T041, T093)", "Pass the settings through preprocess_settings with the "
                               "prepared series.", _NEXT_CHECK),
    "ROI": ("the ROI lies inside the image; crack, hole and exclusion masks are not in this build",
            "Draw the ROI inside the image.", "Redraw the ROI, then check the run again."),
    "ROI too small for one subset": ("the ROI holds at least one full subset (KR-027)",
                                     "Enlarge the ROI or choose a smaller subset.",
                                     "Change the subset or redraw the ROI, then check the run again."),
    "seeding": ("every frame needs an accepted seed, a seed point whose solve passes the acceptance, from which the "
                "field grows (KR-042)", "Use a larger subset or a speckle of higher contrast, or place the seed on "
                "stronger texture.", "Check the speckle contrast and the subset size, then check the run again."),
    "ambiguous seed (KR-216, lead ruling 11)": (
        "a seed must be unique: on a repeated pattern an ambiguous seed could put the whole field one period off with "
        "every point converged (KR-216)", "Place the seed on a unique feature.",
        "Add a seed position on unique texture, then check the run again."),
    "points (GPG row A7)": ("every point has full subset support in the image and the ROI, at an integer pixel",
                            "Place the points or the line inside the ROI.", _NEXT_CHECK),
    "run folder": ("a run folder is new, empty and outside every image folder; results are never rewritten",
                   "Choose a new run folder outside the image folders.", _NEXT_RUN),
    POINT_LIST_RULE: ("a run folder's result file (kdic-refresults/2, S1 schema) holds a lattice, a line or a band "
                      "of points, not an explicit point list",
                      "Use a lattice or a line, or run the point list without a run folder (out=None).",
                      _NEXT_CHECK),
    "image files for a run folder": ("a run folder keys each image by its file name and sha256 (KR-116), so it "
                                     "takes image files, not arrays",
                                     "Give the image files (paths, or images read from files), or run without a run "
                                     "folder (out=None).", _NEXT_RUN),
    "export format": ("a run folder holds its result as NPZ always, and as CSV or HDF5 when asked; other formats "
                      "(MAT) are written from the run folder by k-dic export", "Ask for npz, csv or h5.",
                      "Change the export, then check the run again."),
    "noise": ("the image noise is None (estimated from each pair, flagged), a NoiseModel, or one sigma_I in grey "
              "levels, a finite int or float >= 0", "Give noise=None, a NoiseModel or a sigma_I in grey levels >= 0.",
              "Change the noise, then check the run again."),
    "full scale": ("float images need the grey-level full scale (for example 65535 for 16-bit data), a finite "
                   "number > 0: the FLAT threshold is per bit depth (KR-012 (d))",
                   "Give full_scale in grey levels, or use integer images.",
                   "Change the full scale, then check the run again."),
    "disk space": ("the disk holds the whole run folder before the run starts",
                   "Free disk space, or choose a project on another disk.", _NEXT_RUN),
    "interface": ("a run names the interface that started it: api, gui, cli or replay (S9g provenance)",
                  "Pass interface='api', 'gui', 'cli' or 'replay'.", "Start the run again."),
    "replay": ("a run is re-created from its run record (run_info.json), its settings and the same images (FR-027)",
               "Re-create a complete run made through kdic.run_analysis (the Analyse screen).",
               "Choose another run."),
    UNKNOWN_RULE: ("the engine refused the run", "Follow the engine's words in the cause.", _NEXT_CHECK),
    NO_FIELD_RULE: ("a run gives a field when at least one point of one frame is accepted (FR-020)",
                    "Follow the advice in the cause.", _NEXT_CHECK),
    CRASH_RULE: ("the engine ended the run on an internal error; error.json in the run folder keeps the reason",
                 "Send the run folder with its settings to the developer.",
                 "Run again with a single reference to see which frame fails."),
}
_POINT_LIST = "not an explicit point list"        # the engine's "run folder: ..." sentence for a point list
_ENGINE_NEXT = "; next step: "                   # core/seed.py's refusals name their own next step last
# S6's sentence without an id head (core/screen._full_scale), met when check_analysis seeds frame 1 of float files
S6_FULL_SCALE = "give full_scale (grey levels) for float images"
# S7b's sentence for a format analyse does not write into a run folder (commands/_analyse_run._formats, I0 item 4)
EXPORT_FORMATS = "export format(s) "
_HELD_BACK = "will not analyse this image in this release"
_HELD_BACK_LIST = "cannot read its list of held-back test images"
_NO_RAW = "a7 II RAW input: not in this build"
_ARW_REFUSED = " is refused for analysis: "


def _sentence(text: str) -> str:
    text = " ".join(str(text).split())
    return text if not text or text[-1] in ".!?" else text + "."


@dataclass(frozen=True)
class Refusal:
    """One refusal in words (FR-018): the rule, the cause, the fix and the next step; `subject` names the file or
    setting; `rule_id` is the engine's stable id (the rule's own words when not given). str() is one sentence."""

    rule: str
    cause: str
    fix: str
    next_step: str
    subject: str | None = None
    rule_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("rule", "cause", "fix", "next_step"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"a refusal needs its {name} in words, got {value!r}")
        if self.rule_id is None:
            object.__setattr__(self, "rule_id", self.rule)

    def __str__(self) -> str:
        about = f" ({self.subject})" if self.subject else ""
        return " ".join(f"Refused{about}, rule {self.rule_id}: {_sentence(self.rule)} Cause: {_sentence(self.cause)} "
                        f"Fix: {_sentence(self.fix)} Next step: {_sentence(self.next_step)}".split())


class _Refusals(ValueError):
    def __init__(self, refusals) -> None:
        self.refusals = tuple(refusals)
        if not self.refusals or not all(isinstance(r, Refusal) for r in self.refusals):
            raise TypeError("a refusal exception needs at least one Refusal")
        super().__init__("; ".join(str(r) for r in self.refusals))


class SeriesRefused(_Refusals):
    """`open_series` refused the series; `refusals` names each file and its rule."""


class RunRefused(_Refusals):
    """`run_analysis` or `replay_run` refused before anything ran; `refusals` holds each rule. A run that started and
    gave no field also ends in RunRefused (unit T8-DEFAULT, MERGE3R's W3; `from_run_error`): then `exit_code` is the
    exit code `k-dic analyse` gives it (4: no point accepted in any frame, FR-020, or the robust run's refusal after
    every fallback; 5: an internal error) and `plain_sentence` the sentence it prints (`core.run_record`); the
    engine's exception is the cause (`__cause__`). Both are None for a refusal before the run."""

    def __init__(self, refusals, *, plain_sentence: str | None = None, exit_code: int | None = None) -> None:
        super().__init__(refusals)
        self.plain_sentence, self.exit_code = plain_sentence, exit_code


def make(rule_id: str, cause: str, *, fix: str | None = None, subject: str | None = None) -> Refusal:
    rule, default_fix, next_step = RULES[rule_id]
    return Refusal(rule, cause, _sentence(fix) if fix else default_fix, next_step, subject, rule_id=rule_id)


def _fix_text(fix: str) -> str:
    fix = fix.strip()
    return _sentence(fix[:1].upper() + fix[1:])


def refusal_from_engine(text: str, subject: str | None = None) -> Refusal:
    """The engine's refusal sentence as a `Refusal`, by its rule id (lead ruling 2)."""
    text = " ".join(str(text).split())
    head, sep, rest = text.partition(": ")
    name = head if sep else None
    if _HELD_BACK in text:
        return make("held-back image (D-64d)", rest if sep else text, subject=subject or name)
    if _HELD_BACK_LIST in text:                      # fail closed (io/heldout.py): every image is refused
        return make("held-back image (D-64d)", text, fix="Reinstall K-DIC.", subject=subject)
    if _NO_RAW in text:
        return make("a7 II RAW input", text, subject=subject or text.split(": " + _NO_RAW)[0])
    if _ARW_REFUSED in text:
        return make("a7 II RAW file", text, subject=subject or text.split(_ARW_REFUSED)[0])
    if text.startswith(S6_FULL_SCALE):
        return make("full scale", text, subject=subject)
    if text.startswith(EXPORT_FORMATS):
        cause, has_fix, fix = text.partition("; fix: ")
        return make("export format", cause, fix=_fix_text(fix) if has_fix else None, subject=subject)
    if sep and head in RULES:
        cause, has_fix, fix = rest.partition("; fix: ")
        fix = fix.partition(_ENGINE_NEXT)[0]            # the seed refusals end "; next step: ..."; RULES gives it
        rule_id = POINT_LIST_RULE if head == "run folder" and _POINT_LIST in cause else head
        return make(rule_id, cause, fix=_fix_text(fix) if has_fix else None, subject=subject)
    if sep and PurePath(head).suffix and " " not in PurePath(head).suffix:
        cause, has_fix, fix = text.partition("; fix: ")      # the engine's own fix stays its words (CMD-6)
        return make("image file", cause, fix=_fix_text(fix) if has_fix else None, subject=subject or head)
    return make(UNKNOWN_RULE, text, subject=subject)


def from_run_error(exc: BaseException, folder=None) -> RunRefused | None:
    """The RunRefused `run_analysis` raises for the engine's exception `exc`, or None when `exc` is raised as it is:
    the structured refusals of "the analysis cannot start" (no exit code), or a run that started and gave no field,
    with the exit code and plain sentence of `k-dic analyse` (`commands.analyse.end_of_run`; W3)."""
    lines = str(exc).splitlines() if isinstance(exc, ValueError) else []
    if lines and lines[0] == _CANNOT_START:
        return RunRefused([refusal_from_engine(line[2:]) for line in lines[1:] if line.startswith("- ")])
    from kdic.commands.analyse import end_of_run  # noqa: PLC0415  (the engine's words of a run's end)
    ended = end_of_run(exc, folder)
    if ended is None:
        return None
    code, sentence = ended
    rule = CRASH_RULE if code == 5 else NO_FIELD_RULE
    return RunRefused([make(rule, sentence)], plain_sentence=sentence, exit_code=code)
