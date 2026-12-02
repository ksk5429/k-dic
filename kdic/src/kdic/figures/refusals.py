"""Refusals and result records of the figure generator (spec 004 FR-005; contract §2, §9). Standard library only.

Provenance: written by the lane FIG builder from spec 004 and its contract; no third-party code. `Refusal` has the
facade's shape (int `api_refusals.py:107-130`: rule, cause, fix, next_step, subject, rule_id), which the Analyse
screen shows in four parts (`kdic_gui/.../model/refusals.py:45-48`). `kdic.api_refusals` is not on main at lane FIG's
base (deb9d79), so this module holds a frozen dataclass with exactly those fields; at landing the review keeps one
class or records the second as a PENDING_FIXES item (contract §2). Figure refusals are built as objects, never parsed
from sentences.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

QUANTITIES = ("u", "v", "status", "sigma_u", "sigma_v", "exx", "eyy", "exy", "cuts", "floor", "summary")
SETS = ("all", "summary")
UNITS = ("px", "mm")
AUTO = "auto"                    # the default: mm when the run has an image scale, else px (RQ6, D-166c)

_AGAIN = "Make figures again."
# rule id -> (the rule in words, the default fix, the next step); contract §9
RULES: dict[str, tuple[str, str, str]] = {
    "figures run folder": ("figures are drawn only from a run folder that K-DIC wrote, unchanged",
                           "Give the folder that k-dic analyse wrote, unchanged.", "Run k-dic figures again."),
    "figures run state": ("figures are drawn only from a complete run folder (its manifest written last)",
                          "Analyse the images again into a new folder.", "Then make figures of the new run."),
    "figures manifest": ("every file of the run folder must still have the checksum its manifest gives",
                         "Restore the run folder from its copy.", _AGAIN),
    "figures record class": ("a run that K-DIC does not report (NON-RECORD) gets no figures",
                             "Analyse without the development switch.", "Then make figures of the new run."),
    "figures held-back image": ("images held back for scoring K-DIC are refused by checksum (D-64d)",
                                "Use other images.", "Analyse them, then make figures of that run."),
    "figures output folder": ("figures go into a new or empty folder, never into a run folder or an image folder",
                              "Name a new folder with --out, or remove or rename the earlier figures folder (a "
                              "figures folder is a drawing, never part of a record).", _AGAIN),
    "figures frame": ("a frame is an image index of the run, 1 to N - 1 (0 is the reference)",
                      "Choose an existing frame.", _AGAIN),
    "figures quantity": ("a quantity must be one the run holds (k-dic figures --help lists them)",
                         "Choose from the quantities the run has.", _AGAIN),
    "figures unit": ("figures are drawn in px, or in mm when the run has an image scale",
                     "Use px, or analyse with a scale.", _AGAIN),
    "figures cut": ("a line cut runs between two distinct points inside the image and crosses measured points",
                    "Give end points inside the image, across the measured points.", _AGAIN),
    "figures limit": ("a colour limit is a finite number above 0 in the figure's unit",
                      "Give a positive number in the figure's unit.", _AGAIN),
    "figures set": ("the figure set is all or summary", "Use all or summary.", _AGAIN),
    "figures summary": ("the summary figure is drawn only from a lattice or band run, since a line of points has no "
                        "map", "Ask for u and v, which a line run draws as profiles along its line.", _AGAIN),
    "figures floor settings": ("a floor run binds only when its effective settings equal the run's, the step aside "
                               "(KR-202 (d))", "Analyse the static images with the run's settings.",
                               "Make figures again with --floor and the new floor run."),
    "figures private name": ("a figure prints the names of the run folder, the floor run folder and the images, and "
                             "none may look like a path or a session folder tag (FR-033, D-53b)",
                             "Copy the run folder under a name without it.", _AGAIN),
    "figures dependency": ("k-dic figures needs the plotting library (the figures extra)",
                           "Install it: pip install pykdic[figures].", "Run k-dic figures again."),
    "figures not in this build": ("the figure generator is not in this build (cut, see the release notes)",
                                  "Use a build in which the figure generator has landed (1.0.x).",
                                  "Meanwhile, plot the exported CSV or NPZ files (k-dic export)."),
}
for _base in ("run folder", "run state", "manifest", "record class", "held-back image"):
    _rule, _fix, _next = RULES[f"figures {_base}"]
    RULES[f"figures floor {_base}"] = ("for the floor run: " + _rule, _fix.replace("run folder", "floor run folder"),
                                       "Make figures again with that floor run.")


def _sentence(text: str) -> str:
    text = " ".join(str(text).split())
    return text if not text or text[-1] in ".!?" else text + "."


@dataclass(frozen=True)
class Refusal:
    """One refusal in words: the rule, the cause, the fix and the next step; `subject` names the file, option, frame
    or line; `rule_id` is the stable id of contract §9. str() is one sentence."""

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

    def line(self) -> str:
        """The command's stderr form (contract §6): `<rule id>: <cause>; fix: <fix>; next: <next step>`."""
        return f"{self.rule_id}: {self.cause}; fix: {self.fix}; next: {self.next_step}"


def refusal(rule_id: str, cause: str, *, subject: str | None = None, fix: str | None = None) -> Refusal:
    rule, default_fix, next_step = RULES[rule_id]
    return Refusal(rule, cause, _sentence(fix) if fix else default_fix, next_step, subject, rule_id)


def floor_id(rule_id: str, floor: bool) -> str:
    """The floor run's rule id ("figures floor manifest") for a run-folder rule id."""
    return rule_id.replace("figures ", "figures floor ", 1) if floor else rule_id


class FiguresRefused(ValueError):
    """`make_figures` refused before writing anything; `refusals` holds every refusal, all at once (FR-005)."""

    def __init__(self, refusals) -> None:
        self.refusals = tuple(refusals)
        if not self.refusals or not all(isinstance(r, Refusal) for r in self.refusals):
            raise TypeError("FiguresRefused needs at least one Refusal")
        super().__init__("\n".join(str(r) for r in self.refusals))


try:                                       # K-DIC's own cancel exception, when the engine is in this build
    from kdic.core.fieldtypes import Cancelled  # type: ignore[import-not-found]
except ImportError:                        # main at deb9d79 has no engine: one stand-in, replaced at landing
    class Cancelled(RuntimeError):         # type: ignore[no-redef]
        """The caller's cancel token was set between figures; the figures folder keeps no manifest."""


@dataclass(frozen=True)
class FigureProgress:
    done: int
    total: int
    name: str


@dataclass(frozen=True)
class FigureFiles:
    name: str            # e.g. "f005_u"
    kind: str            # "map" | "profile" | "cut" | "floor" | "summary"
    png: Path
    pdf: Path
    caption_md: Path
    caption_json: Path


@dataclass(frozen=True)
class FigureSet:
    out: Path
    figures: tuple[FigureFiles, ...]
    index: Path          # index.md
    data: Path           # figure_data.npz
    manifest: Path       # figures_manifest.json, written last
    warnings: tuple[str, ...]
