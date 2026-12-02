# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The settings form (data-model §5; FR-016, FR-018, FR-021).

Every control edits one `kdic.AnalysisSettings` field and sits under that field's GPG Table 6.2 row
(`metadata["gpg"]`). A field the member never changed stays the engine's default and shows "default (not justified)";
a change is recorded in `provenance_of_choice` as "user" (or "advisor" when taken from the advisor). There is no
execution-profile control: the GUI always runs the reference profile. The GUI checks only that numbers are in range
(with rule, cause, fix and next step); every other refusal is the engine's, shown whole.

A step left at its default is the engine's own (`points=None`: kdic takes one third of the subset, rounded up), so it
follows the subset; `value("step")` gives that effective step, read through kdic's rule, never a copy of it (LR1.0
P6). `reset` puts a control back to the engine's default.
"""
from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass
from typing import Any, Callable

from kdic_gui.screens.analyse.model import refusals as R

ROW_TITLES = {"A2": "Image filtering", "A3": "Reference image", "A4": "Interpolant", "A5": "Matching criterion",
              "A6": "Subset", "A7": "Step", "A8": "Shape function", "A9": "Quantities of interest (QOI)"}
ORIGIN_TEXT = {"default": "default (not justified)", "user": "chosen by you", "advisor": "suggested by the advisor"}
FROM_BEFORE = "from the previous images"        # a value carried onto other images (lead ruling 85 (b))
STRAIN_CHOICES = ("none", "WG", "CD", "PLS1", "PLS3")
MEASURES = ("small", "green_lagrange", "almansi", "hencky")


@dataclass(frozen=True)
class Control:
    name: str
    field: str
    gpg: str
    label: str
    kind: str                                   # "int" or "choice"
    read: Callable[[Any], Any]
    choices: tuple = ()
    minimum: int | None = None                  # the engine's own minimum (kdic check_int)
    odd: bool = False                           # the engine takes odd values only (subset KR-026, PLS window)


def _strain_of(s) -> str:
    m = s.qoi.strain_method
    if m is None:
        return "none"
    return f"PLS{m.order}" if m.kind == "PLS" else m.kind


CONTROLS: tuple[Control, ...] = (
    Control("interpolant_degree", "interpolant", "A4", "Interpolant degree (B-spline)", "choice",
            lambda s: s.interpolant.degree, (3, 5)),
    Control("criterion", "criterion", "A5", "Matching criterion", "choice", lambda s: s.criterion.name, ("ZNSSD",)),
    Control("subset_size", "subset", "A6", "Subset size (px)", "int", lambda s: s.subset.size, minimum=3, odd=True),
    Control("subset_shape", "subset", "A6", "Subset shape", "choice", lambda s: s.subset.shape, ("square", "circle")),
    Control("step", "points", "A7", "Step between points (px)", "int", lambda s: s.points.spacing, minimum=1),
    Control("shape_function", "shape_function", "A8", "Shape function", "choice", lambda s: s.shape_function.family,
            ("affine6", "quadratic12")),
    Control("strain_method", "qoi", "A9", "Strain method", "choice", _strain_of, STRAIN_CHOICES),
    Control("strain_measure", "qoi", "A9", "Strain measure", "choice", lambda s: s.qoi.measure or "small", MEASURES),
    Control("strain_window", "qoi", "A9", "PLS window (data points, odd)", "int",
            lambda s: s.qoi.window_points or 5, minimum=3, odd=True),
)
BY_NAME = {c.name: c for c in CONTROLS}


class SettingsRefused(Exception):
    def __init__(self, refusals) -> None:
        self.refusals = list(refusals)
        super().__init__(R.render(self.refusals))


@dataclass(frozen=True)
class Row:
    name: str
    gpg: str
    title: str
    label: str
    value: str
    origin: str


class SettingsForm:
    def __init__(self, engine, base=None) -> None:
        self._engine = engine
        self._defaults = engine.AnalysisSettings()
        self._base = base if base is not None else self._defaults
        self._values = {c.name: c.read(self._base) for c in CONTROLS}
        self._origins: dict[str, str] = {}
        self._carried: set[str] = set()         # values set with the previous images (lead ruling 85 (b))
        for field_name, origin in self._base.provenance_of_choice:
            for c in CONTROLS:
                if c.field == field_name:
                    self._origins[c.name] = origin

    def carried(self) -> SettingsForm:
        """This form for other images (lead ruling 85 (b)): the same values and origins, each value that is not the
        engine's default marked as from the previous images until it is set again; the base keeps no ROI, masks or
        scale of the images it was set with (the training project's settings hold its ROI)."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base = dataclasses.replace(self._base, roi=None, masks=(), scale=None)
        form = SettingsForm(self._engine, base)
        form._values, form._origins = dict(self._values), dict(self._origins)
        form._carried = {c.name for c in CONTROLS if form.origin(c.name) != "default"
                         or (c.name != "step" and form._values[c.name] != c.read(self._defaults))}
        return form

    def carried_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in CONTROLS if c.name in self._carried)

    @staticmethod
    def row_key(gpg: str) -> tuple:
        return (0, gpg) if gpg in ROW_TITLES else (1, gpg)

    def value(self, name: str):
        """The control's value; for a step at its default, the engine's step for the subset in force."""
        if name == "step" and self.origin("step") == "default":
            step = self.default_step()
            if step is not None:
                return step
        return self._values[name]

    def set(self, name: str, value, origin: str = "user") -> None:
        if name not in BY_NAME:
            raise KeyError(f"no settings control named {name!r}")
        self._values[name] = value
        self._origins[name] = origin
        self._carried.discard(name)

    def reset(self, name: str) -> None:
        """Back to the engine's default (origin "default"); a step at its default then follows the subset again."""
        if name not in BY_NAME:
            raise KeyError(f"no settings control named {name!r}")
        self._values[name] = BY_NAME[name].read(self._defaults)
        self._origins.pop(name, None)
        self._carried.discard(name)

    def origin(self, name: str) -> str:
        return self._origins.get(name, "default")

    def default_step(self) -> int | None:
        """kdic's own step for the subset in force (`points=None`); None while the subset size is refused."""
        try:
            subset = dataclasses.replace(self._base.subset, size=self._values["subset_size"])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return int(dataclasses.replace(self._base, subset=subset, points=None).points.spacing)
        except (ValueError, TypeError):
            return None

    def step_text(self) -> str:
        """The step in force, whether it is the default, and the subset / step ratio (GPG rule of thumb: 2 to 3)."""
        size, default = self._values["subset_size"], self.default_step()
        if default is None:
            return f"Step: no default step while the subset size is refused ({size!r} px)."
        if self.origin("step") == "default":
            step = default
            head = (f"Step: default step {default} px (one third of the subset, rounded up; it follows the subset "
                    "until you change the step)")
        else:
            step = self._values["step"]
            head = f"Step: step {step} px ({ORIGIN_TEXT[self.origin('step')]}; the default would be {default} px)"
        if not isinstance(step, int) or step < 1:
            return head + "."
        return f"{head}; subset / step = {size} / {step} = {size / step:.3g} (GPG rule of thumb: 2 to 3)."

    def rows(self) -> list[Row]:
        out = [Row(c.name, c.gpg, ROW_TITLES.get(c.gpg, "K-DIC setting"), c.label, str(self.value(c.name)),
                   ORIGIN_TEXT[self.origin(c.name)] + (f", {FROM_BEFORE}" if c.name in self._carried else ""))
               for c in CONTROLS]
        return sorted(out, key=lambda r: self.row_key(r.gpg))

    def _check_ranges(self) -> None:
        bad = []
        for c in CONTROLS:
            v = self.value(c.name)
            if c.kind == "int" and c.minimum is not None and (not isinstance(v, int) or v < c.minimum):
                if c.name == "strain_window" and not self._values["strain_method"].startswith("PLS"):
                    continue
                bad.append(R.own(f"{c.label} must be a whole number of at least {c.minimum}",
                                 f"you entered {v!r}.", f"Enter {c.minimum} or more (the advisor suggests a step of "
                                 "1/3 to 1/2 of the subset)." if c.name == "step" else f"Enter {c.minimum} or more.",
                                 "Change it in step 3: the settings are checked again at each change, or press "
                                 "Check settings.", c.label))
        if bad:
            raise SettingsRefused(bad)

    def _qoi(self):
        e, method = self._engine, self._values["strain_method"]
        if method == "none":
            return e.QOIProcessing()
        kind, order = ("PLS", int(method[3])) if method.startswith("PLS") else (method, None)
        window = self._values["strain_window"] if kind == "PLS" else None
        return e.QOIProcessing("both", strain_method=e.StrainMethod(kind, order),
                               measure=self._values["strain_measure"], window_points=window)

    def _changes(self) -> dict:
        e, v, b = self._engine, self._values, self._base
        changes = {"interpolant": dataclasses.replace(b.interpolant, degree=v["interpolant_degree"]),
                   "criterion": dataclasses.replace(b.criterion, name=v["criterion"]),
                   "subset": dataclasses.replace(b.subset, size=v["subset_size"], shape=v["subset_shape"]),
                   "shape_function": dataclasses.replace(b.shape_function, family=v["shape_function"]),
                   "qoi": self._qoi()}
        changes["points"] = e.lattice(v["step"]) if self.origin("step") != "default" else None
        return changes

    def build(self):
        """The settings, or SettingsRefused with every reason in words."""
        self._check_ranges()
        origins = {}
        for c in CONTROLS:
            if self.origin(c.name) != "default":
                origins[c.field] = self.origin(c.name)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return dataclasses.replace(self._base, **self._changes(), provenance_of_choice=tuple(origins.items()))
        except (ValueError, TypeError) as exc:
            raise SettingsRefused(R.from_exception(exc)) from None

    def flags(self) -> tuple[str, ...]:
        """The GPG rules of thumb the engine flags for these settings (a flag, never a refusal)."""
        try:
            return tuple(self.build().rule_of_thumb_warnings())
        except SettingsRefused:
            return ()
