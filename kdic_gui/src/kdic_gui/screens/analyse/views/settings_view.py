# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Step 3, scale and settings (T066; FR-015 to FR-018): the typed scale with its source, the settings grouped by the
rows of GPG Table 6.2 with each choice's origin ("default (not justified)" when left unchanged), the engine's
rule-of-thumb flags, the advisor and the static images. LR1.0 P6: number boxes start at the engine's minimums and
commit when editing finishes; the step line gives the step in force and subset / step; every committed change is
checked at once (and by "Check settings") as Run would check it; each row has a Reset to the engine's default."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QSpinBox,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from kdic_gui.screens.analyse.model import refusals as R
from kdic_gui.screens.analyse.model.advisor import AdvisorRefused, advise_table, noise_from_statics
from kdic_gui.screens.analyse.model.scale import SOURCES, ScaleInput, ScaleRefused
from kdic_gui.screens.analyse.model.settings_form import CONTROLS, ROW_TITLES, SettingsForm, SettingsRefused
from kdic_gui.screens.analyse.views.common import RefusalBox, note
from kdic_gui.screens.analyse.views.scale_width import KnownWidthPanel
from kdic_gui.screens.analyse.views.statics_view import StaticsPanel

ADVICE_COLUMNS = ("Subset [px]", "n [px]", "l10% [px]", "MEI [px^2]", "VSG [px]", "GPG flags (never a refusal)")


def _number(text: str) -> float | None:
    text = text.strip().replace(",", ".")
    return float(text) if text else None


def _exact(value: float) -> str:
    """A number as it reads back exactly ("10", not "10.0"; never rounded)."""
    text = repr(float(value))
    return text[:-2] if text.endswith(".0") else text


class SettingsView(QWidget):
    def __init__(self, screen) -> None:
        super().__init__()
        self.screen = screen
        self._widgets: dict[str, QWidget] = {}
        self._origins: dict[str, QLabel] = {}
        self._resets: dict[str, QPushButton] = {}
        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        self._layout = QVBoxLayout(body)
        scroll.setWidget(body)
        outer.addWidget(scroll)
        self._build_scale()
        self._build_settings()
        self.statics = StaticsPanel(screen)
        self._layout.addWidget(self.statics)
        self._build_advisor()
        self._layout.addStretch(1)
        screen.settings_changed.connect(self._load_form)

    # ---------------------------------------------------------------- scale
    def _build_scale(self) -> None:
        box = QGroupBox("Image scale (FR-015)")
        form = QFormLayout(box)
        self.scale_x, self.scale_y, self.scale_u = QLineEdit(), QLineEdit(), QLineEdit()
        self.scale_y.setPlaceholderText("same as x")
        self.scale_u.setPlaceholderText("not known")
        self.scale_source = QComboBox()
        self.scale_source.addItem("(choose the source)", None)
        for key, text in SOURCES.items():
            self.scale_source.addItem(text, key)
        apply_btn = QPushButton("Apply scale")
        apply_btn.clicked.connect(lambda: self.apply_scale(self.scale_x.text(), self.scale_y.text(),
                                                           self.scale_u.text(), self.scale_source.currentData()))
        form.addRow("Scale x [px/mm]", self.scale_x)
        form.addRow("Scale y [px/mm]", self.scale_y)
        form.addRow("Standard uncertainty [px/mm]", self.scale_u)
        form.addRow("Source", self.scale_source)
        form.addRow(apply_btn)
        self.pt1, self.pt2, self.pt_mm = QLineEdit(), QLineEdit(), QLineEdit()
        self.pt1.setPlaceholderText("x, y in px")
        self.pt2.setPlaceholderText("x, y in px")
        two_btn = QPushButton("Apply two-point scale")
        two_btn.clicked.connect(lambda: self.apply_two_points(self.pt1.text(), self.pt2.text(), self.pt_mm.text()))
        form.addRow("Or: point 1 [px]", self.pt1)
        form.addRow("point 2 [px]", self.pt2)
        form.addRow("known distance [mm]", self.pt_mm)
        form.addRow(two_btn)
        self.scale_refusals = RefusalBox("scale_refusals")
        self.width_panel = KnownWidthPanel(self.screen, self._accept_helper, self.scale_refusals)   # RQ7a item 1
        form.addRow(self.width_panel)
        self.scale_text = note(ScaleInput().describe(), "scale_text")
        form.addRow(self.scale_text)
        form.addRow(self.scale_refusals)
        self._layout.addWidget(box)

    def apply_scale(self, x: str, y: str, u: str, source) -> bool:
        if self.screen.refuse_if_busy(self.scale_refusals, "A new scale"):
            return False
        values = []
        for name, text in (("Scale x", x), ("Scale y", y), ("Standard uncertainty", u)):
            try:                                    # the box that is not a number is named (audit GA-7)
                values.append(_number(text))
            except ValueError:
                self.scale_refusals.show_refusals([R.own("the scale is a number in px per mm", f"{name} {text!r} "
                                                         "is not a number.", "Type a number such as 20.5.",
                                                         "Apply again.", name)])
                return False
        try:
            scale = ScaleInput(*values, None, source or None)
            scale.to_kdic(self.screen.engine)
        except ScaleRefused as exc:
            self.scale_refusals.show_refusals([exc.refusal])
            return False
        except ValueError as exc:                   # a number the engine refuses: its own reason
            self.scale_refusals.show_refusals(R.from_exception(exc))
            return False
        self._accept_scale(scale)
        return True

    def _accept_scale(self, scale: ScaleInput) -> None:
        self.screen.session.scale = scale
        self.scale_text.setText(scale.describe())
        self.scale_refusals.clear_refusals()
        self.screen.projects.write_scale()          # the project's scale section (LR1.0 P7)
        self._refresh()

    def _accept_helper(self, scale: ScaleInput) -> None:
        """A helper's scale (the known width): shown in the boxes above, then accepted as a typed one is."""
        self.show_scale(scale)
        self._accept_scale(scale)

    def show_scale(self, scale: ScaleInput) -> None:
        """A restored scale in the boxes and its line (LR1.0 P7); nothing is written."""
        for box, value in ((self.scale_x, scale.px_per_mm_x), (self.scale_y, scale.px_per_mm_y),
                           (self.scale_u, scale.u_x)):
            box.setText("" if value is None else _exact(value))
        self.scale_source.setCurrentIndex(max(self.scale_source.findData(scale.source), 0))
        self.scale_text.setText(scale.describe())
        self.scale_refusals.clear_refusals()

    def apply_two_points(self, p1: str, p2: str, distance_mm: str) -> bool:
        """Two points a known distance apart, read off the reference image (source: fiducials)."""
        if self.screen.refuse_if_busy(self.scale_refusals, "A new scale"):
            return False
        try:
            a = tuple(float(v) for v in p1.replace(" ", "").split(","))
            b = tuple(float(v) for v in p2.replace(" ", "").split(","))
            if len(a) != 2 or len(b) != 2:
                raise ValueError("each point is 'x, y' in px")
            scale = ScaleInput.from_points(a, b, distance_mm=float(distance_mm.replace(",", ".")))
        except ValueError as exc:
            self.scale_refusals.show_refusals([R.own("a two-point scale needs two distinct points and their "
                                                     "distance", f"{exc}.", "Type each point as 'x, y' in px "
                                                     "and the distance in mm.", "Apply again.", "scale")])
            return False
        self._accept_scale(scale)
        return True

    # ---------------------------------------------------------------- settings by GPG row
    def _build_settings(self) -> None:
        box = QGroupBox("Settings by GPG Table 6.2 row (the execution profile is always 'reference')")
        lay = QVBoxLayout(box)
        rows: dict[str, QFormLayout] = {}
        for c in sorted(CONTROLS, key=lambda c: SettingsForm.row_key(c.gpg)):
            if c.gpg not in rows:
                group = QGroupBox(f"{c.gpg}  {ROW_TITLES.get(c.gpg, 'K-DIC setting')}")
                rows[c.gpg] = QFormLayout(group)
                lay.addWidget(group)
            if c.kind == "int":
                w = QSpinBox()
                w.setRange(c.minimum if c.minimum is not None else 0, 9999)
                w.setSingleStep(2 if c.odd else 1)
                w.setKeyboardTracking(False)        # commits on Enter, on leaving the box, or on an arrow
                w.valueChanged.connect(lambda v, n=c.name: self._changed(n, v))
            else:
                w = QComboBox()
                w.addItems([str(x) for x in c.choices])
                w.currentIndexChanged.connect(lambda i, n=c.name, ch=c.choices: self._changed(n, ch[i]))
            origin = QLabel()
            origin.setObjectName(f"origin_{c.name}")
            reset = QPushButton("Reset")
            reset.setObjectName(f"reset_{c.name}")
            reset.setToolTip("Back to the engine's default")
            reset.clicked.connect(lambda _checked=False, n=c.name: self.reset_control(n))
            line = QHBoxLayout()
            for item in (w, reset):
                line.addWidget(item)
            line.addWidget(origin, 1)
            rows[c.gpg].addRow(c.label, line)
            self._widgets[c.name], self._origins[c.name], self._resets[c.name] = w, origin, reset
        self.step_info = note("", "step_info")
        rows["A7"].addRow(self.step_info)
        self.flags = note("", "settings_flags")
        lay.addWidget(self.flags)
        check = QHBoxLayout()
        self.check_button = QPushButton("Check settings")
        self.check_button.clicked.connect(self.check)
        self.check_text = note("", "check_text")
        check.addWidget(self.check_button)
        check.addWidget(self.check_text, 1)
        lay.addLayout(check)
        self.settings_refusals = RefusalBox("settings_refusals")
        lay.addWidget(self.settings_refusals)
        self._layout.addWidget(box)
        self._load_form()

    def _load_form(self) -> None:
        form = self.screen.session.form
        for c in CONTROLS:
            w = self._widgets[c.name]
            w.blockSignals(True)
            if isinstance(w, QSpinBox):
                w.setValue(int(form.value(c.name)))
            else:
                w.setCurrentIndex(list(c.choices).index(form.value(c.name)))
            w.blockSignals(False)
        self._refresh()

    def _changed(self, name: str, value, origin: str = "user") -> None:
        self.screen.session.form.set(name, value, origin=origin)
        self.screen.projects.write_settings()        # the project's settings section (LR1.0 P7)
        self._refresh()
        self.screen.settings_changed.emit()

    def _refresh(self) -> None:
        form = self.screen.session.form
        for row in form.rows():
            self._origins[row.name].setText(row.origin)
            self._resets[row.name].setEnabled(form.origin(row.name) != "default")
        self.step_info.setText(form.step_text())
        flags = form.flags()
        self.flags.setText(("GPG rules of thumb (flags, not refusals): " + "; ".join(flags)) if flags else "")
        self.check()

    def check(self) -> bool:
        """Check the settings with the scale and the ROI as Run will; the reasons, if any, in the refusal box."""
        try:
            self.screen.current_settings()
        except (SettingsRefused, ScaleRefused) as exc:
            self.settings_refusals.show_refusals(getattr(exc, "refusals", None) or [exc.refusal])
            self.check_text.setText("Settings checked: refused (the reasons are below); Run refuses them too.")
            return False
        self.settings_refusals.clear_refusals()
        self.check_text.setText("Settings checked: no refusal.")
        return True

    def set_control(self, name: str, value, origin: str = "user") -> None:
        """Set one control as the member would (tests and the advisor's "Use"): a number box keeps to its range."""
        w = self._widgets[name]
        w.blockSignals(True)
        if isinstance(w, QSpinBox):
            w.setValue(int(value))
            value = w.value()
        else:
            w.setCurrentText(str(value))
        w.blockSignals(False)
        self._changed(name, value, origin)

    def reset_control(self, name: str) -> None:
        """One row back to the engine's default (its Reset button); every box is reloaded, as the step may follow."""
        self.screen.session.form.reset(name)
        self.screen.projects.write_settings()
        self.screen.settings_changed.emit()

    def control(self, name: str) -> QWidget:
        return self._widgets[name]

    def reset_button(self, name: str) -> QPushButton:
        return self._resets[name]

    def origin_text(self, name: str) -> str:
        return self._origins[name].text()

    # ---------------------------------------------------------------- advisor
    def _build_advisor(self) -> None:
        box = QGroupBox("Advisor (FR-017): predicted noise and spatial resolution per subset size")
        lay = QVBoxLayout(box)
        form = QFormLayout()
        self.adv_sizes, self.adv_sigma, self.adv_target = QLineEdit("15,21,25,31,41,51"), QLineEdit(), QLineEdit()
        self.adv_sigma.setPlaceholderText("from the two static images above, or type sigma_d in px")
        self.adv_target.setPlaceholderText("optional, px")
        form.addRow("Candidate sizes [px]", self.adv_sizes)
        form.addRow("Noise sigma_d [px]", self.adv_sigma)
        form.addRow("Target noise n [px]", self.adv_target)
        lay.addLayout(form)
        run = QPushButton("Advise")
        run.clicked.connect(lambda: self.advise(self.adv_sizes.text(), self.adv_sigma.text(), self.adv_target.text()))
        use = QPushButton("Use the selected size")
        use.clicked.connect(self._use_selected)
        line = QHBoxLayout()
        line.addWidget(run)
        line.addWidget(use)
        line.addStretch(1)
        lay.addLayout(line)
        self.advisor_table = QTableWidget(0, len(ADVICE_COLUMNS))
        self.advisor_table.setObjectName("advisor_table")
        self.advisor_table.setHorizontalHeaderLabels(ADVICE_COLUMNS)
        self.advisor_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.advisor_table.setMinimumHeight(160)
        lay.addWidget(self.advisor_table)
        self.advisor_labels = note("", "advisor_labels")
        lay.addWidget(self.advisor_labels)
        self.advisor_refusals = RefusalBox("advisor_refusals")
        lay.addWidget(self.advisor_refusals)
        self._layout.addWidget(box)

    def _advisor_strain(self):
        form = self.screen.session.form
        method = form.value("strain_method")
        if method == "none":
            return None
        return (method, (int(form.value("strain_window")) - 1) // 2 if method.startswith("PLS") else None)

    def advise(self, sizes: str, sigma_d: str, target: str) -> bool:
        if self.screen.refuse_if_busy(self.advisor_refusals, "The advisor"):
            return False
        engine, form = self.screen.engine, self.screen.session.form
        try:
            sigma = _number(sigma_d)
            source = "typed"
            if sigma is None:
                if len(self.screen.session.statics) < 2:
                    raise AdvisorRefused([R.own("the advisor needs a noise estimate", "no sigma_d was typed and "
                                                "fewer than two static images are marked.", "Type sigma_d, or mark "
                                                "two static images of the same set-up.", "Press Advise again.")])
                a, b = self.screen.session.statics[:2]
                noise = noise_from_statics(engine, a, b)
                sigma, source = noise.sigma_d_px, f"from static images {', '.join(noise.sources)}"
            sizes_t = tuple(int(s) for s in sizes.replace(" ", "").split(",") if s)
            table = advise_table(engine, sizes=sizes_t, sigma_d=sigma, target_noise=_number(target),
                                 step=int(form.value("step")), strain=self._advisor_strain(),
                                 shape=form.value("shape_function"))
        except AdvisorRefused as exc:
            self.advisor_refusals.show_refusals(exc.refusals)
            return False
        except ValueError as exc:
            self.advisor_refusals.show_refusals(R.from_exception(exc))
            return False
        self.advisor_refusals.clear_refusals()
        self._fill_advice(table, sigma, source)
        return True

    def _fill_advice(self, table, sigma: float, source: str) -> None:
        self.advisor_table.setRowCount(len(table.rows))
        for r, row in enumerate(table.rows):
            vsg = "" if row.strain_vsg_px is None else str(row.strain_vsg_px)
            cells = (str(row.size), f"{row.n_px:.4g}", f"{row.l10_px:.4g}", f"{row.mei_px2:.4g}", vsg,
                     "; ".join(table.flags.get(row.size, ())) or "none")
            for c, text in enumerate(cells):
                self.advisor_table.setItem(r, c, QTableWidgetItem(text))
        self.advisor_labels.setText(f"Noise sigma_d {sigma:.4g} px ({source}). {table.recommendation} "
                                    f"Labels: {'; '.join(table.labels)}. {table.tradeoff}")

    def _use_selected(self) -> None:
        row = self.advisor_table.currentRow()
        if row >= 0:
            self.use_advised(int(self.advisor_table.item(row, 0).text()))

    def use_advised(self, size: int) -> None:
        self.set_control("subset_size", size, origin="advisor")
