# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Putting a project's saved sections back into the session (LR1.0 P7), the restore half of `ProjectIO`, moved
unchanged from project_io.py when it neared the 400-line limit (lead ruling 41 (d)).

Each section restored is then set with the images it was restored onto; a section declined (not saved with those
images) is said on step 1 with its reason; a damaged section is said and not restored.

Lead ruling 85 (b): a scale or ROI set with other images never goes onto the images opened (`leave_behind`): they
start with none unless their own saved sections came back. A settings value set with other images may stay, marked
"from the previous images" until it is set again; the settings keep no ROI, masks or scale of those images, and
restored settings keep none either (an earlier build saved the training ROI inside a project's settings section).
Lead ruling 88 (c): the static images follow the same rule; added with other images, they are taken off the session
(the project's section is not rewritten, and they are never put back from a project, P7).
The training project's own images are opened through `training_opened`, so that its values count as set with them.
"""
from __future__ import annotations

import dataclasses
import warnings

from kdic_gui.screens.analyse.model import persist
from kdic_gui.screens.analyse.model.project import Project
from kdic_gui.screens.analyse.model.scale import ScaleInput, ScaleRefused
from kdic_gui.screens.analyse.model.settings_form import FROM_BEFORE

AFTER_DECLINE = " Steps 2 and 3 show this session's values instead."


class SectionRestore:
    """Mixed into `ProjectIO`, whose `screen`, `_restoring`, `_set_with`, `_say`, `_held`, `_section` and `_replace`
    it uses."""

    def _restore_scale(self, section, done: list, empty: list, problems: list) -> bool:
        sc = self.screen
        try:
            scale = persist.scale_from(section)
            scale.to_kdic(sc.engine)
        except (ValueError, TypeError, ScaleRefused) as exc:
            problems.append(f"scale not restored ({exc})")
            return False
        sc.session.scale = scale
        sc.settings_view.show_scale(scale)
        (done if scale.given else empty).append(
            "scale" if scale.given else "no scale saved: lengths in px until one is applied in step 3")
        return True

    def _restore_settings(self, section, done: list, empty: list, problems: list) -> bool:
        sc = self.screen
        try:
            settings = persist.settings_from(sc.engine, section)
        except (ValueError, TypeError, KeyError) as exc:
            problems.append(f"settings not restored ({exc}); the settings shown are this session's and are written "
                            "at your next change")
            return False
        if settings is not None:            # the ROI and scale come from their own sections only (ruling 85 (b))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")     # the rule-of-thumb flags are said in step 3, not here
                settings = dataclasses.replace(settings, roi=None, masks=(), scale=None)
        sc.set_settings_base(settings)
        (done if settings is not None else empty).append(
            "settings" if settings is not None else "no settings saved: the engine's defaults")
        return True

    def _restore_roi(self, section, done: list, empty: list, problems: list) -> bool:
        if section is None:
            self.screen.roi_view.clear()
            empty.append("no ROI saved: the whole image is used")
            return True
        try:
            self.screen.roi_view.restore(section)
        except (ValueError, TypeError, KeyError) as exc:
            problems.append(f"ROI not restored ({exc})")
            return False
        done.append("ROI")
        return True

    def restore(self, project: Project, images: dict, *, declined: dict | None = None, doc: dict | None = None) -> dict:
        """The project's sections back into the session, except those `declined` (name -> why: not saved with
        `images`); each value restored is then set with `images`. `doc`: project.json's content with the values a
        refused save left out over it (review round 7 W8; project.doc when None). The outcome in words on step 1,
        returned as the content of the journal line the caller writes."""
        doc = project.doc if doc is None else doc
        declined, done, empty, problems = declined or {}, [], [], []
        self._restoring = True
        try:
            for name in persist.SECTIONS:
                if name in declined:
                    continue
                section = doc.get(name)
                if section is not None and not isinstance(section, dict):
                    problems.append(f"{persist.NAMES[name]} not restored (its section in project.json is damaged: "
                                    f"a {type(section).__name__}, not an object)")
                elif getattr(self, f"_restore_{name}")(section, done, empty, problems):
                    self._set_with[name] = images
        finally:
            self._restoring = False
        by_why: dict[str, list] = {}
        for name, why in declined.items():
            by_why.setdefault(why, []).append(name)
        notes = [f"its saved {persist.listed(n)} {persist.was(n)} not restored: {why}" for why, n in by_why.items()]
        if done:
            head = [f"restored {', '.join(done)}"]
        else:                               # the notes say it when every section was declined
            head = [] if len(declined) == len(persist.SECTIONS) else ["nothing restored"]
        text = f"Project {project.root.name}: " + "; ".join(head + empty + problems + notes) + "."
        self._say(text + (AFTER_DECLINE if declined else ""))
        return {"restored": done, "problems": problems, "not_restored": declined, "input": images["path"]}

    def _restore_if_saved_with(self, project: Project, for_input, sha256: dict) -> dict:
        """A value kept for this root that the session still uses stays, and the open's save writes it (W7); one the
        session has replaced since (another project's) comes back as kept, onto the images it was set with (W8)."""
        held, stamps = self._held.entry(project)
        in_use = [n for n in persist.SECTIONS if n in held and held[n] == self._section(n, project)]
        back = [n for n in persist.SECTIONS if n in held and n not in in_use]
        doc = project.doc
        if back and (doc.get(persist.STAMPS) is None or isinstance(doc.get(persist.STAMPS), dict)):
            doc = {**doc, **{n: held[n] for n in back},
                   persist.STAMPS: {**persist.stamps_of(doc), **{n: stamps.get(n) for n in back}}}
        why = {n: w for n in persist.SECTIONS if (w := persist.not_saved_with(doc, n, for_input, sha256))}
        why.update({n: "set in this session and not saved yet" for n in in_use if n not in why})
        if why:
            self._replace = (project, tuple(why))
        restored = self.restore(project, persist.stamp(for_input, sha256), declined=why, doc=doc)
        returned = [n for n in back if n not in why]
        if returned:
            self._say(f"{self.screen.series_view.project_text.text()} The {persist.listed(returned)} restored "
                      f"{persist.was(returned)} set earlier in this session and not saved in project.json yet.")
        return restored

    # ---------------------------------------------------------------- values set with other images (ruling 85 (b))
    def leave_behind(self, carried: list) -> dict:
        """Of the values set with other images (`carried`), the scale and the ROI are taken off the images opened
        (nothing is written here) and the settings marked as from the previous images; {name: the path of the images
        it was set with} for each value step 1 names."""
        sc, s = self.screen, self.screen.session
        said = {n: self._set_with[n]["path"] for n in carried
                if (n == "scale" and s.scale.given) or (n == "roi" and s.roi is not None)}
        if "statics" in carried:            # they belong to their own set-up (lead ruling 88 (c)); nothing is written
            if s.statics:
                said["statics"] = self._statics_with["path"]
            sc.settings_view.statics.set_statics([], write=False)
            self._statics_with = None
        if "settings" in carried:
            s.form = s.form.carried()
            if s.form.carried_names():
                said["settings"] = self._set_with["settings"]["path"]
        if "scale" in carried:
            s.scale = ScaleInput()
            sc.settings_view.show_scale(s.scale)
        if "roi" in carried:
            sc.roi_view.clear()
        for name in ("scale", "roi"):
            if name in carried:
                self._set_with[name] = None     # no value: it is set with the images opened
        if carried:
            sc.settings_changed.emit()
        return said

    def _say_carried(self, project: Project | None, path, said: dict) -> None:
        joined, self._joined = self._joined, False
        if project is None or not (joined or said):
            return
        text = (f"Project {project.root.name}: the images at {path} are open." if joined
                else self.screen.series_view.project_text.text())
        by_images: dict[str, list] = {}
        for name, images in said.items():
            by_images.setdefault(images, []).append(name)
        for images, names in by_images.items():
            left = [n for n in (*persist.SECTIONS, "statics") if n in names and n != "settings"]
            if left:
                text += (f" The {persist.listed(left)} set with other images (at {images}) {persist.was(left)} not "
                         f"put onto these: they start with no {' and no '.join(persist.NAMES[n] for n in left)}; "
                         "set one in steps 2 and 3 if they need it.")
            if "settings" in names:
                text += (f" The settings in step 3 were set with other images (at {images}) and carried over to these "
                         f"images, each value marked \"{FROM_BEFORE}\": check them; a change made now is saved for "
                         "these images.")
        self._say(text)

    def training_opened(self, project: Project, path, sha256: dict) -> None:
        """The training project with its own images (training_view): its scale only if saved with them, else none;
        its suggested settings and ROI, set next by the training view, count as set with these images."""
        self._take(project)
        images = persist.stamp(path, sha256)
        try:
            saved = persist.not_saved_with(project.doc, "scale", path, sha256) is None
            scale = persist.scale_from(project.doc.get("scale")) if saved else ScaleInput()
        except (ValueError, TypeError):
            scale = ScaleInput()
        self.screen.session.scale = scale
        self.screen.settings_view.show_scale(scale)
        self._set_with = dict.fromkeys(persist.SECTIONS, images)
        if self._statics_with is not None and not persist.same_images(self._statics_with, images):
            self.screen.settings_view.statics.set_statics([], write=False)     # lead ruling 88 (c)
        self._statics_with = images
