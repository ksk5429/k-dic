# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The project's scale and settings sections (LR1.0 P7; data-model §1, `project.json`).

The scale section is the typed scale with its source (None without a scale). The settings section is kdic's own
settings document (`AnalysisSettings.to_document()`: schema, settings, settings_id), the training project's format;
`from_document` refuses a document whose settings_id does not match, so an edited section is never used silently.
A form the engine refuses is not written: the section keeps the last settings that could run.

Each of the scale, settings and ROI sections carries the images its value was set with (`sections_saved_with`: the
path and a digest of the image names and sha256s; review round 2 W1b). A section is put back only onto those images:
the same path and the same sha256 for every image. `not_saved_with` says, in words, why a section does not belong to
the images opened.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from kdic_gui.screens.analyse.model.scale import ScaleInput
from kdic_gui.screens.analyse.model.settings_form import SettingsRefused

SCALE_KEYS = ("px_per_mm_x", "px_per_mm_y", "u_x", "u_y", "source")
SECTIONS = ("scale", "settings", "roi")
NAMES = {"scale": "scale", "settings": "settings", "roi": "ROI", "statics": "static images", "runs": "list of runs"}
STAMPS = "sections_saved_with"          # project.json: section -> the images its value was set with (or None)


def scale_section(scale: ScaleInput) -> dict | None:
    """The scale as project.json keeps it; `basis` (a helper's words, RQ7a item 1) only when the scale has one, so a
    typed scale's section is as before."""
    if not scale.given:
        return None
    section = {key: getattr(scale, key) for key in SCALE_KEYS}
    return {**section, "basis": scale.basis} if scale.basis else section


def scale_from(section) -> ScaleInput:
    if section is None:
        return ScaleInput()
    unknown = sorted(set(section) - set(SCALE_KEYS) - {"basis"})
    if unknown:
        raise ValueError(f"the scale section names {', '.join(unknown)}, which this build does not know")
    basis = section.get("basis")
    if basis is not None and not isinstance(basis, str):
        raise ValueError(f"the scale section's basis is a {type(basis).__name__}, not words")
    return ScaleInput(**{key: section.get(key) for key in SCALE_KEYS}, basis=basis)


def settings_section(form) -> dict | None:
    try:
        return form.build().to_document()
    except SettingsRefused:
        return None


def settings_from(engine, section):
    """The settings of a section (None for none); ValueError for an edited or foreign document."""
    return None if section is None else engine.AnalysisSettings.from_document(section)


_UNKNOWN = object()
_forms: dict = {}           # str(Path(path)) -> its resolved form (None: cannot be resolved), while an open ends


def forms(paths) -> dict:
    """On the engine worker: each path's resolved form (None when it cannot be resolved), for `use_forms`."""
    out = {}
    for path in paths:
        try:
            out[str(Path(path))] = Path(path).resolve()
        except (OSError, ValueError):
            out[str(Path(path))] = None
    return out


def use_forms(known: dict) -> None:
    """The forms `same_path` compares instead of resolving on the window's thread while an open ends (lead ruling 100
    (a)(1)); {} when it has ended, so that later comparisons read the disk as before."""
    global _forms
    _forms = dict(known)


def same_path(a, b) -> bool:
    """One file or folder; two equal paths are the same without reading the disk (a run of this project at its end,
    on the GUI thread: SC-010, lead ruling 89 (f)), as are two whose forms the open's worker resolved."""
    if Path(a) == Path(b):
        return True
    fa, fb = _forms.get(str(Path(a)), _UNKNOWN), _forms.get(str(Path(b)), _UNKNOWN)
    if fa is not _UNKNOWN and fb is not _UNKNOWN:
        return fa is not None and fa == fb
    try:
        return Path(a).resolve() == Path(b).resolve()
    except (OSError, ValueError):
        return False


def records_path(doc: dict, path) -> bool:
    """The project has used the input at `path` (any of its inputs)."""
    return any(same_path(entry["path"], path) for entry in doc.get("inputs") or [])


# ---------------------------------------------------------------- the images a value was set with
def images_digest(sha256: dict) -> str:
    """sha256 over the sorted lines "<image name>\\t<its sha256>": the same images give the same digest."""
    text = "\n".join(f"{name}\t{sha}" for name, sha in sorted(dict(sha256).items()))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stamp(path, sha256: dict) -> dict:
    return {"path": str(path), "images_sha256": images_digest(sha256)}


def _is_stamp(value) -> bool:
    return isinstance(value, dict) and isinstance(value.get("path"), str)


def stamps_of(doc: dict) -> dict:
    """The project's `sections_saved_with` ({} when it is missing or damaged: then nothing is put back)."""
    value = doc.get(STAMPS)
    return value if isinstance(value, dict) else {}


def same_images(a: dict | None, b: dict | None) -> bool:
    return (_is_stamp(a) and _is_stamp(b) and same_path(a["path"], b["path"])
            and a.get("images_sha256") == b.get("images_sha256"))


def not_saved_with(doc: dict, section: str, path, sha256: dict) -> str | None:
    """None when `section` was saved with these images (the same path, the same sha256 for every image), else why
    not, in words (a damaged record of the images is a reason too: review round 3 W4)."""
    if doc.get(STAMPS) is not None and not isinstance(doc.get(STAMPS), dict):
        return "the project's record of the images its values were set with is damaged"
    stamps = stamps_of(doc)
    if section not in stamps:
        return "the project does not say which images it was set with"
    saved = stamps[section]
    if saved is None:
        return "set while no images were open"
    if not _is_stamp(saved):
        return "the project's record of the images it was set with is damaged"
    if not same_path(saved["path"], path):
        return f"set while other images were open ({saved['path']})"
    if saved.get("images_sha256") != images_digest(sha256):
        return f"the images at {path} have changed since (other sha256)"
    return None


def listed(names) -> str:
    """"scale", "scale and ROI", "scale, settings and ROI"."""
    words = [NAMES[n] for n in names]
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def was(names) -> str:
    return "was" if len(names) == 1 and names[0] in ("scale", "roi", "runs") else "were"
