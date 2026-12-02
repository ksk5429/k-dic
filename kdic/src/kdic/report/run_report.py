"""The run report core: GPG Tables 6.1 and 6.2 from the run's settings, the build identity, the input images with
their checksums, the chosen reference, the uncertainty (predicted, and measured or "not measured"), the strain
measure, method and VSG, the seeds and the Lab Release label (spec 002 FR-002, FR-008, FR-023, FR-025-FR-028;
KR-113, KR-200, KR-225; D-63a, D-64c, D-64e).

Provenance: written by the Lab Release 1.0 ENG-3 builder from spec 002 and KR-200/113/225 (specification level);
the tables are S1's emitters (`report.gpg_tables`), the identity is `kdic verify show`. No third-party code.

Every number in the report comes from the settings, the result or the floor; the text holds no time stamp, so the
same inputs give byte-identical markdown and JSON. Nothing here claims verified accuracy (FR-026, SC-006).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from kdic.metrology.floors import FloorReport, not_measured
from kdic.image.preprocess_positions import crop_of, full_frame_settings, requested_settings
from kdic.release import label, run_label, verification_status
from kdic.release import label as _release_label   # RunReport's field `label` hides the function in its class body
from kdic.report.acceptance import with_applied
from kdic.report.gpg_tables import (
    DEFAULT_MARK, Row, table61, table61_document, table62, table62_document, to_markdown,
)
from kdic.settings_solve import USED_AMBIGUOUS
from kdic.report.preprocess_section import LENS_NOT, lens_line, preprocessing_section  # noqa: F401 (spec 003)
from kdic.status import Flag
from kdic.verification import show

SCHEMA = "kdic-run-report/1"
MAX_ITER_DEFAULT = 50          # lead ruling 6: the Lab Release 1.0 default; a larger value is stated in the report
MAX_ITER_TEXT = ("max_iter = {n} is above 50 (the Lab Release 1.0 default): wrong matches on low-contrast content "
                 "become possible and may be accepted (lead ruling 6). Above the default cap the Anderson tail can "
                 "also reach fixed points the plain iteration does not (2 of 2000 realisations beyond 3 sigma at cap "
                 "500 in the AUD2-ENGINE study, lead ruling 147)")
APPLIED_HEAD = ("Applied and configured values differ (lead ruling 13); the run used the applied values, and every "
                "number of this report comes from them:")
OUT_OF_PLANE = ("Out-of-plane motion biases 2D DIC: motion towards or away from the camera reads as an in-plane "
                "dilatation (GPG2 Table 2.1; KR-085).")
LENS = LENS_NOT                 # spec 003 FR-017: "Lens distortion is not corrected." without a lens file
PREDICTED_LABEL = "predicted; random part only; bias not included"
REFERENCE_ORIGINS = {"default": "the first image of the series (default)", "user": "chosen by the user"}
NOT_READ = "Reference image: not read from this run folder."
SINGLE_IMAGE_STATE = "not run: single-image noise estimate"    # tests (a) and (b)'s state on that path (S7b-D)
RECORD_IMAGES = ("The images the preprocessing read (its kdic-preprocess/1 record); no analysis of them is recorded "
                 "in this run folder.")
_SHA = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class ImageItem:
    frame: int
    name: str
    sha256: str


@dataclass(frozen=True)
class RunReport:
    settings_id: str
    settings: dict
    identity: str
    labels: tuple[str, ...]
    images: tuple[ImageItem, ...]
    reference: str
    table61: tuple[Row, ...]
    table62: tuple[Row, ...]
    table61_doc: dict
    table62_doc: dict
    predicted: str
    floor: FloorReport
    floor_compliance: str
    strain: str | None
    seeds: tuple[tuple[str, int], ...]
    label: str = field(default_factory=label)
    status: str = field(default_factory=verification_status)
    scope: tuple[str, ...] = (OUT_OF_PLANE, LENS)
    preprocessing: str = ""         # the "## Preprocessing" section (spec 003 FR-023)
    requested: dict | None = None   # a cropped run's settings in the member's form, full-frame pixels (FR-013)
    positions: str = ""             # how `requested` and `settings` relate (a cropped run only)
    scope_state: dict | None = None             # R1's per-run state: {state, text, limitations}
    statements: tuple[str, ...] = ()            # ruling 6's max_iter statement
    applied: tuple[str, ...] = ()               # ruling 13: "path: configured X, applied Y"
    attached: tuple[tuple[str, str], ...] = ()  # (kind, markdown) of S8's attached documents (report.attached)
    inputs_note: tuple[str, ...] = ()           # what the run folder's report could not read (lead ruling 78 (a))
    record_images: tuple[dict, ...] = ()        # a preprocessing-only record's images: frame, name, input_sha256
    release_label: str = field(default_factory=_release_label)  # the first line (FR-002, D-63a; ruling 91 (b))
    run_state: str = ""                         # D-81f's per-run part of `label`, the line under the release label
    valid_points: str = ""                      # a run folder's "## Valid points per image" (lead ruling 61 (b))
    guard: tuple[str, ...] = ()                 # a run folder's "Scope guard: " line and citation sentence

    def _inputs(self) -> str:
        parts = [self.reference]
        if self.inputs_note:
            parts.append("\n".join(f"- {t}" for t in self.inputs_note))
        if self.images:
            parts.append("\n".join(["| Frame | Image | sha256 | Role |", "|---|---|---|---|"] + [
                f"| {i.frame} | {i.name} | {i.sha256} | {'reference' if i.frame == 0 else 'deformed'} |"
                for i in self.images]))
        out = ["## Inputs\n\n" + "\n\n".join(parts)]
        if self.record_images:
            out.append("## Images of the preprocessing record\n\n" + RECORD_IMAGES + "\n\n" + "\n".join(
                ["| Frame | Image | input sha256 |", "|---|---|---|"]
                + [f"| {f['frame']} | {f['name']} | {f['input_sha256']} |" for f in self.record_images]))
        return "\n\n".join(out)

    def _scope_lines(self) -> list[str]:
        lines = [f"- {t}" for t in self.scope]
        if self.scope_state is not None:
            lines += [f"- Scope state: {self.scope_state['text']}"]
            lines += [f"- open limitation: {t}" for t in self.scope_state["limitations"]]
        return lines

    def _settings_head(self) -> str:
        parts = [f"- {t}." for t in self.statements]
        if self.applied:
            parts += [APPLIED_HEAD] + [f"- {t}" for t in self.applied]
        return "\n".join(parts) + "\n\n" if parts else ""

    def markdown(self) -> str:
        """Lead ruling 91 (b): the release label is the first line and appears once, the run's state (D-81f) under
        it; Table 6.2, the valid points, the Preprocessing section and the Scope guard line follow in that order."""
        head = [self.release_label, ""] + ([self.run_state, ""] if self.run_state else [])
        head += ["# K-DIC run report", "", f"Verification status: {self.status}."]
        head += [f"Label: {lab}" for lab in self.labels]
        seeds = [f"- {name}: {value}" for name, value in self.seeds] or \
            ["- not provided (no provenance block was given to the report)"]
        parts = [
            "\n".join(head), "## Build identity (k-dic verify show)\n\n" + self.identity, self._inputs(),
            to_markdown(self.table61, "GPG Table 6.1 (hardware and calibration)", basis_header="GPG status").rstrip(),
            to_markdown(self.table62, "GPG Table 6.2 (analysis)").rstrip(),
            *([self.valid_points.rstrip()] if self.valid_points else []),
            *([self.preprocessing] if self.preprocessing else []),
            "## Uncertainty\n\n" + self.predicted + "\n\n" + self.floor.text(),
        ]
        if self.strain is not None:
            parts.append("## Strain\n\n" + self.strain)
        if self.attached:
            from kdic.report.attached import TITLES  # noqa: PLC0415
            parts += [f"## {TITLES[kind]}\n\n{text}" for kind, text in self.attached]
        shown = self.settings if self.requested is None else self.requested
        note = f"{self.positions}\n\n" if self.positions else ""
        parts += ["\n\n".join(["## Scope of this result\n\n" + "\n".join(self._scope_lines()), *self.guard]),
                  "## Seeds of random choices\n\n" + "\n".join(seeds),
                  f"## Settings (every setting; settings_id {self.settings_id})\n\n" + self._settings_head() + note
                  + "```json\n" + json.dumps(shown, sort_keys=True, indent=1) + "\n```"]
        return "\n\n".join(parts) + "\n"

    def document(self) -> dict:
        f = self.floor
        return {
            "schema": SCHEMA, "label": self.label, "status": self.status, "identity": self.identity,
            "labels": list(self.labels), "images": [asdict(i) for i in self.images], "reference": self.reference,
            "settings_id": self.settings_id, "settings": self.settings, "table61": self.table61_doc,
            "table62": self.table62_doc, "uncertainty": {"predicted": self.predicted},
            "noise_floor": {"state": "measured" if f.measured else "not measured", "text": f.text(),
                            "labels": list(f.labels), "compliance": self.floor_compliance,
                            "floor_id": None if f.floor is None else f.floor.floor_id,
                            "rows": [asdict(r) for r in f.rows()]},
            "strain": self.strain, "seeds": dict(self.seeds), "scope": list(self.scope),
            "scope_state": None if self.scope_state is None else {
                "state": self.scope_state["state"], "text": self.scope_state["text"],
                "limitations": list(self.scope_state["limitations"])},
            "statements": list(self.statements), "applied_and_configured": list(self.applied),
            "attached": dict(self.attached),
            "preprocessing": self.preprocessing,
            **({} if self.requested is None else {"settings_requested": self.requested,
                                                  "positions": self.positions}),
            **({"inputs_note": list(self.inputs_note)} if self.inputs_note else {}),
            **({"preprocessing_record_images": [dict(f) for f in self.record_images]} if self.record_images else {}),
            **({"valid_points": self.valid_points} if self.valid_points else {}),
            **({"scope_guard": list(self.guard)} if self.guard else {}),
        }

    def to_json(self) -> str:
        return json.dumps(self.document(), ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def __getattr__(name: str) -> str:
    """STATUS: the verification status of this build (FR-026), computed on access (kdic.release)."""
    if name == "STATUS":
        return verification_status()
    raise AttributeError(f"module 'kdic.report.run_report' has no attribute {name!r}")


def _images(images: Sequence, *, stated: bool = False) -> tuple[ImageItem, ...]:
    """The images as ImageItem. ENG-3's two-image rule holds for an analysis the caller gives; a run folder's report
    whose inputs are `stated` (lead ruling 78 (a): what it could not read is in its Inputs section) takes fewer."""
    out = []
    for k, item in enumerate(images):
        name, sha = (item.name, item.sha256) if isinstance(item, ImageItem) else item
        if not isinstance(sha, str) or not _SHA.fullmatch(sha):
            raise ValueError(f"image {k} ({name}) needs its sha256 (64 lower-case hex), got {sha!r}")
        out.append(ImageItem(k, Path(str(name)).name, sha))
    if len(out) < 2 and not stated:
        raise ValueError("a run report needs the reference image and at least one more image")
    return tuple(out)


def _record_images(preprocess_record: Mapping | None) -> tuple[dict, ...]:
    frames = (preprocess_record or {}).get("frames") or ()
    return tuple({"frame": f.get("frame", k), "name": f.get("name", "not recorded"),
                  "input_sha256": f.get("input_sha256", "not recorded")} for k, f in enumerate(frames))


def _predicted(sigma) -> str:
    if sigma is None:
        return f"Predicted per-point uncertainty ({PREDICTED_LABEL}): not provided with the result."
    parts = []
    for name, s in zip(("sigma_u", "sigma_v"), sigma):
        a = np.asarray(s, dtype=float)
        good = a[np.isfinite(a)]
        parts.append(f"RMS {name} = {np.sqrt(np.mean(good ** 2)):.6g} px over {good.size} values" if good.size
                     else f"{name}: no valid point")
    return f"Predicted per-point uncertainty ({PREDICTED_LABEL}): " + "; ".join(parts) + "."


def _strain_ok(strain) -> np.ndarray:
    """The points with a strain value, read from the field's own arrays (lead ruling 91 (b)): the finite strain
    values when the field carries them (G7: a StrainField's `strain`, a GridStrain's own exx, eyy, exy), else its
    per-point strain status (0: a strain value; MUTGAP P07-P09's form)."""
    s = getattr(strain, "strain", strain)
    comps = [getattr(s, name, None) for name in ("exx", "eyy", "exy")]
    if any(c is None for c in comps):
        return np.asarray(strain.status) == 0
    return np.logical_and.reduce([np.isfinite(np.asarray(c)) for c in comps])


def _strain(strain) -> str | None:
    if strain is None:
        return None
    ok = _strain_ok(strain)
    reduced, off = (int(np.count_nonzero((np.asarray(strain.flags) & int(bit)).astype(bool) & ok))
                    for bit in (Flag.REDUCED_WINDOW, Flag.OFF_CENTRE_WINDOW))      # T9-PLSWARN (D-199c)
    return (f"{strain.label}. Points with a strain value: {int(ok.sum())} of {ok.size}; with a reduced window "
            f"(REDUCED_WINDOW, actual VSG stored per point): {reduced}; with an off-centre window "
            f"(OFF_CENTRE_WINDOW, a warning mark): {off}; without a strain value (failed point, masked or too few "
            f"neighbours): {ok.size - int(ok.sum())}.")


def _positions(settings, requested) -> str:
    if requested is settings:
        return ""
    x0, y0 = crop_of(settings.image_filtering)[:2]
    return (f"Positions are in full-frame pixels, as given, without the preprocessing and crop operations (the "
            f"results file's parameters.requested); the analysis used them moved by (-{x0}, -{y0}) into the crop, "
            "with every operation of the series (parameters.effective), which settings_id identifies.")


def build_report(settings, images: Sequence, *, floor: FloorReport | None = None, strain=None, hardware=None,
                 provenance: Mapping | None = None, reference_origin: str = "default", sigma=None,
                 labels: Sequence[str] = (), record: dict | None = None, scope_state=None,
                 configured: Mapping | None = None, run_settings=None, attached=(),
                 preprocess_record: Mapping | None = None, saturation_exclusion=None,
                 acceptance: Mapping | None = None, inputs_note: Sequence[str] = (),
                 preprocessing_only: bool = False, valid_points: str | None = None,
                 guard: Sequence[str] = ()) -> RunReport:
    """The report of one run. `images` in run order, frame 0 the reference (D-64e): (name, sha256) pairs or
    ImageItem; `floor` a FloorReport (None: "not measured"); `strain` a StrainField; `sigma` (sigma_u, sigma_v)
    arrays of the predicted uncertainty; `labels` the record's labels (simulated, exploratory, ...).
    `settings` are the applied (effective) settings. `scope_state`: R1's `report.scope.ScopeState` of the run (the
    label line becomes `release.run_label` of it, and the scope section names its state and limitations);
    `configured`: the configured (requested) settings dict, whose differing values are named beside the applied
    ones (lead ruling 13); `run_settings`: the settings whose settings_id identifies the run (its settings.json),
    which name the run and bind the noise floor (A10) when the applied echo differs from them (default `settings`).
    `preprocess_record`: the run's `kdic-preprocess/1` record (spec 003); `saturation_exclusion`: the engine's
    statement of its exclusion of saturated pixels (S7b); `acceptance` the rule the run applied (its result's
    `acceptance` block). Table 6.2's row kdic.acceptance states that rule with its status and basis and the
    configured one (of `run_settings`) beside it when they differ, or, without the block, that the rule is not
    recorded; never the configured value alone (lead ruling 13, `kdic.report.acceptance.with_applied`).
    `inputs_note`: what a run folder's report could not read (lead ruling 78 (a)), stated in the Inputs section; with
    it the images may be fewer than two. `preprocessing_only`: the folder's only image record is its preprocessing
    record, whose images get their own section. `valid_points`: a run folder's "## Valid points per image" section
    (`report.record_rows.run_valid_points`), placed after Table 6.2; `guard`: its "Scope guard: " line and citation
    sentence, placed at the end of the scope section (lead ruling 91 (b): main's report contract)."""
    if reference_origin not in REFERENCE_ORIGINS:
        raise ValueError(f"reference_origin must be one of {tuple(REFERENCE_ORIGINS)}, got {reference_origin!r}")
    items = _images(images, stated=bool(inputs_note))
    floor = floor if floor is not None else not_measured()
    ident = settings if run_settings is None else run_settings
    binding = floor.binding(ident)
    reference = NOT_READ if not items else (
        f"Reference image: {items[0].name} (sha256 {items[0].sha256}), frame 0 of this run, "
        f"{REFERENCE_ORIGINS[reference_origin]}; every result is relative to it "
        f"(reference mode: {settings.reference.gpg_names()[0]}).")
    seeds = tuple(sorted((str(k), int(v)) for k, v in dict((provenance or {}).get("seeds") or {}).items()))
    full = full_frame_settings(settings)                 # spec 003 FR-013: every position in full-frame pixels
    member = requested_settings(settings)                # the member's form, which joins again (T076)
    origin = ident.origin("acceptance")                  # the configured rule is the run's own (its settings.json)
    rows62 = with_applied(table62(full, floor_binding=binding, record=record), ident.acceptance.describe(),
                          DEFAULT_MARK if origin == "default" else origin, acceptance)
    t61 = dict(image_filtering=settings.image_filtering,
               original_shape=(preprocess_record or {}).get("original_shape"))
    lens = lens_line(settings, preprocess_record)
    return RunReport(
        settings_id=ident.settings_id, settings=settings.to_dict(), identity=show(),
        labels=tuple(str(x) for x in labels), images=items, reference=reference,
        table61=table61(hardware, settings.calibration, settings.scale, **t61), table62=rows62,
        table61_doc=table61_document(hardware, settings.calibration, scale=settings.scale, **t61),
        table62_doc=table62_document(ident, rows62=rows62),
        predicted=_predicted(sigma), floor=floor, floor_compliance=binding.compliance, strain=_strain(strain),
        seeds=seeds, scope=(OUT_OF_PLANE, lens or LENS),
        preprocessing=preprocessing_section(settings, preprocess_record, saturation_exclusion=saturation_exclusion,
                                            acceptance=acceptance),
        requested=None if member is settings else member.to_dict(), positions=_positions(settings, member),
        attached=tuple(attached), inputs_note=tuple(str(t) for t in inputs_note),
        record_images=_record_images(preprocess_record) if preprocessing_only else (),
        valid_points=valid_points or "", guard=tuple(str(t) for t in guard),
        **_run_items(settings, scope_state, configured))


def _leaves(d: Mapping, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, Mapping):
            out.update(_leaves(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def _text(v) -> str:
    return v if isinstance(v, str) else json.dumps(v, sort_keys=True)


def applied_differences(configured: Mapping, applied: Mapping) -> tuple[str, ...]:
    """"path: configured X, applied Y" for every settings leaf whose configured and applied values differ."""
    a, b = _leaves(configured), _leaves(applied)
    missing = object()
    return tuple(f"{p}: configured {_text(a.get(p))}, applied {_text(b.get(p))}" for p in sorted(set(a) | set(b))
                 if a.get(p, missing) != b.get(p, missing))


def _run_items(settings, scope_state, configured) -> dict:
    out: dict = {"statements": (MAX_ITER_TEXT.format(n=settings.solver.max_iter),)
                 if settings.solver.max_iter > MAX_ITER_DEFAULT else ()}
    if configured is not None:
        out["applied"] = applied_differences(configured, settings.to_dict())
    if scope_state is not None:
        out["label"] = run_label(scope_state)
        head = label() + "; "                   # run_label is the label, "; " and the run's state (D-81f)
        out["run_state"] = out["label"][len(head):] if out["label"].startswith(head) else out["label"]
        out["scope_state"] = {"state": scope_state.state, "text": scope_state.text,
                              "limitations": tuple(scope_state.limitations)}
    return out


def seed_statements(warnings: Sequence[str]) -> tuple[str, ...]:
    """The run warnings for a seed used although it is ambiguous (`core.field.seed_warnings`; KR-216), stated in the
    report: a flagged last resort is never only on stderr (FRZ A13, GW-3)."""
    return tuple(str(w) for w in warnings if USED_AMBIGUOUS in str(w))


def crack_statements(states) -> tuple[str, ...]:
    """Lead ruling 118 (a)(1): the crack-detection cost (`core.discontinuity_sides.CRACK_REDUCED`, without its full
    stop: a statement is shown with one) when any of `states` (tests_run mappings of the discontinuity diagnostics:
    the run's, a frame's) shows that tests (a) and (b) did not run on S5's single-image noise estimate (DISC2's state
    text or this build's); then also each distinct sentence of lead ruling 123 (a) that a state carries ('crack check
    by the guide not available for K points: the guide reached N of M nodes', lead ruling 125 (c)), in order;
    otherwise none."""
    from kdic.core.discontinuity_sides import CRACK_REDUCED, NOT_SPREAD  # noqa: PLC0415
    states = [str(s["a"]) for s in states]
    if not any(a.startswith(SINGLE_IMAGE_STATE) for a in states):
        return ()
    said = re.compile(re.escape(NOT_SPREAD.format(k="<k>", n="<n>", m="<m>")).replace("<k>", r"\d+")
                      .replace("<n>", r"\d+").replace("<m>", r"\d+"))
    spread = [m.group(0) for a in states for m in said.finditer(a)]
    return (CRACK_REDUCED.rstrip("."), *dict.fromkeys(spread))


def report_for_result(result, settings, **kwargs) -> RunReport:
    """`build_report` for an S7 `DisplacementResult`: its images and checksums, its predicted sigma and the
    acceptance it applied (its `acceptance` block). A result whose diagnostics show S5's single-image noise estimate
    (result.blocks['diagnostics']['discontinuity'], the run's and each frame's tests_run) states lead ruling
    118 (a)(1)'s crack-detection cost among the statements, as a run folder's report does (lead ruling 122 (a)); a
    result without that block (before S7b) states nothing of it."""
    sigma = None
    if result.sigma_u is not None and result.sigma_v is not None:
        sigma = (np.where(result.valid, result.sigma_u, np.nan), np.where(result.valid, result.sigma_v, np.nan))
    kwargs.setdefault("sigma", sigma)
    kwargs.setdefault("acceptance", result.blocks.get("acceptance"))
    report = build_report(settings, list(zip(result.images, result.image_sha256)), **kwargs)
    disc = (result.blocks.get("diagnostics") or {}).get("discontinuity")
    states = () if disc is None else (disc["tests_run"], *(f["tests_run"] for f in disc["per_frame"]))
    seed_notes = seed_statements((result.blocks.get("labels") or {}).get("warnings") or ())
    return replace(report, statements=(*report.statements, *crack_statements(states), *seed_notes))


def write_report(folder: str | Path, report: RunReport) -> tuple[Path, Path]:
    """report.md and report.json in `folder`; an existing report is never rewritten."""
    root = Path(folder)
    paths = (root / "report.md", root / "report.json")
    for path, text in zip(paths, (report.markdown(), report.to_json())):
        with open(path, "x", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return paths
