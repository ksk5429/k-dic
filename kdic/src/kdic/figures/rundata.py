"""The checked run folder: state, manifest, record class, held-back images, results, both settings, the release
block and the reference image (spec 004 FR-001-FR-003, FR-008, FR-047; contract §3).

Provenance: written by the lane FIG builder from spec 004 and contract §3, on the run-folder layout of int
`commands/analyse.py:9-14` (manifest.json written last; cancelled.json without it) and main's readers (RunStore,
load_npz, validate, result_digest, AnalysisSettings, heldout, read_image); no third-party code. Nothing is written.

The result digest is read from `provenance.json` (`outputs.result_digest`, the engine's digest of its
`DisplacementResult`, int `core/field.py:267`), never recomputed: it covers `params`, which the results file does
not hold, so it cannot be rebuilt from the run folder (measured on the 26 Oct run folders; contract §3's check is
wrong, plans/logs/FIG.md); the manifest's checksums guard the files.

Settings (review R1, B1): the **effective** settings (the results file's `meta.parameters.effective`, whose id is
`meta.provenance.settings_id`) are used for every computation; the **requested** settings (`settings.json`) are only
checked by their own id and against `provenance.json`'s requested id, never against the effective ones.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from kdic.figures.refusals import Refusal, floor_id, refusal
from kdic.io import heldout
from kdic.io.runstore import INDEX, MANIFEST, IndexEntry, run_error, sha256_file
from kdic.io.schema import load_npz, validate
from kdic.settings import AnalysisSettings, GPGRuleWarning

RESULTS = "result_refresults2.npz"
REQUIRED = (INDEX, "settings.json", "provenance.json", RESULTS)
CANCELLED = "cancelled.json"
RUN_INFO = "run_info.json"


class ResultView:
    """The results file's arrays as the object `strain_for_result` and `floor_from_result` read (contract §1.1);
    `images` holds file names only, never the absolute paths the results file keeps (`schema.py:205`)."""

    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self._a = arrays
        self.x, self.y = arrays["x"], arrays["y"]
        self.u, self.v, self.valid = arrays["u"], arrays["v"], np.asarray(arrays["valid"], dtype=bool)
        self.status = arrays.get("status")
        self.flags = arrays.get("flags")
        self.frame_index, self.pair_ref_index = arrays["frame_index"], arrays["pair_ref_index"]
        self.image_sha256 = tuple(str(h) for h in arrays["image_sha256"].tolist())
        self.images = tuple(Path(str(p).replace("\\", "/")).name for p in arrays["images"].tolist())
        for name in ("sigma_u", "sigma_v", "cov_uv", "sf_dudx", "sf_dudy", "sf_dvdx", "sf_dvdy", "zncc"):
            setattr(self, name, arrays.get(name))

    @property
    def n_frames(self) -> int:
        return int(self.frame_index.shape[0])

    @property
    def n_points(self) -> int:
        return int(self.x.shape[0])


@dataclass(frozen=True, eq=False)
class RunData:
    root: Path
    name: str
    arrays: dict[str, np.ndarray]
    meta: dict
    requested: AnalysisSettings
    effective: AnalysisSettings
    provenance: dict
    entries: tuple[IndexEntry, ...]
    manifest_sha256: str
    results_sha256: str
    run_id: str
    result_digest: str
    release: dict
    image_shape: tuple[int, int]               # rows, columns of the full frame (staging.original_shape)
    reference: Any                             # kdic.io.images.LoadedImage or None
    reference_note: str | None
    view: ResultView
    run_info: dict | None
    warnings: tuple[str, ...] = field(default=())

    @property
    def scale(self):
        return self.effective.scale

    @property
    def roi(self) -> dict | None:
        return self.provenance.get("inputs", {}).get("roi")

    @property
    def image_names(self) -> tuple[str, ...]:
        return tuple(e.name for e in self.entries)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _quiet(make):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)
        return make()


def _state(root: Path, name: str, rid) -> list[Refusal]:
    if not root.is_dir() or not any((root / f).is_file() for f in REQUIRED + (MANIFEST, CANCELLED)):
        return [refusal(rid("figures run folder"), f"{name} is not a K-DIC run folder (no manifest.json, "
                        "settings.json or result_refresults2.npz)", subject=name)]
    if (root / MANIFEST).is_file():
        return []
    if (root / CANCELLED).is_file():
        return [refusal(rid("figures run state"), f"{name} is cancelled (cancelled.json, no manifest)", subject=name)]
    reason = run_error(root)                             # the run's own recorded reason (CRIT-3)
    why = f"its analysis ended in an error: {reason}" if reason else "no manifest: a crash or a power cut"
    return [refusal(rid("figures run state"), f"{name} is incomplete ({why})", subject=name)]


def _manifest(root: Path, rid) -> list[Refusal]:
    out = []
    try:
        files = _json(root / MANIFEST).get("files", {})
        files = dict(sorted(files.items()))
    except (ValueError, AttributeError, TypeError):                  # FIG-A7: cut short or damaged
        return [refusal(rid("figures run state"), f"{root.name}'s {MANIFEST} cannot be read (cut short or damaged: "
                        "a crash or a power cut while it was written)", subject=MANIFEST)]
    for rel, sha in files.items():
        p = root / rel
        if not p.is_file():
            out.append(refusal(rid("figures manifest"), f"{rel} is missing (the manifest lists it)", subject=rel))
        elif sha256_file(p) != sha:
            out.append(refusal(rid("figures manifest"), f"{rel} differs from its manifest checksum", subject=rel))
    missing = [f for f in REQUIRED if f not in files]
    if missing:
        out.append(refusal(rid("figures run folder"), f"the manifest does not list {', '.join(missing)}",
                           subject=MANIFEST))
    return out


def _settings(root: Path, meta: dict, prov: dict, rid) -> tuple[list[Refusal], Any, Any]:
    bad = lambda cause: refusal(rid("figures run folder"), cause, subject="settings.json")  # noqa: E731
    try:
        requested = _quiet(lambda: AnalysisSettings.from_document(_json(root / "settings.json")))
    except (ValueError, TypeError, KeyError):
        return [bad("settings.json fails its own settings_id check")], None, None
    out = []
    if requested.settings_id != prov.get("settings", {}).get("settings_id"):
        out.append(bad("the requested settings_id differs from provenance.json's"))
    try:
        effective = _quiet(lambda: AnalysisSettings.from_dict(meta["parameters"]["effective"]))
    except (ValueError, TypeError, KeyError):
        effective = None
    if effective is None or effective.settings_id != meta.get("provenance", {}).get("settings_id"):
        out.append(refusal(rid("figures run folder"), "the results file's settings do not give its own settings_id",
                           subject=RESULTS))
    return out, requested, effective


def _heldout(entries, rid) -> list[Refusal]:
    out = []
    for e in entries:
        try:
            heldout.check_sha256(e.sha256, e.name)
        except heldout.HeldOutImageError:
            out.append(refusal(rid("figures held-back image"), f"image {e.name} is held back for scoring K-DIC "
                               "(D-64d)", subject=e.name))
        except heldout.HeldOutListError:
            out.append(refusal(rid("figures held-back image"), "K-DIC cannot read its list of held-back test images",
                               subject=e.name, fix="Reinstall K-DIC."))
    return out


def _reference(entry: IndexEntry) -> tuple[Any, str | None]:
    from kdic.io.images import read_image  # noqa: PLC0415  (OpenCV and tifffile load on first use)
    note = f"reference image not shown: {entry.name} missing or its checksum differs"
    p = Path(entry.path)
    try:
        if not p.is_file() or sha256_file(p) != entry.sha256:
            return None, note
        img = read_image(p)
    except (OSError, ValueError):
        return None, note
    return (img, None) if img.info.sha256 == entry.sha256 else (None, note)


def _run_info(root: Path, manifest_sha: str) -> tuple[dict | None, list[str]]:
    p = root / RUN_INFO
    if not p.is_file():
        return None, []
    try:
        info = _json(p)
    except ValueError:
        info = {}
    if info.get("manifest_sha256") == manifest_sha:
        return info, []
    return None, [f"{RUN_INFO} is not used: its manifest_sha256 does not match manifest.json"]


def load_run(run_dir, *, floor: bool = False, read_reference: bool = True) -> tuple[RunData | None, list[Refusal]]:
    """The checked run folder, or None with every refusal found (FR-001-FR-003, FR-047); nothing is written."""
    root = Path(run_dir)
    name = root.name
    rid = lambda r: floor_id(r, floor)  # noqa: E731
    out = _state(root, name, rid)
    if out:
        return None, out
    out = _manifest(root, rid)
    if out:
        return None, out
    try:
        from kdic.io.runstore import RunStore  # noqa: PLC0415
        entries = RunStore.open(root).entries
        prov = _json(root / "provenance.json")
    except (ValueError, KeyError, TypeError):
        return None, [refusal(rid("figures run folder"), f"{name} has no readable index.json or provenance.json",
                              subject=name)]
    record = prov.get("record", {})
    if record.get("class") != "RECORD":
        reasons = "; ".join(record.get("reasons", [])) or "no record class"
        return None, [refusal(rid("figures record class"), f"the run is NON-RECORD ({reasons})", subject=name)]
    out = _heldout(entries, rid)
    if out:
        return None, out
    try:
        arrays = load_npz(root / RESULTS)
    except (OSError, ValueError):
        return None, [refusal(rid("figures run folder"), f"{RESULTS} cannot be read", subject=RESULTS)]
    errors = validate(arrays)
    if errors:
        return None, [refusal(rid("figures run folder"), f"{RESULTS} fails kdic-refresults/2: {errors[0]}",
                              subject=RESULTS)]
    meta = json.loads(str(arrays["meta_json"][()]))
    digest = prov.get("outputs", {}).get("result_digest")
    if not isinstance(digest, str) or len(digest) != 64:
        out.append(refusal(rid("figures run folder"), "provenance.json has no result digest",
                           subject="provenance.json"))
    if not {"name", "label", "verification"} <= set(meta.get("release") or {}):
        out.append(refusal(rid("figures run folder"), "the results file has no release block (not made by a Lab "
                           "Release build)", subject=RESULTS))
    found, requested, effective = _settings(root, meta, prov, rid)
    out += found
    if out:
        return None, out
    manifest_sha = sha256_file(root / MANIFEST)
    info, notes = _run_info(root, manifest_sha)
    reference, ref_note = _reference(entries[0]) if read_reference else (None, None)
    shape = tuple(int(s) for s in meta["inputs"]["staging"]["original_shape"])
    return RunData(root, name, arrays, meta, requested, effective, prov, entries, manifest_sha,
                   sha256_file(root / RESULTS), str(prov["run_id"]), digest, dict(meta["release"]), shape,
                   reference, ref_note, ResultView(arrays), info, tuple(notes)), []
