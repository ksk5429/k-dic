"""`kdic.sweep` and `k-dic sweep`: a settings sweep as one call (plan S7b track R1; KR-131 (a), (b); ARCH 6.2).

Provenance: written by the S7b track R1 builder from plans/S7B_TRACKS.md sections 1-3 (public API, rule 6, track R1)
and KDIC_REQUIREMENTS.md KR-131 and KR-202, with spec 003's contract for PREP's entry points
(`specs/003-image-preprocessor/contracts/preprocess_api.md` sections 1-2) (specification level); no third-party code.

Each member of the grid (`core.sweep.sweep_members`) runs through `commands._analyse_run.run` with a
`FrameContext` whose parts are the sweep's `core.sweep.SweepCache`, so members share each pair's "image_pair" and
"noise_tables" entries and a guide only under equal keys (rule 6). Members that differ only in row A9 share one
displacement run; each gets its strain from the strain API (`metrology.strain.strain_for_result`) with its own
settings. A "preprocess" axis applies PREP's `preprocess_series` and `preprocess_settings` per member (the low-pass
applied once, by PREP, never by the engine) to the images and to the static images of its floor. Every refusal
`analyse` makes is made for every member before any run, in `analyse`'s words.

Sweep folder (`out`, never rewritten): one folder per member, `m000`, `m001`, ... in grid order, each holding
member.json and, for a strain member, strain.npz; a member that runs its displacement holds the run folder `run` and,
with static images, the floor run folder `floor`; a member that shares a displacement run names it. sweep.json
(kdic-sweep/1), written last, lists the grid, every member (index, folder, settings_id, run folder, shared lists,
floor link, retained fraction, preprocessing, strain label) and the single-value axes (`core.sweep.scope_document`),
with `release_identity()` (KR-201); member.json (kdic-sweep-member/1) holds the member's entry with its kind,
release and its own settings document (a member that shares a displacement run is recorded with what it ran; lead
ruling 58 1.19 (c)). Both are kinds of the run-folder contract (`validation/contracts/kdic_s7b_outputs.schema.json`; lead ruling
51 1.4 (c)). A cancelled sweep leaves its member folders as they stand and no sweep.json, so the reader
(`read_sweep`) refuses its folder as incomplete (lead ruling 51 1.4 (d) (4)).
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from kdic.commands import _analyse_options, _sweep_run
from kdic.commands import analyse as an
from kdic.core import sweep as core_sweep
from kdic.execution import Execution
from kdic.io.images import ImageSeries
from kdic.io.schema import save_npz
from kdic.metrology import floors
from kdic.metrology import strain as strain_api
from kdic.release import LABEL, release_identity
from kdic.settings import AnalysisSettings, GPGRuleWarning, canonical_json
from kdic.status import Status

COMMAND = "sweep"
API = ("sweep", "SweepResult", "SweepMember")
HELP = ("settings sweep: one run per grid point, sharing pair tables and guides where the keys allow (KR-131); a "
        "study tool: every member runs the strict profile (lead ruling 247 (e)7)")

SWEEP_FILE, MEMBER_FILE, STRAIN_FILE = "sweep.json", "member.json", "strain.npz"
SWEEP_SCHEMA, MEMBER_SCHEMA, STRAIN_SCHEMA = "kdic-sweep/1", "kdic-sweep-member/1", "kdic-sweep-strain/1"
NO_FLOOR = "NO-FLOOR: no static images given"
EXIT_FAILED = 1
ROBUST_OPTIONS = ("--robust, --profile and --keep choose a k-dic analyse run's profile, and a sweep is a study tool: "
                  "every member runs the strict profile (lead ruling 247 (e)7); fix: leave them out, or analyse one "
                  "member's settings with k-dic analyse --profile robust")      # lead ruling 251 (b)8, T8-ENTRY


@dataclass(frozen=True, eq=False)
class FloorLink:
    """A member's noise floor (KR-131 (b), KR-202): the floor run's folder, the floor's settings_id (the member's
    settings as its floor run applies them, which A10 binds to the member's; one stamp, lead ruling 112 (b)(4)), its
    row A10 compliance and the floor report."""

    folder: str | None
    settings_id: str
    compliance: str
    text: str
    report: floors.FloorReport = field(repr=False)

    def to_dict(self, root: Path | None) -> dict:
        folder = None if self.folder is None else _relative(self.folder, root)
        return {"run_folder": folder, "settings_id": self.settings_id}           # the contract's floor link


@dataclass(frozen=True, eq=False)
class SweepMember:
    """One grid point's outcome (plan S7b section 1): its settings and settings_id, the folder of its displacement run
    (None without `out`; shared by members that differ only in row A9), the result, its strain (None without a strain
    QOI), its floor link (or `NO_FLOOR`), the retained (accepted) fraction of its point solutions, and per item
    ("displacement_run", "image_pair", "noise_tables", "guide") the members it shared that item with."""

    settings: AnalysisSettings
    settings_id: str
    run_folder: str | None
    result: Any
    strain: Any
    floor_link: Any
    retained_fraction: float
    shared: Mapping[str, tuple[int, ...]]


@dataclass(frozen=True, eq=False)
class SweepResult:
    """The members in grid order, the grid points they came from, the grid ({axis: values}), the sweep folder (or
    None) and the scope of the single-value axes."""

    members: tuple[SweepMember, ...]
    points: tuple[core_sweep.SweepPoint, ...]
    grid: Mapping[str, tuple]
    folder: str | None
    scope: Mapping[str, Any]


def _relative(path, root: Path | None) -> str:
    p = Path(path)
    return p.as_posix() if root is None else p.relative_to(root).as_posix()


def _write_new(path: Path, text: str) -> None:
    with open(path, "x", encoding="utf-8") as fh:             # never rewritten
        fh.write(text)


def _plain(value):
    if hasattr(value, "to_mapping"):
        return value.to_mapping()
    return json.loads(canonical_json(core_sweep._plain(value)))


def sweep(images, settings: AnalysisSettings | None, grid: Mapping[str, Any], *, roi_mask_image=None, noise=None,
          floor_images=None, execution=None, out=None, export=("npz",), progress=None, cancel=None,
          full_scale=None, floor_noise=None) -> SweepResult:
    """One run per point of `grid` ({settings path: values}, `core.sweep`), on `images` with `settings` as the base.

    floor_images: static images (the floor's reference first) for each member's noise floor at the member's settings
    (KR-202); None: each member's floor link is `NO_FLOOR`. floor_noise: the noise of the floor runs; None: the
    static images' own model, as `k-dic noise-floor` builds it (`floors.floor_noise`; lead ruling 129 (b)); given
    without floor_images it is refused (lead ruling 131 (b) (2)); `noise` is the members'. Other arguments as
    `kdic.analyse`; `out` is a new sweep folder (module docstring), or None (no files). Raises ValueError with every
    refusal before any run, and
    `Cancelled` (the member folders as they stand, no sweep.json) when `cancel` is set."""
    settings = AnalysisSettings() if settings is None else settings
    points = core_sweep.sweep_members(settings, grid)
    if not isinstance(images, (str, Path, np.ndarray, ImageSeries)):
        images = tuple(images)
    if floor_images is not None and not isinstance(floor_images, (str, Path, np.ndarray, ImageSeries)):
        floor_images = tuple(floor_images)
    root = None if out is None else Path(out)
    if root is not None and root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"sweep folder {root} exists and is not empty; results are never rewritten")
    plans = _sweep_run.plans(points, images, floor_images, roi_mask_image)
    found = _sweep_run.refusals(plans, noise, full_scale, out, floor_noise)
    if found:
        raise ValueError("the sweep cannot start:\n- " + "\n- ".join(dict.fromkeys(found)))
    execution = Execution() if execution is None else execution
    runs = _sweep_run.run_members(plans, root, dict(noise=noise, execution=execution, full_scale=full_scale),
                                  export, progress, cancel, floor_noise)
    members = tuple(_member(i, plan, runs) for i, plan in enumerate(plans))
    result = SweepResult(members, points, {k: tuple(v) for k, v in grid.items()},
                         None if root is None else str(root), core_sweep.scope_document())
    if root is not None:
        _write_folders(result, root)
    return result


def _stamp(settings, acceptance):
    """The member's settings as its floor run applied them: the shared floor run's applied acceptance (the PROVISIONAL
    k_acc; the echo differs from the configured settings only there, `accept.echo_settings`), the member's own rest,
    so a member that shares its lead's floor run gets the stamp its own `k-dic noise-floor` would give."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)
        return dataclasses.replace(settings, acceptance=acceptance)


def _member(i: int, plan, runs) -> SweepMember:
    lead = runs.lead[i]
    group = tuple(j for j, lj in enumerate(runs.lead) if lj == lead)
    pooled = runs.cache.shared(lead, runs.served())
    shared = {"displacement_run": tuple(j for j in group if j != i),
              **{k: tuple(sorted((set(v) | ({lead} if lead != i else set())) - {i})) for k, v in pooled.items()}}
    result, s = runs.results[lead], plan.settings
    from kdic.core import gradient_cov  # noqa: PLC0415  (as _sweep_run.leads)
    if result.gradient_cov is not None and not gradient_cov.keeps(s):    # S8 A-H1; lead ruling 105 (c)(4): the
        result = dataclasses.replace(result, gradient_cov=None)             # member's single run keeps no block
    strain = strain_api.strain_for_result(result, s) if s.qoi.has_strain else None
    link: Any = NO_FLOOR
    if lead in runs.floors:
        applied = floors.effective_settings(runs.floors[lead], s).acceptance   # one stamp (lead ruling 112 (b)(4))
        report = floors.floor_from_result(_stamp(s, applied), runs.floors[lead])
        binding = report.binding(s)
        folder = None if runs.folders[lead] is None else str(runs.folders[lead] / "floor")
        link = FloorLink(folder, report.floor.settings_id, binding.compliance, binding.text, report)
    status = np.asarray(result.status)
    run_folder = None if runs.folders[lead] is None else str(runs.folders[lead] / "run")
    return SweepMember(s, s.settings_id, run_folder, result, strain, link,
                       np.count_nonzero(status == Status.CONVERGED) / status.size, shared)


def _strain_arrays(f) -> dict[str, np.ndarray]:
    return {name: np.asarray(getattr(f, name) if hasattr(f, name) else getattr(f.strain, name))
            for name in strain_api.POINT_ARRAYS}


def _entry(i: int, m: SweepMember, point, root: Path) -> dict:
    return {"index": i, "folder": f"m{i:03d}", "settings_id": m.settings_id,
            "run_folder": _relative(m.run_folder, root),
            "shared": {k: list(v) for k, v in m.shared.items()},
            "floor_link": m.floor_link if isinstance(m.floor_link, str) else m.floor_link.to_dict(root),
            "retained_fraction": m.retained_fraction,
            "preprocess": None if point.preprocess is None else _plain(point.preprocess),
            "strain": None if m.strain is None else m.strain.label}


def single_value_axes(scope: Mapping[str, Any]) -> list[dict]:
    """sweep.json's single-value axes (kdic-sweep/1): per axis of `core.sweep.scope_document()` its path, its 1.0
    values and the id of the requirement that adds the others (lead ruling 51 1.4 (c))."""
    return [{"axis": a["path"], "values": list(a["values"]), "requirement": a["requirement"].split(" ", 1)[0]}
            for a in scope["single_value_axes"]]


def _write_folders(result: SweepResult, root: Path) -> None:
    release = release_identity()
    entries = []
    for i, (m, point) in enumerate(zip(result.members, result.points)):
        entry = _entry(i, m, point, root)
        folder = root / entry["folder"]
        folder.mkdir(parents=True, exist_ok=True)
        if m.strain is not None:
            meta = {"schema": STRAIN_SCHEMA, "settings_id": m.settings_id, "label": m.strain.label,
                    "release": release}
            save_npz(folder / STRAIN_FILE, {**_strain_arrays(m.strain), "meta_json": np.array(canonical_json(meta))})
        doc = {"schema": MEMBER_SCHEMA, "release": release, **entry, "settings": m.settings.to_document()}
        _write_new(folder / MEMBER_FILE, json.dumps(doc, indent=1, sort_keys=True))
        entries.append(entry)
    grid = {path: [_plain(v) for v in values] for path, values in result.grid.items()}
    doc = {"schema": SWEEP_SCHEMA, "release": release, "grid": grid, "members": entries,
           "single_value_axes": single_value_axes(result.scope)}
    _write_new(root / SWEEP_FILE, json.dumps(doc, indent=1, sort_keys=True))


def read_sweep(folder) -> dict:
    """sweep.json of a sweep folder (kdic-sweep/1). A folder without it is an incomplete sweep (cancelled, or still
    running) and is refused (lead ruling 51 1.4 (d) (4)); each finished member's run folder stays a run folder."""
    root = Path(folder)
    if not (root / SWEEP_FILE).is_file():
        raise ValueError(f"{root}: sweep incomplete: no sweep.json; fix: run the sweep to its end, or read a finished "
                         "member's run folder on its own")
    doc = json.loads((root / SWEEP_FILE).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != SWEEP_SCHEMA:
        raise ValueError(f"{root / SWEEP_FILE}: not a {SWEEP_SCHEMA} document")
    for place, member in enumerate(doc.get("members") or ()):     # the contract leaves this check to the reader
        if member.get("index") != place:
            raise ValueError(f"{root / SWEEP_FILE}: member {place} has index {member.get('index')}; each member's "
                             "index is its place in members (kdic-sweep-member/1)")
    return doc


# ------------------------------------------------------------------ CLI
def parse_grid(texts) -> dict[str, tuple]:
    """{axis: values} from `--grid AXIS=V1,V2,...` texts: each value as JSON (numbers, true, null), else as text."""
    grid: dict[str, tuple] = {}
    for text in texts or ():
        axis, sep, values = str(text).partition("=")
        tokens = values.split(",")
        if not sep or not axis.strip() or not values or any(not t.strip() for t in tokens):
            raise ValueError(f"--grid {text!r}: give AXIS=V1,V2,... (for example --grid subset=21,31,41); fix: name "
                             "the axis and its values, comma separated")
        axis = axis.strip()
        if axis in grid:
            raise ValueError(f"--grid: the axis {axis!r} is given twice; fix: give each axis once with all its values")
        grid[axis] = tuple(_value(t.strip()) for t in tokens)
    return grid


def _value(token: str):
    try:
        return json.loads(token)
    except ValueError:
        return token


def _preprocess_values(values) -> tuple:
    _sweep_run.prep()                             # the refusal of a build without PREP comes first
    try:
        config = importlib.import_module("kdic.image.preprocess_config")
    except ModuleNotFoundError:
        raise ValueError(_sweep_run.PREP_REFUSAL) from None
    return tuple(config.PreprocessConfig() if v == "identity" else config.load_preprocess_config(v)
                 for v in values)


def add_parser(sub) -> None:
    """`k-dic sweep IMAGES... --out DIR --grid AXIS=V1,V2 [--grid ...] [--floor A B] [analyse options]`: the options
    of `k-dic analyse` (its own parser, so the base settings are made as `analyse` makes them) plus the grid."""
    holder = argparse.ArgumentParser(add_help=False).add_subparsers()
    an.add_parser(holder)
    p = sub.add_parser(COMMAND, help=HELP, description=HELP, parents=[holder.choices[an.COMMAND]],
                       conflict_handler="resolve")
    p.add_argument("--out", required=True, metavar="DIR", help="a new sweep folder (never inside an image folder)")
    p.add_argument("--grid", action="append", required=True, metavar="AXIS=V1,V2",
                   help="a sweep axis and its values, repeatable: subset, step, shape_function, degree, tap_rule, "
                        "k_acc, reference, strain, strain_window, preprocess (identity or a config file), or a "
                        "dotted settings path")
    p.add_argument("--floor", nargs=2, metavar=("A", "B"), help="two static images for each member's noise floor")


def base_settings(args) -> tuple[AnalysisSettings, np.ndarray | None]:
    """The base settings and ROI mask image from the analyse options, as `k-dic analyse` builds them."""
    settings, mask = an._cli_settings(args)
    return _analyse_options.settings_from(args, settings), mask


def run(args) -> int:
    """`k-dic sweep`: 0 on a complete sweep folder, 1 on bad input or a refusal (message on stderr)."""
    from kdic.core.fieldtypes import read_input  # noqa: PLC0415
    from kdic.image import noise_model as nm  # noqa: PLC0415
    try:
        if args.profile is not None or args.keep is not None:     # analyse's options, inherited (unit T8-ENTRY)
            raise ValueError(ROBUST_OPTIONS)
        if args.residual_field:
            raise ValueError("--residual-field: a sweep writes no per-pixel residual; fix: run k-dic analyse with "
                             "--residual-field on the member's settings")
        grid = parse_grid(args.grid)
        if core_sweep.PREPROCESS in grid:
            grid[core_sweep.PREPROCESS] = _preprocess_values(grid[core_sweep.PREPROCESS])
        settings, mask = base_settings(args)
        noise = (nm.build_noise_model(reference_static=[read_input(p) for p in args.static]) if args.static
                 else args.noise_sigma)
        res = sweep(args.images, settings, grid, roi_mask_image=mask, noise=noise, floor_images=args.floor,
                    out=args.out, execution=Execution(threads=args.threads), full_scale=args.full_scale,
                    export=tuple(t.strip() for t in args.export.split(",")))
    except (OSError, ValueError, TypeError) as exc:
        print(f"k-dic sweep: {exc}", file=sys.stderr)
        return EXIT_FAILED
    print(f"{LABEL}\nsweep folder {res.folder}: {len(res.members)} member(s)")
    print("profile strict (k-dic sweep runs every member under the strict profile)")
    for i, m in enumerate(res.members):
        floor = m.floor_link if isinstance(m.floor_link, str) else f"floor {m.floor_link.compliance}"
        print(f"m{i:03d}: settings_id {m.settings_id}; run {m.run_folder}; retained {m.retained_fraction:.6f}; "
              f"{floor}")
    return 0
