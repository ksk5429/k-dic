"""`k-dic report RUN [--floor FLOOR] [--out DIR]`: the run report of a run folder: GPG Tables 6.1 and 6.2, the label
line with the run's scope state, the noise floor bound in A10, the applied settings and the citation (ARCH 4.9, 5.2;
KR-200, KR-225; plan S9 part R, R5).

Provenance: written from KDIC_ARCHITECTURE.md 2.1 rule 7, 4.8 and 4.9 (specification level); R5 by S9 part R from
plans/S8_S9_TRACKS.md R5 over ENG-3's `report.run_report`; no third-party code. A NON-RECORD run (KDIC_MUTANT set,
the fast profile) is refused (KR-201 (b)). Table 6.2's row kdic.acceptance states the acceptance the run applied,
read from its result file's meta (with status and basis), and the configured one of settings.json only beside it,
with the difference named, when they differ (lead ruling 13; `kdic.report.acceptance`, applied in
`report.run_report.build_report`). With no hardware.json, H1, H2 and H9 come from the sealed record of run_info.json
(lead ruling 61 (b); `kdic.report.record_rows`).

`kdic.report_run` reads only run-folder files: settings.json (the configured settings), provenance.json (the
applied settings `settings.effective`, the images and their sha256, the seeds, the record class and profile, and
`inputs.pattern` when R5's amendment records it), hardware.json, result_refresults2.npz (the predicted sigma),
run_info.json (the record's labels and, spec 003, its preprocessing record); the noise floor bound in A10 is the kdic-noise-floor/1 folder given as `--floor`
(`k-dic run --static` writes it beside the run as `<RUN>-noise-floor`, never inside it: lead ruling 53 1.11 (a)).
The scope state is R1's `report.scope.run_scope` against the build's record and scope.json, computed by
`_folder_scope.scope_state` (unit SCOPE-GUARD: the run's analysis profile, the acceptance its result file records,
its code identity and record class), the one computation `folder_scope(run_dir)` shares (re-exported here).

Step I (lead ruling 78 (a), class 7): a report of a RECORD run folder never stops with an exception over what the
folder holds. The image inputs come from provenance.json's `inputs.images` when it has them, otherwise from the run
record (run_info.json's `images`); what could not be read (the images, an entry, run_info.json, the result file) is
stated in the report's Inputs section, a zero-byte result file too (unit SCOPE-FOLDER). ENG-3's two-image rule
applies to analysis runs: a run that records one image is reported with the rule named. A folder whose only image
record is its preprocessing record gets its own section.

Step I (lead ruling 91 (b)): main's report contract holds. The release label is the first line and appears once (the
run's scope state under it), each image's valid-point fraction follows Table 6.2, then the Preprocessing section, and
the scope section ends with the "Scope guard: " line and the citation sentence. `report_run` has an explicit
signature that accepts the window's `progress` and `cancel` and never passes them on.

Lead ruling 118 (a)(1): when the record's diagnostics (diagnostics.json) show a frame whose tests (a) and (b) did not
run because the noise model was S5's single-image estimate, the report states the ruling's crack-detection cost
(`core.discontinuity_sides.CRACK_REDUCED`) among its statements.
"""
from __future__ import annotations

import dataclasses
import json
import re
import sys
import warnings
import zipfile
import zlib
from pathlib import Path

import numpy as np

from kdic.commands._folder_scope import folder_scope, scope_state  # noqa: F401  (folder_scope: SCOPE-LINE's name)
from kdic.hardware import HardwareRecord
from kdic.image.preprocess_errors import PreprocessRefused
from kdic.io.runstore import INDEX, MANIFEST, run_error
from kdic.report.record_rows import hardware_from_record, run_valid_points
from kdic.report.statement import citation_sentence
from kdic.settings import AnalysisSettings, GPGRuleWarning
from kdic.verification import DEV_BUILD, IDENTITY_MISMATCH, load_record, load_scope, scope_guard

COMMAND = "report"
API = ("report_run", "scope_label")   # not "report": kdic.report is the report/ subpackage (ARCH 3)
HELP = "print the run report of a run folder (GPG Tables 6.1 and 6.2, scope state, noise floor, citation)"
EXIT_FAILED, EXIT_REFUSED = 1, 3
RESULT_NPZ = "result_refresults2.npz"
RUN_INFO = "run_info.json"
CANCELLED = "cancelled.json"
# an unfinished folder's state words (`_refuse_unfinished`), which `_folder_scope` also reads (unit SCOPE-FOLDER)
CANCELLED_STATE = "is cancelled (cancelled.json, no manifest)"
ERROR_STATE = "is incomplete (its analysis ended in an error: {reason})"
REASON_MAX = 400          # an error.json reason in ERROR_STATE (unit SCOPE-LINE-2): robust/run.py's bound of a text
CRASH_STATE = "is incomplete (no manifest: a crash or a power cut)"
DIAGNOSTICS = "diagnostics.json"
FROM_PROVENANCE, FROM_RECORD = "provenance.json (inputs.images)", "run_info.json (the run record)"
FALLBACK = ("provenance.json records no image inputs (inputs.images); the images are read from run_info.json (the "
            "run record).")
LEFT_OUT = "the image table is left out, so that no image is given a role it may not have."
PREPROCESSING_ONLY = ("no analysed images are recorded: provenance.json records no inputs.images and run_info.json no "
                      "images; the run folder holds a preprocessing record, whose images are listed in their own "
                      "section.")
SCOPE_CHECK = " (scope check against scope.json: plan S9)"   # main's guard text: plan S9's R1, the Scope state line
_SHA = re.compile(r"[0-9a-f]{64}")
_UNREADABLE = (OSError, ValueError, KeyError, zipfile.BadZipFile, zlib.error)   # zlib.error: damaged compressed data


def error_state(reason: str) -> str:
    """ERROR_STATE of an error.json `reason` as one line: its lines joined by one space, cut to REASON_MAX characters
    (the full reason stays in error.json); `_refuse_unfinished` and `folder_scope` give one text for one folder."""
    return ERROR_STATE.format(reason=" ".join(reason.splitlines())[:REASON_MAX])


class RefusedError(RuntimeError):
    """The run is NON-RECORD and cannot be reported."""


def _read(root: Path, name: str) -> dict:
    path = root / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: {root} is not a K-DIC run folder")
    return json.loads(path.read_text(encoding="utf-8"))


def _refuse_unfinished(root: Path) -> None:
    """A cancelled folder, or one with an index but not the files a report reads, is refused in its state's words
    (CMD-1); a stated error gives its recorded reason (CRIT-3). A folder with none of a run's files stays "not a K-DIC
    run folder" (`_read`)."""
    if not root.is_dir() or (root / MANIFEST).is_file():
        return
    reason = run_error(root)
    if (root / CANCELLED).is_file():
        state = CANCELLED_STATE
    elif reason:
        state = error_state(reason)
    elif (root / INDEX).is_file() and not ((root / "settings.json").is_file() and (root / "provenance.json").is_file()):
        state = CRASH_STATE
    else:
        return                                           # lead ruling 78 (a): what it holds is reported
    raise RefusedError(f"run {root} {state}; k-dic report reports only a complete run; fix: analyse the images again "
                       "into a new folder")


def _refuse_non_record(root: Path, prov: dict) -> None:
    record_block = prov.get("record", {})
    if record_block.get("class") != "RECORD":
        reasons = "; ".join(record_block.get("reasons", [])) or "no record class"
        raise RefusedError(f"run {root} is NON-RECORD ({reasons}); k-dic report refuses it (ARCH 2.1 rule 7)")
    profile = prov.get("environment", {}).get("profile", "reference")
    if profile != "reference":
        raise RefusedError(f"run {root} used the execution profile {profile!r} (fast is never a record); k-dic "
                           "report refuses it (KR-201 (b))")


def _sigma(root: Path):
    path = root / RESULT_NPZ
    if not path.is_file():
        return None
    from kdic.io.schema import load_npz  # noqa: PLC0415
    a = load_npz(path)
    return (a["sigma_u"], a["sigma_v"]) if "sigma_u" in a and "sigma_v" in a else None


def _attached(root: Path, prov: dict, folders: dict) -> tuple:
    if not any(folders.values()):
        return ()
    import hashlib  # noqa: PLC0415
    from kdic.report.attached import sections  # noqa: PLC0415
    run = {"result_digest": prov.get("outputs", {}).get("result_digest"),
           "manifest_sha256": hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
           if (root / "manifest.json").is_file() else None}
    return sections(folders, run)


def _run_info(root: Path) -> tuple[dict | None, str | None]:
    """(run_info.json's content, None), or (None, why it could not be read)."""
    path = root / RUN_INFO
    if not path.is_file():
        return None, f"the run folder has no {RUN_INFO}"
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"{RUN_INFO} could not be read ({exc})"
    return (info, None) if isinstance(info, dict) else (None, f"{RUN_INFO} could not be read (not a JSON object)")


def _entry_fault(row) -> str | None:
    if not isinstance(row, dict):
        return "not a JSON object"
    if not isinstance(row.get("name"), str) or not row["name"]:
        return "no name"
    sha = row.get("sha256")
    if not isinstance(sha, str) or not _SHA.fullmatch(sha):
        return f"sha256 {sha!r} is not 64 lower-case hex"
    frame = row.get("frame")
    if frame is not None and (isinstance(frame, bool) or not isinstance(frame, int)):
        return f"frame {frame!r} is not an integer"
    return None


def _entries(rows, source: str) -> tuple[list, list[str]]:
    """The (name, sha256) pairs of `rows` in frame order, or none and a statement for each entry not read."""
    if not isinstance(rows, list):
        return [], [f"{source} could not be read: not a list", LEFT_OUT]
    bad = [f"image entry {k} of {source} could not be read: {why}"
           for k, why in enumerate(map(_entry_fault, rows)) if why is not None]
    if bad:
        return [], [*bad, LEFT_OUT]
    order = sorted(range(len(rows)), key=lambda k: (k if rows[k].get("frame") is None else rows[k]["frame"], k))
    return [(rows[k]["name"], rows[k]["sha256"]) for k in order], []


def _image_inputs(prov: dict, info: dict | None, info_why: str | None) -> tuple[list, list[str], bool]:
    """(images, statements, preprocessing_only): provenance's inputs.images, else the run record's images (lead
    ruling 78 (a)); with neither, a preprocessing record's own section or the statement of what was not read."""
    inputs = prov.get("inputs") if isinstance(prov.get("inputs"), dict) else {}
    if inputs.get("images"):
        source, rows, notes = FROM_PROVENANCE, inputs["images"], []
    elif info is not None and info.get("images"):
        source, rows, notes = FROM_RECORD, info["images"], [FALLBACK]
    elif ((info or {}).get("preprocess") or {}).get("frames"):
        return [], [PREPROCESSING_ONLY], True
    else:
        why = info_why or f"{RUN_INFO} records no images"
        return [], [f"the image inputs could not be read: provenance.json records no inputs.images, and {why}."], False
    images, bad = _entries(rows, source)
    if len(images) == 1:                                  # ENG-3's two-image rule, for an analysis run
        bad.append(f"{source} records 1 image; an analysis run has the reference image and at least one more "
                   "(ENG-3), so the image record of this run folder is incomplete.")
    return images, notes + bad, False


def _valid_points(root: Path) -> str | None:
    """Lead ruling 61 (b): each image's valid-point fraction, with its marked and unmarked points, then the analysis
    profile and the marks (T8-FLAGS items 3 and 7, the red team's B3; `report.profile_marks`)."""
    from kdic.report.profile_marks import section  # noqa: PLC0415
    valid = run_valid_points(root / RESULT_NPZ)
    return None if valid is None else f"{valid}\n{section(root)}"


def _run_warnings(root: Path) -> list[str]:
    """The run warnings of the result file's meta.labels ([] when the folder records none; FRZ A13, GW-3)."""
    path = root / RESULT_NPZ
    if not path.is_file():
        return []
    with np.load(path, allow_pickle=False) as npz:
        return json.loads(str(npz["meta_json"][()])).get("labels", {}).get("warnings", [])


def _result_parts(root: Path) -> tuple[object, dict | None, str | None, list[str] | None, list[str]]:
    """(sigma, the applied acceptance, the valid-point section, the run warnings, statements): what the result file
    gives, and what of it could not be read."""
    got, notes = {}, []
    reads = (("predicted uncertainty", _sigma), ("acceptance the run applied", _applied_rule),
             ("valid-point fraction of each image", _valid_points), ("run warnings", _run_warnings))
    for what, read in reads:
        try:
            got[what] = read(root)
        except (*_UNREADABLE, EOFError) as exc:          # EOFError: a zero-byte result file (np.load)
            got[what] = None
            notes.append(f"{RESULT_NPZ} could not be read: {exc}; the {what} is not in this report.")
    return (*(got[what] for what, _ in reads), notes)


def _single_image(root: Path) -> tuple[tuple[str, ...], list[str]]:
    """(statements, notes): lead ruling 118 (a)(1)'s crack-detection cost when the record's diagnostics show that a
    frame ran on S5's single-image noise estimate (tests (a) and (b)'s state, DISC2's text or this build's); a folder
    written before S7b has no diagnostics.json and states nothing; one that cannot be read is stated (ruling 78 (a)).
    The test is `report.run_report.crack_statements`, which `report_for_result` shares (lead ruling 122 (a))."""
    from kdic.report.run_report import crack_statements  # noqa: PLC0415
    path = root / DIAGNOSTICS
    if not path.is_file():
        return (), []
    try:
        frames = json.loads(path.read_text(encoding="utf-8"))["discontinuity"]["per_frame"]
        return crack_statements(f["tests_run"] for f in frames), []
    except (*_UNREADABLE, TypeError) as exc:
        return (), [f"{DIAGNOSTICS} could not be read: {exc!r}; whether a frame ran on the single-image noise estimate "
                    "(lead ruling 118 (a)(1)) is not in this report."]


def _guard(record: dict | None, scope: dict | None) -> tuple[str, str]:
    """The "Scope guard: " line and the citation sentence of main's report contract (INT-R4, MUTGAP R12; lead ruling
    91 (b)): `scope_guard` of the loaded record, a matching record's line naming where its scope check stands, and
    `citation_sentence` of the record (with scope.json when there is one)."""
    text = scope_guard(record)
    line = f"Scope guard: {text}" + ("" if text in (DEV_BUILD, IDENTITY_MISMATCH) else SCOPE_CHECK)
    return line, citation_sentence(record) if scope is None else citation_sentence(record, scope)


def report_for_run(run_dir: str | Path, *, floor=None, bias=None, calibration=None, vsg_study=None, gauges=None):
    """The `RunReport` of a complete run folder (markdown and report.json from one object). `floor`: a
    kdic-noise-floor/1 folder bound in A10 (None: not measured). `bias`, `calibration`, `vsg_study`, `gauges`: S8
    output folders attached to the report (kdic-<kind>/1, read through A0's `load_document`; a calibration or gauge
    document must name this run). What the folder does not hold or could not be read is stated, never raised
    (lead ruling 78 (a)); a NON-RECORD run is refused (RefusedError)."""
    from kdic.metrology.floors_io import load_floor  # noqa: PLC0415
    from kdic.report.run_report import build_report, seed_statements  # noqa: PLC0415
    root = Path(run_dir)
    _refuse_unfinished(root)
    configured = _read(root, "settings.json")
    prov = _read(root, "provenance.json")
    _refuse_non_record(root, prov)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)          # the run's own settings: warned when it was made
        ident = AnalysisSettings.from_document(configured)
        applied = AnalysisSettings.from_dict(prov.get("settings", {}).get("effective") or configured["settings"])
    requested = prov.get("settings", {}).get("requested") or configured["settings"]
    info, info_why = _run_info(root)
    images, notes, prep_only = _image_inputs(prov, info, info_why)
    if info_why is not None and info_why != f"the run folder has no {RUN_INFO}":
        notes.append(f"{info_why}: the record's labels, preprocessing record and hardware rows are not in this report.")
    sigma, rule, valid, run_warnings, result_notes = _result_parts(root)
    floor = None if floor is None else load_floor(floor)
    hw_path = root / "hardware.json"
    try:
        hardware = (HardwareRecord.from_json(hw_path) if hw_path.exists()
                    else hardware_from_record((info or {}).get("record")))     # lead ruling 61 (b)
    except TypeError as exc:                             # a hand-written sidecar (CMD-5)
        raise ValueError(f"{hw_path}: {exc}") from exc
    labels = tuple((info or {}).get("labels") or ())[1:]
    prep = None if info is None else info.get("preprocess")   # spec 003: the run's preprocessing (coordination C3)
    record = load_record()
    scope = None if record is None else load_scope()
    state = scope_state(root, prov, applied, rule, record, scope)
    crack, crack_notes = _single_image(root)
    report = build_report(applied, images, floor=floor, hardware=hardware, provenance=prov, sigma=sigma,
                          labels=labels, record=record, scope_state=state, configured=requested, run_settings=ident,
                          attached=_attached(root, prov, {"bias": bias, "calibration": calibration,
                                                          "vsg-study": vsg_study, "gauges": gauges}),
                          preprocess_record=prep, acceptance=rule,   # ruling 13's Table 6.2 row
                          inputs_note=(*notes, *result_notes, *crack_notes), preprocessing_only=prep_only,
                          valid_points=valid, guard=_guard(record, scope))
    seeds = seed_statements(run_warnings or ())                                   # FRZ A13, GW-3
    return dataclasses.replace(report, statements=(*report.statements, *crack, *seeds))   # lead ruling 118 (a)(1)


def _applied_rule(root: Path) -> dict | None:
    """The acceptance the run applied: its result file's meta.acceptance (None when the folder records none)."""
    path = root / RESULT_NPZ
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as npz:
        return json.loads(str(npz["meta_json"][()])).get("acceptance")


def report_run(run_dir: str | Path, *, floor=None, bias=None, calibration=None, vsg_study=None, gauges=None,
               progress=None, cancel=None) -> str:
    """The run report's text (`report_for_run`'s markdown), which the window's "Save report" writes verbatim.
    `progress` and `cancel` are the window's worker keywords (lead ruling 91 (b)): the report is one read of the run
    folder, with no progress to report and no point to stop at, so they are accepted and never passed on."""
    del progress, cancel
    return report_for_run(run_dir, floor=floor, bias=bias, calibration=calibration, vsg_study=vsg_study,
                          gauges=gauges).markdown()


def scope_label(run_dir) -> str:
    """The output label of a run folder (unit SCOPE-LINE; the window's name): the release label and, with a matching
    verification record, the run's scope state (`folder_scope`). One hash of the package: the label reuses
    `folder_scope`'s (`identity.one_identity`, unit SCOPE-LINE-2)."""
    from kdic.identity import one_identity  # noqa: PLC0415
    from kdic.release import output_label  # noqa: PLC0415
    with one_identity():
        return output_label(folder_scope(run_dir))


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help=HELP)
    p.add_argument("run_dir", help="a run folder written by K-DIC")
    p.add_argument("--out", metavar="DIR", help="also write report.md and report.json into DIR (never rewritten)")
    p.add_argument("--floor", metavar="FLOOR", help="a k-dic noise-floor folder (k-dic run --static writes "
                   "<RUN>-noise-floor) bound in GPG row A10")
    for flag, what in (("--bias", "a k-dic bias folder"), ("--calibration", "a k-dic calibrate folder of this run"),
                       ("--vsg-study", "a k-dic vsg-study folder"), ("--gauges", "a k-dic gauges folder of this run")):
        p.add_argument(flag, metavar="DIR", help=f"attach {what} to the report")


def run(args) -> int:
    try:
        report = report_for_run(args.run_dir, floor=args.floor, bias=args.bias, calibration=args.calibration,
                                vsg_study=args.vsg_study, gauges=args.gauges)
        if args.out is not None:
            from kdic.report.run_report import write_report  # noqa: PLC0415
            Path(args.out).mkdir(parents=True, exist_ok=True)
            write_report(args.out, report)
        print(report.markdown())
    except (RefusedError, PreprocessRefused) as exc:     # PreprocessRefused: e.g. no positions_frame (spec 003)
        print(f"k-dic report: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"k-dic report: {exc}", file=sys.stderr)
        return EXIT_FAILED
    return 0
