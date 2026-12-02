"""`kdic.analyse`, `kdic.check_analysis`, `kdic.run_state` and `k-dic analyse`: a displacement field from an image
series, with its run folder (plan S7; ARCH 4.8, 5.1-5.2; spec 002 FR-008, FR-013, FR-018-FR-021, FR-024).

Provenance: written by the S7 interface builder (step I0) and the S7 track C builder from plans/S7_LAB_TRACKS.md
section 1 and KDIC_ARCHITECTURE.md 4.8 and 5 (specification level); no third-party code. A signature change is the
lead's, announced by notes file (kdic/tests/test_s7_interfaces.py pins the signatures, the constants and the CLI
options). The GUI, ENG-3 and S8/S9 call only this module's API and `kdic.export_result`/`load_result`.

Run folder (`out`): index.json (S1 `RunStore`), settings.json (the requested settings: they re-create the run),
guide.npz, result_refresults2.npz (always: the run's canonical record, which `k-dic export` reads) and the other
result files of `export` (RESULT_FILES), provenance.json (S1 `build_provenance`; effective = the settings echo;
guide_key = sha256 of the per-frame keys) and manifest.json, written last: a folder with a manifest is "complete";
one with cancelled.json and no manifest is "cancelled"; any other is "incomplete" (a crash or a power cut, FR-019).
A folder is never rewritten and never lies in an image folder. `image_base`: a portable run (`kdic.io.runstore`).
The refusals before a run are `commands._analyse_checks`' (re-exported here, unit T9-SPLIT); the run itself is
`commands._analyse_run.run` and its run folder `commands._analyse_folder`.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from kdic.commands import _analyse_options, _robust_options
from kdic.commands._analyse_checks import (  # noqa: F401  (moved by T9-SPLIT; read here by their old names)
    _before_seed, _describe, _heldout, _image_refusals, _refusals, _roi_refusals, _roi_sentence)
from kdic.core import field, run_record
from kdic.core.fieldtypes import Cancelled, FieldProgress, read_input
from kdic.execution import Execution
from kdic.io.heldout import HeldOutListError
from kdic.io.runstore import INDEX, MANIFEST, RunStore  # noqa: F401  (RunStore: the run path's, kept importable here)
from kdic.report.acceptance import statement
from kdic.report.gpg_tables import DEFAULT_MARK
from kdic.robust import profile as robust_profile
from kdic.settings import ROI, AnalysisSettings, Reference, ShapeFunction, Subset, band, lattice, line
from kdic.status import Status

if TYPE_CHECKING:
    from kdic.result import DisplacementResult

COMMAND = "analyse"
API = ("analyse", "check_analysis", "run_state", "Cancelled", "FieldProgress")    # the last two: the GUI's facade
HELP = "displacement field of an image series (seeding, guide, dense points; single or incremental reference)"

RUN_STATES = ("complete", "cancelled", "incomplete")
CANCELLED = "cancelled.json"
RESULT_FILES = MappingProxyType({"npz": "result_refresults2.npz", "h5": "result.h5", "csv": "result.csv"})
RUN_FILES = (INDEX, "settings.json", "guide.npz", "diagnostics.json", "diagnostics.npz", "provenance.json",
             MANIFEST)                       # in every complete run folder (the diagnostics: plan S7b's sidecars)
EXIT_FAILED = 1
EXIT_NO_POINT, EXIT_CRASHED = 4, 5           # FR-020 with a complete folder; a crash with crash.json (T8-NS) [prop]
EXIT_INTERRUPTED = 130                       # Ctrl+C: 128 + SIGINT, the shells' convention (T9-CRASH) [prop]


# ------------------------------------------------------------------ refusals before a run (FR-018)
def check_analysis(images, settings: AnalysisSettings | None = None, *, roi_mask_image=None, noise=None,
                   full_scale=None, progress=None, cancel=None) -> list[str]:
    """Every refusal of a run before it starts, as sentences naming rule, cause and fix (FR-018); [] if it can start.

    Refused: held-back test images (lane RAW's guard `kdic.io.heldout`, D-64d, called when it exists, never
    reimplemented); images of different sizes or mixed bit depths (S5 readers); a float image without a finite
    pixel (S6's rule); an ROI too small for one subset (with `core.grid.largest_subset`); the settings this build
    does not run (`core.reference.scope_refusals`): the compat combinations of `core.compat.scope_refusals` (track
    X), `Reference.single(frame != 0)`, non-integer point lists and an explicit guide step above ceil(S / 2)
    (KR-041); no other reference is refused, partitioned, leapfrog and averaged ones included (S7b-2, track R2:
    `core.reference_schedule.refusal` returns None for every `Reference`); and a crop not declared "analysed" (PREP
    T041). Then frame 1 is seeded as the run seeds it (`noise`, `full_scale`, `progress`, `cancel`; lead ruling 60,
    G-7, G-8): an ambiguous seed (KR-216, ruling 11) or no accepted seed where nothing could be accepted (KR-042) is
    refused. Float arrays without full_scale: `analyse`.
    """
    settings = AnalysisSettings() if settings is None else settings
    out, src, seeds_here = _before_seed(images, settings, roi_mask_image, noise, full_scale)
    if not seeds_here:
        return out
    try:
        field.prepare(src.items, settings, roi_mask_image=roi_mask_image, noise=noise, full_scale=full_scale,
                      progress=progress, cancel=cancel)
    except ValueError as exc:                     # seed.AmbiguousSeed, or the pair's own refusal
        return [str(exc)]
    return []


def run_state(folder) -> str:
    """"complete" (manifest.json present), "cancelled" (cancelled.json, no manifest) or "incomplete" (neither)."""
    p = Path(folder)
    if not p.is_dir():
        raise FileNotFoundError(f"no run folder at {p}")
    return "complete" if (p / MANIFEST).is_file() else "cancelled" if (p / CANCELLED).is_file() else "incomplete"


# ------------------------------------------------------------------ the run (plan S7b: commands/_analyse_run.py)
def analyse(images, settings: AnalysisSettings | None = None, *, roi_mask_image=None, noise=None, execution=None,
            out=None, export=("npz",), progress=None, cancel=None, full_scale=None, image_base=None,
            profile=None) -> DisplacementResult:
    """The displacement field of `images` relative to images[0] (the reference the user chose, D-64e).

    images: paths, `kdic.io.images.LoadedImage`s or an S5 `ImageSeries`; settings: `kdic.AnalysisSettings`
    (None: the defaults); roi_mask_image: the mask image of a mask ROI; noise: an S5 `NoiseModel`, sigma_I in GL, or
    None (single-image estimates per pair, flagged); execution: `kdic.Execution`; out: a new run folder, or None (no
    files); export: the result files written into `out` besides result_refresults2.npz, which every run folder holds
    (keys of RESULT_FILES); progress: None or a callable receiving `kdic.core.fieldtypes.FieldProgress`; cancel:
    anything with `is_set()`; a set cancel raises `kdic.core.fieldtypes.Cancelled` within one batch, writes
    cancelled.json and no manifest; full_scale: grey-level full scale of float images; image_base: see the module.
    profile: "strict" or "robust" (None: `kdic.robust.profile.DEFAULT_PROFILE`); "robust" runs `kdic.robust.run`
    (preflight, fallback ladder, a field or a plain sentence for every frame; the result gains blocks["robust"]).

    Returns a `DisplacementResult` (F, P), F = N - 1: u, v (total Lagrangian from image 0, px); sf_dudx ... sf_dvdy
    (single: shape-function gradients; incremental: F_0k - I); zncc, znssd_ratio; status (CONVERGED = converged and
    accepted); flags (RETRY_USED, GUIDE_FAR); iterations; sigma_u, sigma_v, cov_uv (predicted, KR-080; accumulated in
    incremental mode); params (single only); blocks `core.field.RESULT_BLOCKS`. Failed points hold NaN.
    Raises ValueError with every refusal of `check_analysis`, an invalid noise or full scale (before the run folder),
    and `core.run_record.NoPointAccepted` (a ValueError) with the reason when no point is accepted (FR-020). Frame 1
    is seeded before the run folder is written (`core.field.prepare`, reused by the run): an ambiguous seed there, or
    no accepted seed when nothing could then be accepted (`core.seed.NoAcceptedSeed`), refuses the run before it
    starts, writing nothing; an ambiguous seed at a later frame raises `core.seed.AmbiguousSeed` naming the frame and
    leaves the folder incomplete (KR-216; lead ruling 11). Any other end of frame 1's seeding (a cancel, an error)
    writes the folder: cancelled or incomplete. This function runs the strict profile; under the robust profile
    (`commands._analyse_run.run` with a context whose `never_stop` is set; TRAIN8 T8-NS, D-167a) a later-frame
    ambiguous seed no longer stops the run, FR-020 writes the complete folder with refusal.json before it is raised,
    and an error leaves crash.json.
    The body is plan S7b's `commands._analyse_run.run` (I0 item 4).
    A run that started and gave no field raises its own exception (`NoPointAccepted`, `robust.run.RobustRefused`,
    or a crash's), which then carries `plain_sentence`: the sentence `k-dic analyse` prints for it (`end_of_run`;
    unit T8-DEFAULT, MERGE3R's W3), naming `out` when it keeps crash.json; `kdic.api.run_analysis` raises RunRefused
    with the same sentence.
    """
    from kdic.commands import _analyse_run  # noqa: PLC0415  (it imports this module)
    try:
        return _analyse_run.run(images, settings, roi_mask_image=roi_mask_image, noise=noise, execution=execution,
                                out=out, export=export, progress=progress, cancel=cancel, full_scale=full_scale,
                                image_base=image_base, profile=profile)
    except Exception as exc:
        ended = end_of_run(exc, out)                # the folder is named when it keeps crash.json (T8-RUNX2)
        if ended is not None:
            exc.plain_sentence = ended[1]
        say_os_error(exc, out)                      # T9-CRASH: an OSError's own sentence, its type kept
        raise


def say_os_error(exc: BaseException, folder=None) -> None:
    """Give an OSError the sentence `k-dic analyse` and `k-dic run` print for it (`run_record.os_sentence`), as its
    `plain_sentence`, naming `folder` when crash.json there records it; the exception and its type stay as they are
    (unit T9-CRASH: the window says it in these words). Anything else, or one that has a sentence: unchanged."""
    if isinstance(exc, OSError) and getattr(exc, "plain_sentence", None) is None:
        exc.plain_sentence = run_record.os_sentence(exc, folder=folder if run_record.recorded_crash(exc) else None)


def end_of_run(exc: BaseException, folder=None) -> tuple[int, str] | None:
    """(exit code, plain sentence) of a run that started and gave no field, as `k-dic analyse` ends it under the
    robust profile: EXIT_NO_POINT for FR-020 or the robust run's refusal after every fallback (`run_record.no_field`),
    EXIT_CRASHED for an internal error (an exception that is no refusal of the inputs: not an OSError, ValueError,
    TypeError or HeldOutListError, or any exception but an OSError whose crash.json was written; `folder` is named
    then). None otherwise (a refusal of the inputs, a cancel, an error of the system): that exception is raised as it
    is. An OSError is never an internal error, even with crash.json (a full disk while the files are written; unit
    T9-CRASH): it is an error with its path and reason (`say_os_error`)."""
    if run_record.no_field(exc):
        return EXIT_NO_POINT, run_record.plain_sentence(exc)
    crash = run_record.recorded_crash(exc)
    if not isinstance(exc, Exception) or isinstance(exc, OSError) or crash is None and isinstance(
            exc, (Cancelled, ValueError, TypeError, HeldOutListError)):
        return None
    return EXIT_CRASHED, run_record.plain_sentence(exc, folder=None if crash is None else folder)


# ------------------------------------------------------------------ CLI
def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help=HELP, description=HELP)
    p.add_argument("images", nargs="+", help="image files in order; the first is the reference")
    p.add_argument("--out", required=True, metavar="RUN", help="a new run folder (never inside an image folder)")
    p.add_argument("--subset", type=int, default=Subset().size, help="subset size in px (odd)")
    where = p.add_mutually_exclusive_group()
    where.add_argument("--step", type=int, help="lattice step in px (default ceil(S / 3))")
    where.add_argument("--line", type=int, metavar="ROW", help="a line cut along image row ROW, 1 px apart")
    where.add_argument("--band", type=int, nargs=2, metavar=("ROW", "HALF"), help="a band of image rows ROW - HALF to "
                       "ROW + HALF, points 1 px apart in both directions (at row ROW the same numbers as --line ROW; "
                       "lead ruling 170, T7-12)")
    p.add_argument("--shape-function", choices=("affine6", "quadratic12"), default="affine6")
    p.add_argument("--reference", choices=_analyse_options.REFERENCES, default="single")
    roi = p.add_mutually_exclusive_group()
    roi.add_argument("--roi", metavar="X0,Y0,W,H", help="rectangular ROI in px")
    roi.add_argument("--roi-mask", metavar="PNG", help="ROI mask image (non-zero = inside)")
    noise = p.add_mutually_exclusive_group()
    noise.add_argument("--noise-sigma", type=float, metavar="GL", help="image noise sigma_I in grey levels")
    noise.add_argument("--static", nargs="+", metavar="IMAGE",
                       help="every image of a static series (two or more, the first the floor's reference) for the "
                            "noise model, by floors.floor_noise's rule (lead ruling 139 (b)); it takes every "
                            "following image until the next option, so the images to analyse go before it")
    p.add_argument("--full-scale", type=float, metavar="GL", help="grey-level full scale of float images, for "
                   "example 65535 for 16-bit data (integer images carry their own)")
    p.add_argument("--threads", type=int, help="numba threads (the numbers do not depend on it, KR-044)")
    p.add_argument("--export", default="npz", metavar="csv,npz,h5", help="result files to write (comma list)")
    _analyse_options.add(p)                       # plan S7b's options (commands/_analyse_options.py)
    p.add_argument("--image-base", metavar="DIR", help="a portable run: image paths relative to DIR (ruling 73 (a))")
    _robust_options.add(p)                        # --robust, --profile, --keep (TRAIN8 RQ8; D-166, D-167)


def _cli_settings(args) -> tuple[AnalysisSettings, np.ndarray | None]:
    mask, roi = None, None
    if args.roi is not None:
        parts = args.roi.split(",")
        if len(parts) != 4 or not all(t.strip().isdigit() for t in parts):
            raise ValueError(f"--roi must be four non-negative integers X0,Y0,W,H, got {args.roi!r}")
        roi = ROI.rectangle(*(int(t) for t in parts))
    elif args.roi_mask is not None:
        try:                                    # the engine's reader and ROI rule (S7 check 5, CW-5 (b))
            img = read_input(args.roi_mask)
        except ValueError as exc:
            raise ValueError(f"the analysis cannot start:\n- {_roi_sentence(exc)}") from exc
        mask, roi = img.data != 0, ROI.mask(img.info.sha256)
    pts = (lattice(args.step) if args.step is not None else line(args.line) if args.line is not None else
           band(*args.band) if getattr(args, "band", None) is not None else None)
    settings = AnalysisSettings(subset=Subset(args.subset), points=pts, roi=roi,
                                shape_function=ShapeFunction(args.shape_function),
                                reference=Reference.incremental() if args.reference == "incremental" else Reference())
    return settings, mask


def run(args) -> int:
    """`k-dic analyse`: 0 on a complete run folder, 1 on bad input or a refusal (message on stderr). The profile is
    `--profile` (or `--robust`), else the user default, robust (`robust.profile.for_user`; D-167a); the run prints
    it, strict runs too. Under the robust profile (`run_record.goes_on` of the run's context; TRAIN8 T8-NS) also:
    EXIT_NO_POINT when no point was accepted in any frame (FR-020: the folder is complete and holds refusal.json)
    or when the robust run refused the series after every fallback (unit T8-DEFAULT, W3) or refused every photo of
    a repeating dot pattern (D-181d, T9-REPEAT: the folder is complete, `_summary`), and EXIT_CRASHED on an
    internal error (the folder holds crash.json), each with one plain sentence and never a traceback.
    Unit T9-CRASH (G17), under the robust profile: this holds before the run's context exists too (the settings, the
    preprocessing file, the static series' noise analysis: the profile decides there); an OSError is an error of the
    system with its path and reason (EXIT_FAILED, `run_record.os_sentence`), crash.json or not; a run interrupted
    from the keyboard ends with EXIT_INTERRUPTED and one sentence; a fault after the run folder is complete says
    that it is (`beside_complete`). The strict profile ends a refusal of the inputs and an error of the system as
    before T8-NS (EXIT_FAILED, the error's own text); lead ruling 283 (b) (unit T9-CRASH-F): an internal error and an
    interrupt end it too with EXIT_CRASHED or EXIT_INTERRUPTED and one plain sentence, never a traceback (strict
    writes no crash.json, so none is named), and a fault after its run folder is complete says that it is. A strict
    run that ends well prints exactly as before."""
    from kdic.commands import _analyse_run  # noqa: PLC0415  (it imports this module)
    from kdic.metrology import floors, noise_source  # noqa: PLC0415
    context = res = None
    profile = robust_profile.for_user(args.profile)       # no --profile: the user default, robust (D-167a)
    try:
        settings, mask = _cli_settings(args)
        settings = _analyse_options.settings_from(args, settings)
        settings = _robust_options.settings_from(args, settings)          # --keep (RQ8)
        images = args.images
        if args.preprocess is not None:            # the crop only (lead ruling 153 (d)(2)), before any folder
            from kdic.commands import _analyse_preprocess  # noqa: PLC0415
            images, settings, mask = _analyse_preprocess.prepare(args.preprocess, images, settings, mask,
                                                                 static=args.static)
        source = noise_source.static_source(args.static) if args.static else None   # refuses one image; the run
        # records a given noise with the settings it used (ruling 139 (b); a robust run's own, unit T8-ENTRY)
        noise = floors.floor_noise(args.static) if args.static else args.noise_sigma   # the one rule (129 (b))
        context = robust_profile.engine_context(_analyse_options.context_from(args, settings), profile)
        res = _analyse_run.run(images, settings, roi_mask_image=mask, noise=noise, out=args.out,
                               noise_source=source, profile=profile,
                               progress=_robust_options.printer(profile),            # FIX-STATIC (D4)
                               execution=Execution(threads=args.threads),
                               export=tuple(t.strip() for t in args.export.split(",")), full_scale=args.full_scale,
                               context=context, image_base=args.image_base)
        if args.roi_mask is not None:   # only the mask's path and sha256 (lead rulings 112 (b)(5), 118 (b) CW-1)
            from kdic.metrology.run_mask import record_mask  # noqa: PLC0415
            record_mask(args.out, args.roi_mask)
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001  (a sentence and a code, never a traceback)
        goes_on = robust_profile.is_robust(profile) if context is None else run_record.goes_on(context)   # T9-CRASH
        if not goes_on and isinstance(exc, (OSError, ValueError, TypeError, HeldOutListError)):
            print(f"k-dic analyse: {exc}", file=sys.stderr)  # the strict profile: as before T8-NS
            return EXIT_FAILED
        if res is None:                       # strict: an internal error (5) or an interrupt (130); ruling 283 (b)
            code, lines = _ended(exc, args.out)
        else:                                                # after the run: the ROI mask's record (T9-CRASH)
            code, line = beside_complete(exc, args.out, "the ROI mask's record was not made")
            lines = [line]
        for line in lines:
            print(f"k-dic analyse: {line}", file=sys.stderr)
        return code
    try:                                         # either profile (ruling 283 (b)); a good run prints as before
        return _summary(res, settings)
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001  (T9-CRASH: the folder is complete; say so)
        code, line = beside_complete(exc, res.blocks["run_folder"], "its summary was not printed")
        print(f"k-dic analyse: {line}", file=sys.stderr)
        return code


def _ended(exc: BaseException, out) -> tuple[int, list[str]]:
    """(exit code, the lines after "k-dic analyse: ") of a robust run that gave no result, or of a strict run's
    internal error or interrupt (ruling 283 (b): no crash.json, so the folder is not named; see `run`)."""
    if run_record.recorded_refusal(exc) is not None or run_record.no_field(exc):   # FR-020 (refusal.json), or
        return EXIT_NO_POINT, [run_record.plain_sentence(exc)]                     # every fallback refused (W3)
    crash = None if run_record.recorded_crash(exc) is None else out            # the run folder holds crash.json
    if isinstance(exc, KeyboardInterrupt):
        return EXIT_INTERRUPTED, [run_record.plain_sentence(exc, folder=crash)]
    if isinstance(exc, OSError):                             # also with crash.json: an error of the system
        return EXIT_FAILED, [run_record.os_sentence(exc, folder=crash)]
    if crash is not None or not isinstance(exc, (ValueError, TypeError, HeldOutListError)):
        return EXIT_CRASHED, [run_record.plain_sentence(exc, folder=crash)]
    first = [run_record.plain_sentence(exc)] if run_record.seeding_refusal(exc) else []   # frame 1 (ruling 11)
    return EXIT_FAILED, [*first, str(exc)]


def beside_complete(exc: BaseException, folder, what: str) -> tuple[int, str]:
    """(exit code, one sentence) of a fault after the run folder `folder` was complete (unit T9-CRASH; T8-RUNX2's
    MEDIUM 1: never "the run stopped" beside a complete folder): `what` says what was not done ("the noise floor
    beside it was not made"), then why: an error of the system with its path and reason, or of the inputs
    (EXIT_FAILED), an interrupt (EXIT_INTERRUPTED), else an internal error (EXIT_CRASHED)."""
    if isinstance(exc, KeyboardInterrupt):
        code, why = EXIT_INTERRUPTED, "it was interrupted from the keyboard"
    elif isinstance(exc, OSError):
        code, why = EXIT_FAILED, run_record.os_sentence(exc)
    elif isinstance(exc, (ValueError, TypeError, HeldOutListError)):
        code, why = EXIT_FAILED, str(exc)
    else:
        code, why = EXIT_CRASHED, (f"an internal error ({type(exc).__name__}: {exc}); advice: send this sentence "
                                   "with the settings to the developer")
    return code, f"the run folder {folder} is complete, but {what}: {why}"


def every_photo_refused(res) -> str | None:
    """The one plain sentence, as printed, when every photo of the robust run `res` was refused because every match
    on its repeating dot pattern is ambiguous (the author's D-181d, unit T9-REPEAT; `robust.ambiguity.run_refusal`);
    None otherwise, and for a strict run (no robust block). `_summary` prints it; `kdic.run_analysis` ends such a run
    with it and EXIT_NO_POINT, so `k-dic run` and the window say it too (unit T9-INT7)."""
    from kdic.robust import ambiguity  # noqa: PLC0415  (the robust package imports the engine)
    said = ambiguity.run_refusal(res.blocks.get("robust"))
    return None if said is None else f"{said[0].upper()}{said[1:]}."


def _summary(res, settings) -> int:
    """The lines a complete run prints (stdout), its warnings on stderr; 0, or EXIT_NO_POINT and the photos' one
    plain sentence when every photo of a robust run was refused (`every_photo_refused`): the folder is complete."""
    from kdic.commands.report import folder_scope  # noqa: PLC0415
    from kdic.release import output_label  # noqa: PLC0415
    ok =(res.status == Status.CONVERGED).sum(axis=1)
    folder = res.blocks["run_folder"]
    print(f"{output_label(folder_scope(folder))}\nrun folder {folder}: {run_state(folder)}")     # SCOPE-LINE
    print(f"{res.n_frames} frame(s), {res.n_points} points; accepted per frame: {', '.join(map(str, ok.tolist()))}")
    print(f"settings_id {res.blocks['settings']['settings_id']}; result_digest {res.blocks['result_digest']}")
    origin = settings.origin("acceptance")                 # the applied acceptance, never only the configured one
    for line in statement(settings.acceptance.describe(), DEFAULT_MARK if origin == "default" else origin,
                          res.blocks["acceptance"]):       # (lead ruling 13)
        print(f"acceptance {line}")
    for line in _robust_options.report(res, settings) + _robust_options.fields_lines(res):   # RQ8, W5; fields
        print(line)
    for w in res.blocks["labels"].get("warnings", ()):
        if not _robust_options.is_summary(w):
            print(f"k-dic analyse: warning: {w}", file=sys.stderr)
    said = every_photo_refused(res)
    if said is not None:
        print(f"k-dic analyse: {said}", file=sys.stderr)
        return EXIT_NO_POINT
    return 0
