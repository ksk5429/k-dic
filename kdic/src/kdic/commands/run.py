"""`k-dic run IMAGES... --settings FILE --out RUN [--static ...] [--strain ...] [--record DIR]` and `k-dic run
--replay RUN --out NEW` (spec 002 T016; D-83d; plan S9 part R, R6), over the facade's run_analysis and replay_run.

Provenance: I0 stub written by the S8 I0 agent from plans/S8_S9_TRACKS.md sections 1 and 2; the command written by
S9 part R from plans/S8_S9_TRACKS.md R6, spec 002 T016, FR-010, FR-021, FR-027 and contracts/kdic_engine_api.md 10
(specification level); no third-party code. API = (): it declares no facade name (plan section 1).

The run folder is `run_analysis`'s (interface "cli"); the command adds no number and writes nothing inside RUN after
its manifest (ARCH 4.8; lead ruling 53 1.11 (a)). `--static` measures the noise floor of the static images with
exactly the run's settings (its settings.json: the settings it used, which a robust run chooses itself;
`noise_floor`, FR-023) and saves it as kdic-noise-floor/1 (floor.json) in the folder `<RUN>-noise-floor` beside RUN; `--strain` writes the strain of the named method (`kdic.strain`) as
`<RUN>-strain/result_strain.npz`. Each folder's manifest.json, written last, lists its files and names the run by
`run_id` (provenance.json), `result_digest` and the sha256 of RUN's manifest.json; `k-dic report RUN --floor` takes
the floor folder. A used folder (present and not empty) is refused before the run. `--record DIR` names a sealed
record (D-44b): every line of its
SHA256SUMS is checked before the run, a failing file is named and nothing runs (FR-010), and the run record holds the
folder and the sha256 of its SHA256SUMS. `--replay` checks every image's sha256 first and names the image whose
checksum differs (exit 3, nothing runs); otherwise it re-creates the run into NEW and says whether every array equals
the old run's.

`--profile strict|robust` names the analysis profile; without it the run takes the user default, robust
(`robust.profile.for_user`; D-167a, lead ruling 247 (e)7), and prints it, strict runs too. run_info.json records it
("analysis_profile"), and `--replay` re-creates a run under its own recorded profile, so it takes no --profile.

Exit codes (unit T8-RUNX, lead ruling 256 (b)1): 0 a complete run or an identical replay; 1 bad input, an error or a
replay that differs; 3 a refusal before anything ran, with the facade's "Refused, rule ..." sentence; and for a run
that started and gave no field the code its RunRefused carries, which is `k-dic analyse`'s (`commands.analyse`: 4 no
field, FR-020, the robust run's refusal after every fallback, or every photo refused on a repeating dot pattern,
D-181d (unit T9-INT7); 5 an internal error, whose folder keeps crash.json
under the robust profile), with the same one plain sentence. So `k-dic run`, `k-dic analyse` and the window give one
class (complete, refused, error) for the same inputs. No end is a traceback (unit T8-RUNX2, lead ruling 258 (b)2):
an operating-system error is an error with its path and its reason (1), and an internal error ends with 5 and the
plain sentence wherever it is raised, the check before the run included (`api_run._run`), under either profile.
Unit T9-CRASH (G17): an OSError is that error (1) also when the robust run's crash.json records it (a full disk while
the files are written), named in the sentence; a run interrupted from the keyboard ends with 130
(`analyse.EXIT_INTERRUPTED`) and one sentence; and a fault after the run folder is complete (its summary, the noise
floor, the strain, run_info.json) says that the folder is complete and what was not made (`analyse.beside_complete`),
with the code of its cause, never "the run stopped".
"""
from __future__ import annotations

import contextlib
import json
import re
import sys
from pathlib import Path

from kdic.robust.profile import PROFILES, for_user

COMMAND = "run"
API = ()
HELP = "analyse a series into a run folder, or replay a run folder (--replay)"
EXIT_FAILED, EXIT_REFUSED = 1, 3
STRAIN_METHODS = ("WG", "CD", "PLS1", "PLS3")
FLOOR_SUFFIX, STRAIN_SUFFIX, STRAIN_FILE = "-noise-floor", "-strain", "result_strain.npz"
_SUMS_LINE = re.compile(r"([0-9a-f]{64}) [ *](.+)")


class _Refused(ValueError):
    """The command refuses its input before anything runs (exit 3)."""


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help=HELP, description=HELP)
    p.add_argument("images", nargs="*", help="image files in order; the first is the reference")
    p.add_argument("--settings", metavar="SETTINGS.json", help="a kdic-settings document (a run's settings.json)")
    p.add_argument("--out", required=True, metavar="RUN", help="a new run folder (never inside an image folder)")
    p.add_argument("--static", nargs="+", metavar="IMG",
                   help="static images for the noise floor (two or more), saved beside RUN as <RUN>-noise-floor")
    p.add_argument("--strain", choices=STRAIN_METHODS,
                   help="strain method (GPG App. C) of the strain saved beside RUN as <RUN>-strain")
    p.add_argument("--record", metavar="DIR", help="the sealed record the images come from (its SHA256SUMS is checked)")
    p.add_argument("--export", default="npz", metavar="csv,npz,h5", help="result files to write (comma list)")
    p.add_argument("--threads", type=int, help="numba threads (the numbers do not depend on it, KR-044)")
    p.add_argument("--replay", metavar="RUN", help="re-create this run folder into --out (FR-027)")
    p.add_argument("--profile", choices=PROFILES, help="the analysis profile by name; without it the robust profile, "
                   "the default; --profile strict: the strict profile of before (a replay takes the run's own)")


def _strain_method(name: str):
    from kdic.settings import StrainMethod  # noqa: PLC0415
    return StrainMethod("PLS", int(name[3:])) if name.startswith("PLS") else StrainMethod(name)


def _sealed_record(folder: str) -> dict:
    """{"folder", "sha256sums_sha256"} of a sealed record whose every SHA256SUMS line checks (FR-010)."""
    from kdic.io.runstore import sha256_file  # noqa: PLC0415
    root = Path(folder).resolve()
    sums = root / "SHA256SUMS"
    if not sums.is_file():
        raise _Refused(f"{root} has no SHA256SUMS, so it is not a sealed record (D-44b); fix: name the record folder")
    for k, line in enumerate(sums.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        m = _SUMS_LINE.fullmatch(line)
        if m is None:
            raise _Refused(f"sealed record {root}: SHA256SUMS line {k} is not a sha256 line")
        path = root / m.group(2)
        if not path.is_file() or sha256_file(path) != m.group(1):
            raise _Refused(f"sealed record {root}: the file whose checksum differs: {m.group(2)}; nothing runs "
                           "(FR-010)")
    return {"folder": str(root), "sha256sums_sha256": sha256_file(sums)}


def _settings(path: str | None):
    from kdic.settings import AnalysisSettings  # noqa: PLC0415
    if path is None:
        raise ValueError("a run needs --settings SETTINGS.json (a kdic-settings document)")
    return AnalysisSettings.from_document(json.loads(Path(path).read_text(encoding="utf-8")))


def _check_strain(settings, method: str) -> None:
    """--strain names the method of the settings' QOI (GPG row A9); it never changes the settings or their id."""
    qoi = settings.qoi
    if not qoi.has_strain:
        raise ValueError(f"--strain {method} needs settings whose QOI names that strain method (GPG row A9); these "
                         "settings have a displacement-only QOI")
    if qoi.strain_method != _strain_method(method):
        named = qoi.strain_method.kind + ("" if qoi.strain_method.order is None else str(qoi.strain_method.order))
        raise ValueError(f"--strain {method} differs from the settings' strain method {named} (GPG row A9)")


def _check_strain_scales(settings) -> None:
    """Lead ruling 25 (l): --strain computes strain, which unequal x and y image scales refuse; the refusal comes
    before anything runs, in the strain API's words. --static alone runs: its floor keeps u and v and labels the
    strain refusal (floors.floor_from_result; ruling 105 (b) (3))."""
    from kdic.metrology.vsg import UnequalScalesError, check_equal_scales  # noqa: PLC0415
    try:
        check_equal_scales(settings.scale)
    except UnequalScalesError as exc:
        raise _Refused(f"nothing runs: {exc}") from exc


def beside(run: Path, suffix: str) -> Path:
    """`<RUN><suffix>`: an output folder beside the run folder, never inside it."""
    run = Path(run)
    return run.parent / f"{run.name}{suffix}"


def _refuse_used(folder: Path) -> None:
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise _Refused(f"{folder} exists and is not empty; nothing runs; fix: move it, or give another --out (an "
                       "output folder is never rewritten)")


def _run_block(run: Path, result) -> dict:
    """The run an output folder is derived from: run_id, result_digest and the sha256 of RUN's manifest.json."""
    from kdic.io.runstore import MANIFEST, sha256_file  # noqa: PLC0415
    prov = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
    return {"run_id": prov["run_id"], "result_digest": result.blocks["result_digest"],
            "manifest_sha256": sha256_file(run / MANIFEST)}


def _seal(folder: Path, run_block: dict) -> None:
    """manifest.json, written last: the sha256 of every other file of the folder and the run it names."""
    import hashlib  # noqa: PLC0415
    from kdic.metrology.floors_io import MANIFEST  # noqa: PLC0415
    files = {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(folder.rglob("*")) if p.is_file() and p.name != MANIFEST}
    with open(folder / MANIFEST, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"files": files, "run": run_block}, indent=1, sort_keys=True) + "\n")


def _write_floor(report, folder: Path, run_block: dict) -> Path:
    from kdic.metrology.floors_io import FILES, check_document, dumps, floor_document, new_folder  # noqa: PLC0415
    doc = floor_document(report)
    errors = check_document("noise-floor", doc)
    if errors:
        raise ValueError("refusing to write a floor that breaks kdic-noise-floor/1: " + "; ".join(errors))
    new_folder(folder)
    (folder / FILES["noise-floor"]).write_text(dumps(doc), encoding="utf-8", newline="\n")
    _seal(folder, run_block)
    return folder


def _write_strain(result, settings, method: str, folder: Path, run_block: dict) -> Path:
    import dataclasses  # noqa: PLC0415

    from kdic.api_run import strain  # noqa: PLC0415
    from kdic.io.export import export_result  # noqa: PLC0415
    from kdic.metrology.floors_io import new_folder  # noqa: PLC0415
    s = strain(result, _strain_method(method), measure=settings.qoi.measure,
               window_points=settings.qoi.window_points)
    new_folder(folder)
    # the strain field's own flags (REDUCED_WINDOW, OFF_CENTRE_WINDOW), never the displacement's, as `k-dic strain`
    # writes them (commands/strain.py _write_record); T9-PLSREAD, lead ruling 301 (f)
    export_result(dataclasses.replace(result, flags=s.flags), folder / STRAIN_FILE, "npz", strain=s)
    _seal(folder, run_block)
    return folder


def _print_scales_refusal(labels) -> None:
    """Say that the floor's strain parts were refused under unequal scales (ruling 105 (b) (3))."""
    from kdic.metrology.vsg import EQUAL_SCALES  # noqa: PLC0415
    for lab in labels:
        if EQUAL_SCALES in lab:
            print(f"noise floor: {lab}")


def _analyse(args) -> int:
    import kdic.api_run as api_run  # noqa: PLC0415  (by full name: lead rulings 60 (e), 91 (f))
    from kdic.execution import Execution  # noqa: PLC0415
    if not args.images:
        raise ValueError("a run needs its images (the first is the reference), or --replay RUN")
    if args.static is not None and len(args.static) < 2:
        raise ValueError("--static needs two or more static images (one image gives no floor, FR-023)")
    settings = _settings(args.settings)
    if args.strain is not None:
        _check_strain(settings, args.strain)
    if args.strain is not None:
        _check_strain_scales(settings)
    out = Path(args.out)
    floor_dir, strain_dir = beside(out, FLOOR_SUFFIX), beside(out, STRAIN_SUFFIX)
    for folder, asked in ((floor_dir, args.static), (strain_dir, args.strain)):
        if asked is not None:
            _refuse_used(folder)
    record = None if args.record is None else _sealed_record(args.record)
    execution = Execution(threads=args.threads)
    profile = for_user(args.profile)                     # no --profile: the user default, robust (D-167a)
    fresh = not _complete(out)                           # a used --out is the check's refusal (exit 3)
    try:
        res = api_run.run_analysis(args.images, settings, out=out, execution=execution, record=record,
                                   interface="cli", export=tuple(t.strip() for t in args.export.split(",")),
                                   profile=profile)
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001
        if fresh and _complete(out) and getattr(exc, "exit_code", None) is None:   # run_info.json, written after
            raise _Beside(exc, "its run record (run_info.json) was not made") from exc   # the manifest (T9-CRASH)
        raise
    from kdic.commands.analyse import run_state  # noqa: PLC0415
    from kdic.commands.report import folder_scope  # noqa: PLC0415
    from kdic.release import output_label  # noqa: PLC0415
    with _beside("its summary was not printed"):          # the folder is complete from here (T9-CRASH)
        print(f"{output_label(folder_scope(out))}\nrun folder {out}: {run_state(out)}")     # SCOPE-LINE
        used = _settings(str(out / "settings.json"))    # the settings the run used (a robust run chooses its own)
        print(f"settings_id {used.settings_id}; result_digest {res.blocks['result_digest']}")
        print(f"profile {profile}")
        if "robust" in res.blocks:                       # what the robust profile filled (MERGE3R's W5; its record)
            from kdic.commands._robust_options import filled_lines  # noqa: PLC0415
            for line in filled_lines(res, settings):
                print(line)
        run_block = _run_block(out, res)
    if args.static is not None:
        with _beside("the noise floor beside it was not made"):
            floor = api_run.noise_floor(args.static, used, execution=execution)    # A10 binds it to the run's
            print(f"noise floor: {_write_floor(floor.report, floor_dir, run_block)} ({floor.status})")   # settings
            _print_scales_refusal(floor.report.labels)
    if args.strain is not None:
        with _beside("the strain beside it was not made"):
            print(f"strain {args.strain}: {_write_strain(res, settings, args.strain, strain_dir, run_block)}")
    return 0


class _Beside(Exception):
    """A fault after the run folder was complete (unit T9-CRASH): `exc` is the fault, `what` what was not made."""

    def __init__(self, exc: BaseException, what: str) -> None:
        super().__init__(str(exc))
        self.exc, self.what = exc, what


@contextlib.contextmanager
def _beside(what: str):
    try:
        yield
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001  (said by `run`, with its cause's code)
        raise _Beside(exc, what) from exc


def _replay(args) -> int:
    from kdic.api_run import replay_run  # noqa: PLC0415
    if args.images or args.settings or args.static or args.strain or args.record or args.profile:
        raise ValueError("--replay takes only the run folder and --out; the images, settings and profile are the "
                         "run's own")
    rep = replay_run(args.replay, out=args.out)
    if rep.missing_or_changed:
        raise _Refused(f"the image whose checksum differs: {', '.join(rep.missing_or_changed)}; nothing ran (FR-027)")
    if rep.identical:
        print(f"replay {args.out}: identical (every array and the result_digest equal those of {args.replay})")
        return 0
    print(f"replay {args.out}: differs from {args.replay} in {', '.join(rep.differing)}")
    return EXIT_FAILED


def _os_sentence(exc: OSError) -> str:
    """The plain sentence of an operating-system error: the facade's, when it gave one (it names crash.json when
    that records the error), else `run_record.os_sentence` (moved there from here by unit T9-CRASH)."""
    from kdic.core.run_record import os_sentence  # noqa: PLC0415
    return getattr(exc, "plain_sentence", None) or os_sentence(exc)


def _complete(folder: Path) -> bool:
    """Whether `folder` holds a run folder's manifest (False when it cannot be read)."""
    from kdic.io.runstore import MANIFEST  # noqa: PLC0415
    try:
        return (Path(folder) / MANIFEST).is_file()
    except OSError:
        return False


def run(args) -> int:
    """`k-dic run`: 0 on a complete run (or an identical replay), 1 on bad input, an error or a replay that differs,
    3 on a refusal before anything ran (the facade's refusals, a sealed record or an image whose checksum fails).
    A run that started and gave no field ends with the exit code and the plain sentence its RunRefused carries
    (`k-dic analyse`'s 4 or 5: an error, never "Refused"; see the module). It never ends in a traceback (unit
    T8-RUNX2): every OSError is an error with its path and reason (1), and any exception that is no error of the
    inputs ends as an internal error, with `k-dic analyse`'s code and plain sentence (`analyse.end_of_run`)."""
    from kdic.api_refusals import RunRefused  # noqa: PLC0415
    from kdic.commands.analyse import EXIT_INTERRUPTED  # noqa: PLC0415
    from kdic.core.run_record import plain_sentence  # noqa: PLC0415
    try:
        return _replay(args) if args.replay is not None else _analyse(args)
    except _Beside as exc:                                    # after a complete run folder (T9-CRASH)
        from kdic.commands.analyse import beside_complete  # noqa: PLC0415
        code, line = beside_complete(exc.exc, args.out, exc.what)
        print(f"k-dic run: {line}", file=sys.stderr)
        return code
    except KeyboardInterrupt as exc:                          # Ctrl+C: one sentence, never a traceback (T9-CRASH)
        print(f"k-dic run: {plain_sentence(exc)}", file=sys.stderr)
        return EXIT_INTERRUPTED
    except (RunRefused, _Refused) as exc:
        if getattr(exc, "exit_code", None) is not None:      # the run started: its own code and sentence
            print(f"k-dic run: {exc.plain_sentence or exc}", file=sys.stderr)
            return exc.exit_code
        print(f"k-dic run: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except (OSError, ValueError, TypeError) as exc:           # bad input, or an error with its reason
        print(f"k-dic run: {_os_sentence(exc) if isinstance(exc, OSError) else exc}", file=sys.stderr)
        return EXIT_FAILED
    except Exception as exc:  # noqa: BLE001  (flag, recover, never crash: a code and a sentence, never a traceback)
        from kdic.commands.analyse import end_of_run  # noqa: PLC0415
        ended = end_of_run(exc)                              # None: no internal error (a missing held-back list)
        print(f"k-dic run: {exc if ended is None else ended[1]}", file=sys.stderr)
        return EXIT_FAILED if ended is None else ended[0]
