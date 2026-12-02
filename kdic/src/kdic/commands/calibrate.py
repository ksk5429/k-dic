"""`k-dic calibrate RUN --floor FLOOR_RUN --out DIR`: kappa of a run's predicted sigma on its COMPLIANT noise floor,
saved as kdic-calibration/1 (KR-222), and the Python propagation of the sigma to linear QOIs (KR-223; plan S8
track A, A3, A4 and A9).

Provenance: I0 stub written by the S8 I0 agent from plans/S8_S9_TRACKS.md sections 1 and 2; the command written by the
S8 track A builder from section 1 ("Every S8 command writes a new folder ..."), rule 2, D-81m and the
kdic-calibration/1 contract; no third-party code. Run folders are read by track B's `commands.strain.load_run` (one
reader of a run's canonical record).

FLOOR_RUN is the run folder of `k-dic analyse` on the static series with the run's settings: kappa needs the floor's
per-point predicted sigma, which a kdic-noise-floor/1 folder (floor.json) does not hold, so such a folder is refused
with rule, cause, fix and next step; the fix of a floor refusal names the route that works under the robust
default too (`floor_route`: `k-dic run` of the static images at RUN/settings.json under the run's own profile;
unit T8-ENTRY). calibration.json names the run (run_id, result_digest, manifest_sha256) and the
floor's floor_id (KR:1719's links, outside the sealed run folder, ARCH 4.8); the run's exports keep the predicted
sigma columns only (D-81m). The bootstrap seed derives from the two result digests (rule 1; ruling 27 (a)). Exit
codes: 0 done, 1 failed, 3 refused.
"""
from __future__ import annotations

import dataclasses
import json
import re
import sys
import warnings
from pathlib import Path

COMMAND = "calibrate"
API = ("calibrate", "propagate_sigma")
HELP = "calibrate a run's predicted sigma on its same-settings noise floor (KR-222)"
EXIT_FAILED, EXIT_REFUSED = 1, 3
NEXT = "run k-dic calibrate again"

__all__ = ["COMMAND", "API", "HELP", "add_parser", "run", "calibrate", "propagate_sigma"]


class Refused(Exception):
    """A refusal with its rule, cause, fix and next step (exit 3)."""

    def __init__(self, rule: str, cause: str, fix: str, next_step: str = NEXT) -> None:
        super().__init__(f"refused: rule: {rule}; cause: {cause}; fix: {fix}; next: {next_step}")


def calibrate(result, floor, settings, *, seed_key):
    """records.Calibration of `result`'s predicted sigma on `floor`, the DisplacementResult of the static series
    analysed with the run's `settings`; a COMPLIANT floor only, step included (rule 2)."""
    from kdic.metrology import calibration as cal
    return cal.kappa(floor, settings, seed_key=seed_key)


def propagate_sigma(result, operator, *, method="stationary", images=None, sample=None):
    """metrology.propagate.QOISigma of a linear QOI (a `propagate.LinearForm`); method "stationary" or "exact"."""
    from kdic.metrology.propagate import linear_operator_sigma
    return linear_operator_sigma(result, operator, method=method, images=images, sample=sample)


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help=HELP, description=HELP)
    p.add_argument("run", metavar="RUN", help="a complete run folder of `k-dic analyse`")
    p.add_argument("--floor", required=True, metavar="FLOOR_RUN",
                   help="the run folder of `k-dic analyse` on the static series with the run's settings")
    p.add_argument("--out", default=None, metavar="DIR", help="a new folder (default <RUN>-calibrate beside RUN)")


# ------------------------------------------------------------------ inputs
def floor_route(run) -> str:
    """The floor run that kappa takes, as a command (unit T8-ENTRY; lead ruling 251 (b)8): the static images analysed
    at the run's own settings.json under the run's own profile. A floor of its own (a bare `k-dic analyse`, robust by
    default) chooses its settings by its own preflight, so it may differ from the run's."""
    from kdic.analysis_profile import analysis_profile
    run = Path(run)
    return (f"analyse the static series at exactly the run's settings: k-dic run STATIC_IMAGES --settings "
            f"{_one_word(run / 'settings.json')} --profile {analysis_profile(run)} --out FLOOR_RUN (a floor analysed "
            "on its own chooses its settings by its own preflight)")


def _one_word(path) -> str:
    """`path` as ONE word of a pasted command line (unit T8-RUNX; T8-SEAMR's LOW 2): unchanged when it holds only
    letters, digits and path punctuation, else in double quotes, which cmd, PowerShell and a POSIX shell each read as
    one word (a space, parentheses, an ampersand, a comma). A name with a double quote, which Windows does not
    allow, or with a shell's variable sign (%, $, a backtick) is still that shell's to read."""
    text = str(path)
    return text if re.fullmatch(r"[\w\\/:.~+-]+", text) else f'"{text}"'


def load_folder(folder, role: str = "run", route: str | None = None):
    """The DisplacementResult of a complete run folder, with blocks["run"] (run_id, result_digest, manifest_sha256)
    and blocks["reference"] (the effective reference mode). `route`: the floor's fix (`floor_route` of the run)."""
    from kdic.commands.strain import Refused as ReaderRefused
    from kdic.commands.strain import load_run
    folder = Path(folder)
    if role == "floor" and (folder / "floor.json").is_file() and not (folder / "provenance.json").is_file():
        raise Refused("kappa's floor (KR-222, KR:1718)", f"{folder} is a k-dic noise-floor folder, which holds the "
                      "floor's summary but not the per-point predicted sigma that kappa divides by",
                      route or "give the run folder of `k-dic analyse` on the static series with the run's settings")
    from kdic.metrology.noise_source import of_meta
    try:
        result, block, arrays = load_run(folder)
    except ReaderRefused as exc:
        raise Refused(f"{role} folder", str(exc), f"give a complete run folder of `k-dic analyse` as the {role}") \
            from exc
    mode = result.blocks["settings"]["settings"]["reference"]["mode"]
    blocks = {**result.blocks, "run": block, "reference": {"mode": mode},
              "noise_source": of_meta(json.loads(str(arrays["meta_json"][()])))}     # rulings 129 (c), 139 (b)
    return dataclasses.replace(result, blocks=blocks)


def _out_folder(run: Path, floor: Path, out, images) -> Path:
    target = (run.parent / f"{run.name}-{COMMAND}") if out is None else Path(out)
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise Refused("output folder", f"{target} exists and is not empty", "name a new or empty folder with --out")
    t = target.resolve()
    inside = [(run.resolve(), "the run folder"), (floor.resolve(), "the floor's run folder")]
    inside += [(Path(i).resolve().parent, "an image folder") for i in images]
    for parent, what in inside:
        if t == parent or parent in t.parents:
            raise Refused("output folder", f"{target} lies inside {what} {parent} (results are never rewritten)",
                          "write the calibration folder outside the run, floor and image folders")
    return target


# ------------------------------------------------------------------ the document
def calibration_document(result, floor, settings, *, seed_key, block_px=None) -> dict:
    """kdic-calibration/1 of `result` (blocks["run"] names it) on `floor`; FA-GN gives the "not computed" form."""
    import numpy as np

    from kdic.metrology import calibration as cal
    from kdic.metrology import floors
    from kdic.release import release_identity
    doc = {"schema": "kdic-calibration/1", "release": release_identity(), "run": result.blocks["run"],
           "floor_id": cal.floor_of(floor, settings).floor_id, "floor_compliance": cal.compliance(floor, settings),
           "floor_noise_source": floor.blocks["noise_source"]}         # the floor run's noise kind (ruling 129 (c))
    try:
        record = cal.kappa(floor, settings, seed_key=seed_key, block_px=block_px)
    except cal.NotComputed as exc:
        return {**doc, "status": "not computed", "reason": exc.reason, "components": [], "bootstrap": None,
                "seeds": {}, "labels": cal.labels(result)}
    ok, constants = cal.valid_points(floor), cal.load_kappa_bootstrap()
    components = []
    for c in record.components:
        values = np.asarray(getattr(floor, c.component))[ok]
        pred = np.asarray(getattr(floor, "sigma_" + c.component))[ok]
        emp, rms = floors.pooled_sigma(values[None, :]), np.sqrt(np.mean(pred ** 2))
        flag = (cal.FLAG_TEXT.format(limit=cal.KAPPA_FLAG, which=f"{c.component} (kappa {c.kappa:.4g})")
                if abs(c.kappa - 1) > cal.KAPPA_FLAG else None)
        components.append({"component": c.component, "kappa": c.kappa, "ci_low": c.ci_low, "ci_high": c.ci_high,
                           "raw_ratio": float(emp / rms), "sigma_emp": float(emp), "rms_sigma_pred": float(rms),
                           "n_points": int(values.size), "flag": flag})
    block = settings.subset.size if block_px is None else block_px
    return {**doc, "status": "computed", "reason": None, "components": components,
            "bootstrap": {"n_boot": constants.n_boot, "block_px": block, "ci_level": constants.ci_level},
            "seeds": {cal.ROUTINE: cal.bootstrap_seed(seed_key)}, "labels": cal.labels(result)}


def calibrate_folder(run_dir, floor_dir, out=None) -> Path:
    """Read both folders, check the floor, write calibration.json and manifest.json; raises Refused or ValueError."""
    from kdic.metrology import calibration as cal
    from kdic.metrology import floors_io
    from kdic.metrology.records import FloorMismatchError
    from kdic.settings import AnalysisSettings, GPGRuleWarning
    run, floor_dir = Path(run_dir), Path(floor_dir)
    result = load_folder(run)
    floor = load_folder(floor_dir, "floor", floor_route(run))
    target = _out_folder(run, floor_dir, out, list(result.images) + list(floor.images))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)            # the run's own settings: warned when it was made
        settings = AnalysisSettings.from_document(result.blocks["settings"])
    key = f"calibrate|{result.blocks['run']['result_digest']}|{floor.blocks['run']['result_digest']}"
    try:
        doc = calibration_document(result, floor, settings, seed_key=key)
    except (cal.FloorNotCompliant, FloorMismatchError) as exc:
        raise Refused("kappa needs a COMPLIANT floor (KR:1718; rule 2)", str(exc), floor_route(run)) from exc
    return floors_io.write_document(target, "calibration", doc).parent


def run(args) -> int:
    try:
        out = calibrate_folder(args.run, args.floor, args.out)
    except Refused as exc:
        print(f"k-dic calibrate: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"k-dic calibrate: failed: {exc}", file=sys.stderr)
        return EXIT_FAILED
    print(f"k-dic calibrate: wrote {out}")
    return 0
