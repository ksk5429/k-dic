"""`k-dic strain` on a robust run: the robust strain by default (TRAIN8 fix unit FIX-STRAIN; lead decision D6;
D-166, D-167b).

Provenance: written by the FIX-STRAIN builder from the lead's decision D6 of 12 Nov 2026 ("under the robust profile
the strain a user gets by default is this robust strain, so that no photo has a displacement and an empty strain"),
RQ-BENCHRUN's finding (the strict strain of a robust result empty on 7 defocus photos) and RQ-REAL2's weak point 5
(empty on the dog-bone from the 12.6 mm photos on); the robust strain is unit RQ6's (`commands.fields`), no
third-party code. A leading underscore, so `commands.discover()` skips it.

A robust run keeps its doubtful points with a mark (KEPT_LOW_QUALITY), and a doubtful point enters no strict strain
window (`status.STRAIN_EXCLUDED_FLAGS`), so the strict methods leave such a run's strain thin or empty. Hence:
- `k-dic strain RUN` without `--method` on a robust run folder (robust.json of `robust.summary`, bound to the run's
  result digest) writes the robust strain: `k-dic fields RUN` with its defaults into `<RUN>-strain` (or `--out`),
  `--window` and `--measure` passed on. Every value that used a doubtful or unverified point, or stands on an
  incomplete or one-sided window, carries its flag (`post_flags`, `post_flag_names`), and the displacement is in mm
  when the run has a scale.
- With `--method` on a robust run, the strict method is computed as asked, and one more line names the frames that
  hold a displacement and no strain of that method, with the command that gives one.
- A strict run is unchanged: `--method` is needed (refused without it, in a sentence), its folder and numbers are the
  strict ones, and nothing more is printed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROBUST_JSON = "robust.json"           # robust.summary.JSON_NAME, read without importing the robust package
NEXT = "run k-dic strain again"


def _refused(rule: str, cause: str, fix: str, next_step: str = NEXT):
    from kdic.commands.strain import Refused  # noqa: PLC0415  (strain imports this module inside its run)
    return Refused(rule, cause, fix, next_step)


def robust_run_check(run) -> tuple[bool, str]:
    """(True, "") when the run folder holds robust.json of the robust profile bound to the run's own result digest
    (a non-empty text equal to provenance.json's); else (False, the reason in words). Never raises for a missing,
    unreadable or damaged record (TRAIN8 fix unit FIX-STRAIN2; review FIX-STRAINR, W5 and W6): such a folder is
    "not a robust run", and the strict strain stays what the user gets."""
    run = Path(run)
    docs = []
    for name in (ROBUST_JSON, "provenance.json"):
        try:
            doc = json.loads((run / name).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return False, f"no {name}"
        except (OSError, ValueError, RecursionError) as exc:  # unreadable, not UTF-8, not JSON or nested too deep
            return False, f"{name} cannot be read ({type(exc).__name__})"
        if not isinstance(doc, dict):
            return False, f"{name} is not a JSON object"
        docs.append(doc)
    record, prov = docs
    if record.get("profile") != "robust":
        return False, f"{ROBUST_JSON} names the profile {record.get('profile')!r}, not 'robust'"
    outputs = prov.get("outputs")
    digest = outputs.get("result_digest") if isinstance(outputs, dict) else None
    if not isinstance(digest, str) or not digest:
        return False, "provenance.json states no result digest"
    if record.get("result_digest") != digest:
        return False, f"{ROBUST_JSON} is not bound to this run's result digest"
    return True, ""


def is_robust_run(run) -> bool:
    """True when the run folder holds robust.json of the robust profile bound to the run's own result digest."""
    return robust_run_check(run)[0]


def default_strain(args) -> tuple[Path, list[str]]:
    """`k-dic strain RUN` without --method: the robust strain of a robust run (module docstring); (folder, lines).
    Raises the strain command's Refused for a strict run or an option of the strict methods."""
    from kdic.commands import fields  # noqa: PLC0415
    run = Path(args.run)
    robust, why = robust_run_check(run)
    if not robust:
        raise _refused("strain method (GPG row A9)", f"no --method was given, and {run.name} is not a run of the "
                       f"robust profile (no robust.json bound to its result: {why})",
                       "give --method WG|CD|PLS1|PLS3|FE_triangle and --measure; for the robust strain of any run, "
                       "run k-dic fields RUN")
    given = [f"--{name}" for name in ("sigma", "axes", "mask") if getattr(args, name, None) is not None]
    if given:
        raise _refused("robust strain", f"{', '.join(given)} go(es) with a strict --method; the robust strain states "
                       "its own sigma when the run has one", f"leave {', '.join(given)} out, or give --method")
    out = Path(args.out) if args.out is not None else run.parent / f"{run.name}-strain"
    ns = argparse.Namespace(out=str(out), window=fields.DEFAULT_WINDOW if args.window is None else args.window,
                            min_points=None, measure=args.measure, no_outliers=False, fill=False, scale=None,
                            maps=None, format=",".join(fields.FORMATS))
    try:
        folder, doc = fields.fields_folder(run, ns)
    except fields.Refused as exc:                             # the fields' own words, under this command's name
        err = _refused("robust strain", "", "")
        Exception.__init__(err, str(exc).replace("k-dic fields", "k-dic strain"))
        raise err from exc
    from kdic.post.strain_gaps import lines  # noqa: PLC0415  (FIX-STRAIN2: wider windows, frames without strain)
    strain = doc["strain"]
    said = strain["label"] if strain["state"] == "computed" else f"not computed: {strain['reason']}"
    return folder, [f"k-dic strain: robust strain of a robust run (no --method given): {said}",
                    "k-dic strain: every value that used a doubtful or unverified point, or stands on an incomplete "
                    "or one-sided window, carries its flag (post_flags, post_flag_names); displacement in "
                    f"{doc['displacement']['statement']}", *(f"k-dic strain: {line}" for line in lines(strain))]


def thin_lines(run, out, method: str) -> list[str]:
    """After a strict method on a robust run: one line naming the frames with a displacement and no strain of that
    method, and the command that gives one; [] for a strict run or when every such frame has a strain."""
    if not is_robust_run(run):
        return []
    import numpy as np  # noqa: PLC0415

    from kdic.io.schema import load_npz  # noqa: PLC0415
    record = load_npz(Path(out) / "result_strain_refresults2.npz")
    if "u" not in record or "dudx" not in record:            # a record without the gradient columns: say so
        return [f"k-dic strain: the {method} record holds no gradient columns to count frames without strain; "
                f"for the robust strain of every frame, run: k-dic strain {run}"]
    shown = np.isfinite(record["u"]).any(axis=1)
    strained = np.isfinite(record["dudx"]).any(axis=1)
    missing = int((shown & ~strained).sum())
    if missing == 0:
        return []
    return [f"k-dic strain: {missing} of {shown.size} frame(s) hold a displacement and no {method} strain (a "
            "doubtful point of the robust profile enters no strict strain window); for a strain on every frame, "
            f"with every doubtful value flagged, run: k-dic strain {run}"]
