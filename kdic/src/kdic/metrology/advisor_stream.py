"""The run predictor's stream form, `k-dic advise --predict-run --jobs -` (KR-224's kdic side; plan S8 track P, P3;
S7b plan track W, W3b; STAGE_B_SEAMS P7-P10, P13, P14).

Provenance: written by the S8 track P builder from plans/S8_S9_TRACKS.md track P (section 1's CLI block, the P3
stream tests) and STAGE_B_SEAMS P6-P14; no oracle, harness or third-party code.

Per input line one JSON object {argv, images, static, row, run_key}: argv the `k-dic analyse` setting options (a
--roi-mask PNG inside it, so the mask gives the ROI and the points as in `k-dic analyse`; the ROI is not in settings_id,
settings.py `_NOT_IN_ID`; --static never inside it, in any spelling the parser takes, else P7), images the job's
images with the reference first, static the noise pair or null. Per line one `kdic-prediction/1` document,
in order, equal byte for byte to the one-job form for the same inputs (`advisor_image.predict_run`), or one error
object {row, run_key, error: "<rule id>: <cause>; fix: <fix>"}, and the stream goes on (P8). The settings and ROI mask
come from one parse function, `settings_from_job` (P9): the analyse command's own parser (`analyse.add_parser`) and
the run's own mapping, `analyse._cli_settings` and then `_analyse_options.settings_from` (as `k-dic analyse` does,
commands/analyse.py:292-293, and `_analyse_options.settings_from_argv`), so --interpolant-degree, --seed, the row-A9
strain options and the compat options reach the prediction, and a prediction's settings_id is its run's (ENGINE-N4;
lead rulings 194 (b) Q1 and 216). --preprocess is parsed but not applied: the prediction is made on the uncropped
reference with the settings of the options without it (lead rulings T7-11 (2), 187 (b) CW-2). The points are the
run's (`advisor_image.run_points`: `grid.roi_mask_for` and `grid.requested_points`, as prepare). The noise is the
line's static pair, else the --noise-sigma of argv, else none (the noise rule). A line whose parsed --average-n is
above 1, in any spelling the parser takes (`--average 2` included), is refused "not in this build" (P14).

Kept pair (P10): one PairSolver of (reference, reference) is kept between lines, reused only when its key matches.
The key (`PairKeeper.get`) holds the reference's sha256 (twice: the pair is (reference, reference)), the interpolant
degree and tap rule, the full scale, the noise-model document (rule 6's "noise_tables": the kept PairSolver holds the
noise tables), and the whole settings document without the point set (`settings.to_dict()` less "points"), so every
setting `PairSolver.build` reads is in it, the compat options (`Compat`, float32_coefficients among them) included.
`PairSolver.build` is `core.pairsolve.build_pair` with its default `parts=NO_CACHE` (S7b I0 item 4), so every pair
part is made afresh from those inputs, a kept pair never differs from a fresh one, and no byte changes.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

from kdic.metrology import advisor_image as ai

REQUIRED = ("argv", "images", "static", "row", "run_key")
FIX_LINE = "send one JSON object {argv, images, static, row, run_key} per line (STAGE_B_SEAMS P7)"


class _Refusal(ValueError):
    pass


class _Parser(argparse.ArgumentParser):
    """argparse that raises instead of exiting (a refused line is an error object, never the stream's end)."""

    def error(self, message):
        raise ValueError(f"the analyse options are refused: {message}")


def _parse(argv, images):
    from kdic.commands import analyse  # noqa: PLC0415

    parser = _Parser(prog="k-dic", add_help=False)
    analyse.add_parser(parser.add_subparsers(dest="command"))
    return parser.parse_args(["analyse", *(str(i) for i in images), "--out", "<prediction>", *argv])


def settings_from_job(argv, images):
    """(AnalysisSettings, ROI mask or None) from a job's analyse options, exactly as `k-dic analyse` builds them.

    The one parse function of the stream (STAGE_B_SEAMS P9): `analyse._cli_settings`, then
    `_analyse_options.settings_from`, the two calls of `k-dic analyse` (commands/analyse.py:292-293)."""
    from kdic.commands import _analyse_options, analyse  # noqa: PLC0415
    from kdic.settings import GPGRuleWarning  # noqa: PLC0415

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)
        args = _parse(argv, images)
        settings, mask = analyse._cli_settings(args)
        return _analyse_options.settings_from(args, settings), mask


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


class PairKeeper:
    """The one pair kept between stream lines (module docstring, P10)."""

    def __init__(self) -> None:
        self._key, self._pair = None, None

    def get(self, settings, reference, noise, *, full_scale=None):
        """The PairSolver of (reference, reference) for these settings and noise, built only for a new key."""
        from kdic.io.images import read_image  # noqa: PLC0415

        image = read_image(reference) if isinstance(reference, (str, Path)) else reference
        _, _, sha, fs = ai._image(image, "reference")
        others = settings.to_dict()
        others.pop("points", None)
        key = (sha, sha, settings.interpolant.degree, settings.interpolant.tap_rule,
               full_scale if full_scale is not None else fs, _canonical(noise.model.to_dict()), _canonical(others))
        if key != self._key:
            self._key, self._pair = None, ai.build_pair(settings, image, noise, full_scale=full_scale)
            self._key = key
        return self._pair


def _check(job) -> None:
    if not isinstance(job, dict) or any(k not in job for k in REQUIRED):
        have = sorted(job) if isinstance(job, dict) else type(job).__name__
        raise _Refusal(f"P7: the line lacks one of the keys {list(REQUIRED)} (it has {have}); fix: {FIX_LINE}")
    argv, images, static = job["argv"], job["images"], job["static"]
    if not (isinstance(argv, list) and all(isinstance(a, str) for a in argv)):
        raise _Refusal(f"P7: argv must be a list of strings; fix: {FIX_LINE}")
    if not (isinstance(images, list) and images and all(isinstance(i, str) for i in images)):
        raise _Refusal(f"P7: images must list the job's image paths, the reference first; fix: {FIX_LINE}")
    if static is not None and not (isinstance(static, list) and len(static) >= 2):
        raise _Refusal(f"P7: static must be null or a list of at least two image paths; fix: {FIX_LINE}")
    args = _parse(argv, images)
    if args.static is not None:
        raise _Refusal("P7: --static is not an analyse setting option of the line; fix: put the noise pair in the "
                       "line's static key")
    n = args.average_n
    if n > 1:
        raise _Refusal(f"P14: an averaged reference (--average-n {n}) is not in this build: the predictor would need "
                       f"the averaged image with var_ref / {n}; fix: predict the job with a single reference, or wait "
                       "for the averaged-reference predictor")


def _document(job, keeper: PairKeeper) -> str:
    from kdic.io.images import read_image  # noqa: PLC0415

    _check(job)
    images, static = job["images"], job["static"]
    args = _parse(job["argv"], images)
    settings, mask = settings_from_job(job["argv"], images)
    reference = read_image(images[0])
    noise = ai.noise_source(static=static) if static else ai.noise_source(sigma_i=args.noise_sigma)
    pts = ai.run_points(settings, reference.data.shape, mask)
    pred = ai.predict_points(settings, noise, pts, lambda: keeper.get(settings, reference, noise))
    return ai.dumps(ai.prediction_document(settings, reference.info.sha256, noise, pts, pred, row_id=job["row"],
                                           run_key=job["run_key"]))


def _line(raw: str, keeper: PairKeeper) -> str:
    job = None
    try:
        try:
            job = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise _Refusal(f"P7: the line is not JSON ({exc.msg}); fix: {FIX_LINE}") from None
        return _document(job, keeper)
    except _Refusal as exc:
        error = str(exc)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
        text = str(exc)
        error = f"KR-224: {text}" if "; fix: " in text else (
            f"KR-224: {text}; fix: correct the job's analyse options, images or static pair")
    keep = job if isinstance(job, dict) else {}
    return json.dumps({"row": keep.get("row"), "run_key": keep.get("run_key"), "error": error}, sort_keys=True,
                      separators=(",", ":"))


def predict_stream(lines, out) -> int:
    """One document or error object per non-empty input line, in order, flushed per line; returns the count."""
    keeper, count = PairKeeper(), 0
    for raw in lines:
        if not raw.strip():
            continue
        out.write(_line(raw, keeper) + "\n")
        out.flush()
        count += 1
    return count
