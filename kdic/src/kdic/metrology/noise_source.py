"""The noise source of a run, as its run folder records it (`meta.noise_source` of the result file,
kdic-noise-source/1; lead rulings 129 (c), 132 (d), 139 (b); lane KDIC-WRITERS).

Provenance: written by the KDIC-WRITERS builder (the kdic integrator) from rulings 129 (c) and 139 (b) (a run folder
records its noise source: the static images it was given, or the single-image estimate), KR-081 (the pair estimate,
`image.noise_model.pair_sigma`) and floors.floor_noise (the one rule a static series' model is built by); no oracle or
third-party code.

Kinds:
- "static": `k-dic analyse --static A B [C ...]`; the images (path as given, sha256) in order, the rule, and the KR-081
  pair estimate sigma_I (`pair_sigma` of the two images, all pixels, ddof 1) when exactly two were given; a series of
  three or more has no pair estimate (KR-081 defines sigma_I of a static pair), stated with its reason;
- "sigma_gl": a sigma_I in grey levels was given (`--noise-sigma`, or a number through the API);
- "model": a noise model object was given through the API (its type; the images it came from are not known here);
- "single_image_estimate": no source was given, so each pair uses S5's single-image estimate (flagged);
- "no_estimate": no source was given and the run's images are smoothed (a pre-filter of GPG row A2, PREP's low-pass
  op among them), so no pair has a noise estimate: S5's single-image estimate does not hold on smoothed images, and
  the noise-referenced rule needs a noise model of static images prepared alike (lead ruling 176 (g) R-2; spec 003
  FR-019, FR-025; AUD2-ENGINE round 4b-F fix round, red team B-1). Only when the settings ask for the noise-referenced
  rule does the text add that acceptance takes KR-011's fallback, flagged NO_NOISE_ESTIMATE; settings with their own
  ZNCC rule are accepted by that rule (`accept.resolve_rule`), named in the result's acceptance block (round 4b-G,
  red team CW-A);
- "not recorded": read from a result written before this record existed (`of_meta`), never guessed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

SCHEMA = "kdic-noise-source/1"
STATIC_RULE = ("floors.floor_noise: image.noise_model.build_noise_model(reference_static=<the static images>), the "
               "first image the floor's reference (lead rulings 127 (b), 129 (b), 139 (b))")
SERIES_NO_PAIR = ("not computed: KR-081's sigma_I is the estimate of a static pair (std(I1 - I2) / sqrt(2)); the "
                  "noise model of a series of three or more images is the per-pixel temporal variance")
SINGLE_IMAGE_TEXT = "no noise source was given: each pair uses S5's single-image estimate (flagged in the result)"
NO_ESTIMATE_KIND = "no_estimate"
NO_ESTIMATE_TEXT = ("no noise source was given and this run's images are smoothed ({ops}): S5's single-image estimate "
                    "does not hold on smoothed images, so no pair has a noise estimate; the noise-referenced rule "
                    "needs a noise model measured from static images prepared alike (spec 003 FR-019, FR-025)")
FALLBACK_TEXT = ("; the settings ask for the noise-referenced rule, so acceptance takes KR-011's fallback, fixed ZNCC "
                 ">= 0.9, flagged NO_NOISE_ESTIMATE (lead ruling 176 (g) R-2)")
NOT_RECORDED_TEXT = ("the result names no noise source (written before kdic-noise-source/1, lane KDIC-WRITERS); its "
                     "kind is not guessed")


def static_source(paths: Sequence) -> dict:
    """The record of `--static` images (paths of image files, at least two)."""
    from kdic.core.fieldtypes import read_input  # noqa: PLC0415  (the engine's reader, as floor_noise reads)
    from kdic.image.noise_model import pair_sigma  # noqa: PLC0415
    from kdic.io.runstore import sha256_file  # noqa: PLC0415
    paths = [str(p) for p in paths]
    if len(paths) < 2:
        raise ValueError(f"--static: a static series needs at least two images, got {len(paths)}; fix: give every "
                         "image of the static series (two or more)")
    # the read images, not their samples, so a refusal names the file (IMG-2, ruling 87 (b); T7-21 E2); same numbers
    pair = pair_sigma(read_input(paths[0]), read_input(paths[1])).to_dict() if len(paths) == 2 else None
    return {"schema": SCHEMA, "kind": "static", "rule": STATIC_RULE,
            "images": [{"path": p, "sha256": sha256_file(Path(p))} for p in paths],
            "sigma_i": pair, "sigma_i_reason": None if pair is not None else SERIES_NO_PAIR}


def given_source(noise, settings) -> dict:
    """The record of the `noise` argument of `kdic.analyse` (None, a number or a model) for a run with `settings`
    (AnalysisSettings): no noise on a run with smoothing pre-filters is "no_estimate", as the engine takes it
    (`solve_points.no_estimate`); its text names KR-011's fallback only for the noise-referenced rule (CW-A)."""
    if noise is None:
        from kdic.commands.solve_points import smoothed_ops  # noqa: PLC0415  (the engine's own test of smoothing)
        ops = smoothed_ops(settings)
        if ops:
            fallback = FALLBACK_TEXT if settings.acceptance.rule == "noise_referenced" else ""
            return {"schema": SCHEMA, "kind": NO_ESTIMATE_KIND, "text": NO_ESTIMATE_TEXT.format(ops=ops) + fallback}
        return {"schema": SCHEMA, "kind": "single_image_estimate", "text": SINGLE_IMAGE_TEXT}
    if isinstance(noise, (int, float)) and not isinstance(noise, bool) or hasattr(noise, "dtype") and noise.ndim == 0:
        return {"schema": SCHEMA, "kind": "sigma_gl", "value": float(noise)}
    return {"schema": SCHEMA, "kind": "model", "type": type(noise).__name__}


def of_meta(meta: Mapping) -> dict:
    """The noise source a result's meta records, or the "not recorded" record."""
    src = meta.get("noise_source")
    if isinstance(src, Mapping) and src.get("schema") == SCHEMA:
        return dict(src)
    return {"schema": SCHEMA, "kind": "not recorded", "text": NOT_RECORDED_TEXT}
