"""`k-dic verify self`'s n-conformance check (KR-224 (e), KR-225; Q10 (b); plan S9 part R, R4; lead ruling 53
1.11 (b), R-h): the measured n of the packaged fixture's static pair against P3's KR-080 prediction for it.

Provenance: written by S9 part R from plans/S8_S9_TRACKS.md R4 (:1341-1356) and the band derivation
plans/logs/S9R_selftest_band.md (committed before any K-DIC run of the fixture); no third-party code. The band is
step_tolerances.json's S9.selftest_n_conformance (state proposal, inserted by the lead, LA-3); the package carries
no criteria file, so test_verification_self.py pins these constants to the entry.
"""
from __future__ import annotations

# numpy is imported where it is used: kdic.verification re-exports these names and kdic.release's label reads it, on
# k-dic.exe's window thread before its first paint, which loads no numerics (TRAIN6 landing; rulings 124 (b), 159 (c))
N_CONFORMANCE_ID = "S9.selftest_n_conformance"
N_CONFORMANCE_BAND = (0.7111, 1.3422)
N_CONFORMANCE_POINTS = 121


def judge_n_conformance(v, sigma_v) -> tuple[str, str]:
    """("PASS", "FAIL" or "not judged", text): r = n_meas / n_pred over the points with a converged v and a predicted
    sigma_v, n_meas = sqrt(mean v^2) (the truth is zero), n_pred = sqrt(mean sigma_v^2), against the band; "not
    judged" when fewer points than the band was derived for are usable. c (the coefficient of variation of sigma_v^2)
    is stated beside r (the band derivation, section 3)."""
    import numpy as np  # noqa: PLC0415
    v, s = np.asarray(v, dtype=float).ravel(), np.asarray(sigma_v, dtype=float).ravel()
    ok = np.isfinite(v) & np.isfinite(s)
    n, (low, high) = int(ok.sum()), N_CONFORMANCE_BAND
    where = f"N = {N_CONFORMANCE_POINTS}, band [{low}, {high}] ({N_CONFORMANCE_ID})"
    if n < N_CONFORMANCE_POINTS:
        return "not judged", (f"not judged: {n} of the {N_CONFORMANCE_POINTS} points have a converged v and a "
                              f"predicted sigma_v; the band was derived for {where}")
    s2 = s[ok] ** 2
    r = float(np.sqrt(np.mean(v[ok] ** 2)) / np.sqrt(np.mean(s2)))
    c = float(np.std(s2) / np.mean(s2))
    state = "PASS" if low <= r <= high else "FAIL"
    return state, f"{state}: r = {r:.4f} (c = {c:.3f}), {where}"


def n_conformance() -> tuple[str, str]:
    """The fixture's static pair (reference, static) analysed at the fixture settings, against P3's KR-080
    prediction (`metrology.advisor_image.kr080_prediction`, noise from the same static pair) at the same points."""
    import numpy as np  # noqa: PLC0415
    from kdic.commands.analyse import analyse  # noqa: PLC0415
    from kdic.execution import Execution  # noqa: PLC0415
    from kdic.metrology.advisor_image import kr080_prediction, noise_source  # noqa: PLC0415
    from kdic.verification import advisor_values, selftest_paths, selftest_settings  # noqa: PLC0415
    s = selftest_settings()
    with selftest_paths() as p:
        res = analyse([p["reference"], p["static"]], s, noise=advisor_values()["sigma_i_gl"],
                      execution=Execution(profile="reference"))
        noise = noise_source(static=(p["reference"], p["static"]))
        pred = kr080_prediction(s, p["reference"], noise, points=np.column_stack([res.x, res.y]))
    if pred["sigma_v"] is None:
        return "not judged", f"not judged: no KR-080 prediction ({pred['reason']})"
    v = np.where(np.asarray(res.valid)[-1], np.asarray(res.v)[-1], np.nan)
    return judge_n_conformance(v, pred["sigma_v"])
