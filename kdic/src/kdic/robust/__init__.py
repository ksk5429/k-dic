"""The automatic robust mode of K-DIC (TRAIN8 unit RQ8; D-166 to D-167): a result without knowing the settings.

Provenance: written by the RQ8 builder from the author's words of D-166 to D-166e ("real-world situations can involve
corruptions like glare or noise, so by robust and reliable, i mean we can carry out analysis and give results
(displacement fields or strain fields) even if raw data are bad or imperfect"; "i want robust and reliable results
generation instead of accuracy with poor result") and D-167 ("i dont want strict rules enforced to make no results"),
the R8-DATA, R8-CODE and R8-BENCH notes and TRAIN8_PLAN.md of 11 Nov 2026; no third-party code.

The modules: `profile` (the profile names, the one default, the stated numbers), `preflight_measure` (what the
images show), `preflight` (plain advice and the chosen settings), `ladder` (the per-frame fallback ladder), `run`
(the driver: preflight, the solve with its run-level fallbacks, the ladder, the final guarantee, the run folder) and
`summary` (the plain end-of-run summary). Nothing here is imported by the strict profile's run path except
`profile`, which imports nothing of the engine.
"""
