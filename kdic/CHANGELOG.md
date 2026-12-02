# Changelog

Changes to K-DIC (distribution `pykdic`) by plan step: S1, S6 and S7 below. Every numerical change that moves a
canary digest gives its reason here (plan invariant I5).

Landings that have no section here include plan S5 (8a18c42a: the equivalent-kernel theory, windows, VSG, MEI and the
advisor, `kdic.advise` and `k-dic advise`; the image readers, B-spline interpolation, the prefilter, the noise
model, pattern metrics and the Fourier shift), lane RAW (ccca2df2: the a7 II ARW reader `kdic.io.raw_arw`, which
needs the optional `rawpy` package, and the held-out test-image guard `kdic.io.heldout`), lane PREP (c362617f:
`k-dic preprocess` and `kdic.PreprocessConfig`, `load_preprocess_config`, `preprocess_series`, `preprocess_record`,
`preprocess_settings`, `PreprocessRefused`, `saturation_masks` and `export_grey`: dark and flat correction, lens
distortion correction, raw-to-grey export, the preprocess record), lane FIG (7124c8f4: `k-dic figures`,
`kdic.make_figures` and `kdic.FiguresRefused`, with the `figures` extra `pykdic[figures]`, matplotlib 3.11.2), lane ENG-3
(9cc23359: strain WG, CD and PLS in `kdic.metrology.strain`, the user's own noise floor in `kdic.metrology.floors` and
the run report in `kdic.report.run_report`) and lane RAWDUP (bf35070b: `kdic.io.equal_samples`, which refuses a series
whose frames hold equal raw samples).

## The acceptance values of Lab Release 1.0 (unreleased; lane/kacc-v)

One line per unit that changed `kdic/src`; AI-checked only (K-DIC's own tests on synthetic images), nothing
here is checked by people or by a physical test.

- **FRZ-KACC-V** (6f58cfd2): the built-in acceptance number of `AnalysisSettings` now equals the ungated
  threshold of K-DIC's provisional default rule (D-253), so the default settings have a new `settings_id`, and
  a noise floor stored for the default settings is measured again. A settings file saved from the defaults
  before this change names no origin and now reads as origin "user": a run from it applies its saved
  acceptance number to every point (D-254). The two provisional files keep their numbers and the state word
  PROVISIONAL, with new labels (D-250, D-251).

## TRAIN9 (unreleased; lane/train9 81f392ae)

The robustness work after TRAIN8 (D-178b, D-179), its one fix round (D-191a) and the strain mark of D-199c. Every
engine change is robust-only and leaves the strict profile bit for bit as it was, except the stored normalised
residual of T9-RESID (D-190a), which changes under both profiles. One line per unit that changed `kdic/src`, in the
order they were merged; AI-checked only (K-DIC's own tests and the gate on synthetic images), nothing here is checked
by people or by a physical test.

- **T9-SPLIT** (a8a65d68): `api_run`, `commands/analyse` and `commands/_analyse_run` split by responsibility; the
  bodies moved verbatim and every moved name is re-exported from its old module; no behaviour change.
- **T9-TESTS** (e2c908fe, 69855e67, 71cd914a): the package carries its own copy of the robust run's contract
  (`robust.json`); the contract gains the optional `frames[*].light_change`, `noise.stopped_attempt` and
  `noise.pair_estimate`.
- **T9-PERF** (ea45f71d): the jump test's statistic (b) is computed on whole arrays; the same output, faster.
- **T9-SHADOW** (e3348679): the light check (`robust.light_change`) compares each photo's light with the reference
  image's, and the fallback ladder solves the lost points of a photo whose light changed on high-passed images.
- **T9-NOISE** (e2fa03c2): the preflight also chooses the subset from the predicted random error, and records the
  data's full scale of 16-bit files.
- **T9-SIGMA** (4ea4b1ed, 3f2ba703, 3db8a6c1, 89dc9198): the stated uncertainty beside holes, of recovered values and
  against a plane through the neighbours' values; rule 1t reads its fit only near its data; beside clipped pixels
  the acceptance takes the smaller interpolation term of the two photos (the clipped-patch rule); the reference
  image's half-pixel table is made once.
- **T9-REAL** (cf242c49, 0b79aebc): the solve stopped under a stated noise is recorded point by point; each photo
  climbs its ladder as soon as the engine finishes it; the first pair's correlated noise; the data's own full scale in
  the solve.
- **T9-OCCL** (84996375, c0a5d354, b4444414, a7603ad2): a lost subset is solved again without the pixels that do not
  show the specimen, and such a value carries the new warning mark OCCLUDED (bit 14, value 16384).
- **T9-EDGE** (f33976f3, e1d14f36, acbeb282, 74e80571, 6622854c): a lattice point whose subset reaches over the edge
  of the region or of a hole is solved on its pixels inside when it keeps at least two thirds of them; a point with
  full support always stays.
- **T9-INT1, T9-INT3** (99391234, 279b99e4, 83e73bd9, a1a2dc35): the contract names OCCLUDED; pure moves of code into
  new modules (`core/screen_prep.py` and the split of `foreign_pixels.py` and `noise_choice.py`); a comment.
- **T9-SIGMA-F2** (035e27e9): the ladder keeps OCCLUDED from the whole-image solve's flags.
- **T9-CRASH** (bc29c872, 184b9fb9): `k-dic analyse`, `k-dic run` and the window's check step end every refused or
  failed run with one plain sentence and an exit code, never a traceback; an internal error ends with 5 and an
  interrupt from the keyboard with 130, under both profiles of `k-dic analyse` (the library call `kdic.analyse` still
  raises).
- **T9-SIGMA-F3** (f703133a): rule 1t counts the curvature only beyond the noise of the value itself. It moves the
  stated sigma of a robust run, so the stored robust digest `DIGEST_ROBUST_ROB_SIGMA` was pinned again (2ccda831);
  no other array and no strict digest moved.
- **T9-NOISE-F, T9-NOISE-WIRE** (798abde9, e93f5da0): the preflight's subset rule is read again under the first
  pair's noise; the contract's `pair_estimate` gains `subset`.
- **T9-INT3's fix round** (bdd03749): a truncated lattice point must also keep (S - 2 band) / S of its pixels. It
  moves two pinned robust point counts (fcf325a7: `test_t8_entry_check` and `test_fixseed3_static`); no strict value
  moved.
- **COV-FIX** (1a72a23b): `nb_select` counts the kept pixels exactly when the numerical kernels run without the
  compiler; the compiled count and every digest are unchanged.
- **T9-REPEAT, T9-INT7** (55921cf2, 9dcfb3ca): a perfect dot lattice gives no result and one plain sentence (D-181d);
  `k-dic run` and the window end it with exit 4.
- **T9-NOISE-F2** (afd8110a): the adaptive subset of a robust run aims at the pass mark's own sigma,
  0.1 / sqrt(-2 ln 0.05) px, in place of 0.05 px. It changes the settings, and so the `settings_id`, of every robust
  run on the automatic setting.
- **T9-SHADOW-F** (907220f8): on a photo whose light changed, a point whose own subset straddles the light step may
  come back on a ZNCC floor that follows the light across its subset, marked KEPT_LOW_QUALITY.
- **T9-SIGMA-G** (1c028766, fix round): a value recovered from a start that was itself recovered against the first
  image also states that start's uncertainty.
- **T9-OCCL-G** (f8ac2aaa, fix round): on photos of whole numbers the spread of the detection of objects in front is
  floored at (step / 2) / Phi^-1(0.625) = 1.569 grey steps (ruling 299 (a)); the detection runs in blocks, bit for
  bit; an out-of-memory stop names its likely cause in its sentence.
- **T9-SHADOW-G** (1796397f, fix round): the light check reads every part of the photo at its own motion; a photo
  with no kept value is not measured.
- **T9-RESID** (2073470b, dc5b0977, fix round; D-190a): the stored normalised residual and the subset residuals
  divide by the used pixels minus the fitted quantities (8 for `affine6`, 14 for `quadratic12`), under both profiles.
  Every stored value is the old one times sqrt(N / (N - p)); no displacement, status, mark or stated uncertainty and
  no run's `result_digest` moves. A digest taken over every array of a run folder's result file (the run block of
  `k-dic gauges`) or over `residual_field.npz`, and those files' sha256 in `manifest.json` and `provenance.json`, do
  move. Files written before keep the old values; the
  definition text in their metadata (`RESIDUAL_NORM_DEFINITION`) tells them apart.
- **T9-PLSWARN** (9301c64a, d301ccf4; D-199c): a PLS1 strain value whose window's points are not centred on its node
  carries the new warning mark OFF_CENTRE_WINDOW (bit 15, value 32768) beside REDUCED_WINDOW. Every result file's
  `meta.flag_bits` now names bit 15, so the files' bytes and sha256 change (the result digest does not); the flags of
  a PLS1 strain record move at such nodes; the register's last bit of the 16-bit flags is spent, so a later mark needs
  a wider type. No displacement value, status or flag moves.
- **FLOOR-KDIC** (8d2a21cf, 53ea897a; D-207b): the citation sentence names the verified image sets of the record's
  `scope.json` (`verified_sets`, by group) and counts its other sets as not verified; `k-dic verify show` prints one
  line per image set, its accuracy and its noise floor as the record states them; a `scope.json` without the set
  keys cites no set. A set counts as verified when its accuracy checks pass.
- **T9-PLSREAD** (4b525168, eae8585a): the strain's own warning mark reaches every reader: the window draws a strain
  value that carries OFF_CENTRE_WINDOW when a strain quantity is shown, and its probe names it; `k-dic figures`
  draws it on strain maps and cuts and counts it on a line of its own in a strain map's notes. The strain file of
  `k-dic run --strain` now carries the strain's own flags (REDUCED_WINDOW, OFF_CENTRE_WINDOW) in place of the
  displacement's, as the record of `k-dic strain` does. The register's strain role of OFF_CENTRE_WINDOW now reads "a
  mark of a PLS1 strain value itself; no displacement point carries it"; the register is written into every export's
  metadata (`flag_register`), so that text changes there too.

Named limits of this round, left for the first update (D-187a, D-190a, D-193, D-207a, D-208, ruling 299 (a)): the
decision quantities next to the residual (the jump test, the k_acc acceptance, the first-pair noise check, rule R)
still divide by all pixels; a photo the light check could not measure is recorded without its reason; the detection
of objects in front takes time in proportion to the number of lost points; PLS3 and CD's one-sided differences get no
warning mark at an edge; the run's record (`robust.json`) may say "light changed" on photos taken under steady light
(D-207a); a strong uneven change of light is not recognised as a light change, and that photo's values are kept with
KEPT_LOW_QUALITY (D-208); the default robust strain's STRAIN_INCOMPLETE says only that a value's window lacked one of
its points, so every value near the edge of the region, a hole or a lost point carries it; the values just past a
free edge follow the specimen's motion, not the background's, and carry no warning mark (D-193); the files that the
window exports do not hold the strain's own mark (its CSV, NPZ and HDF5 hold the displacement's marks only), and
under a strain map the line "of them unmarked" counts by the displacement's marks. No benchmark number is given
here; the manual's chapter 1, section 1.4, gives the gate's.

KR-072 (c) is judged at subsets of 9, 19 and 29 px; 39 px on the synthetic cantilever is a stated limit, decided by
the author with the result known (D-199b). No code changed.

## TRAIN8 fix round 3, unit FIX-SEED3 (unreleased; the lead's decisions of 13 Nov 2026 on FIX-SEED2R)

The strict profile is untouched: on one clean and two lossy series the result digest and every reported array of a
strict run are equal to FIX-SEED2's tip, bit for bit. Under the robust profile:

- **A stated noise is set aside when a photo keeps under half of its points (FIX-SEED2R B1).** Static images that
  understate the photos' noise lose the points to the crack test (DISCONTINUITY), which reads the stated noise, not to
  the noise rule, and the ladder does not climb for a refused point: with static images of 0.33 against the photos'
  0.5 grey levels the run kept 6 of 190 points. The set-aside now trips also when a photo keeps less than
  `RobustOptions.stated_noise_min_kept` (0.5 [prop]) of its points for any reason, and its sentence says "under half"
  with the shares the noise rule and the crack test took. A crack under static images that fit refuses a line of
  points (16 % on the reviewer's crack series) and keeps its refusals.
- **A stated noise that stands names the crack test's refusals.** When points were refused as DISCONTINUITY under the
  stated noise, blocks["robust"]["noise"]["crack_test_refused"] holds the photo with the most and the noise sentence
  names it: a crack there, or a change the static images do not show. On the glare series with static images of 0.4
  to 0.6 the glare patch's 15 to 46 points per photo stay refused, and the sentence says so.
- **The sigma floor counts the photos since a value without doubt (FIX-SEED2R W1).** On a photo that turns ambiguous
  again after a clean photo the depth restarted at one period, while a point with no value without doubt since frame
  0 was solved from a prediction several photos old: values 68.9 and 86.6 px off stated 17 px. Every value of a photo
  with a state now states a floor of at least one period per photo since its point's last value without doubt
  (`kdic.robust.ambiguity`, step 7).

## TRAIN8 fix round 2, unit FIX-SEED2 (unreleased; the lead's decisions of 12 Nov 2026 on FIX-SEEDR and FIX-STATICR)

The strict profile is untouched: no value, status, flag, digest, golden or tolerance of a strict run moves. Under
the robust profile:

- **A value carries the doubt of the value it was started from (FIX-SEEDR B1).** After photos with ambiguous seeds,
  a later photo with a unique seed started the points it had to regain from their value in the doubtful photo before,
  and three values 51 px off kept RETRY_USED only. Each value now carries a floor (px) along its chain
  (`kdic.robust.ambiguity`, step 6): a neighbour's floor passes to the point grown from it, a start from the photo
  before passes its floor plus one period, and every value with a floor is marked KEPT_LOW_QUALITY with sigma at least
  that floor (blocks["robust"]["frames"][k]["carried"] and one sentence), until the point is solved again on a photo
  without doubt. On the reviewer's series, in three reference modes, every point is kept and none beyond 0.5 px is
  unmarked or outside 3 stated sigma.
- **A "some" photo is judged on its ambiguous part (FIX-SEEDR W2).** On a photo with one ambiguous and one unique
  seed the points of the ambiguous seed's ROI components must agree with the motion of the photos before within half
  a period, else they are solved again from that motion; far ones are given back. A lattice part 107 px off had
  stated a floor of 12 px.
- **The summary says it.** When values stand on an ambiguous photo, the summary's first sentence and the first line of
  the run's notes say that on a repeating pattern the field may be off by whole periods.
- **A stated noise is set aside only for the noise (FIX-STATICR W1).** The set-aside trips when the noise-referenced
  acceptance rejects (REJECTED_NOISE) more than 1 - `min_kept_share` of a photo's points, not when a photo keeps less
  for another reason: a crack under static images that fit keeps the stated noise and its refusals. The sentence of a
  set-aside says that crack detection is reduced for the run.
- **Tests.** Run-level tests for the two D3 marks, the "some" and "tainted" photos (FIX-SEEDR B2) and the ladder after
  a set-aside (FIX-STATICR W2). `ladder.predictions` moved unchanged to `kdic.robust.neighbours` (KR-155).

## TRAIN8 fix round, unit FIX-STATIC (unreleased; ruling 240 D4): static images, progress, lost patches

The strict profile is untouched: no value, status, flag, digest, golden or tolerance of a strict run moves, and
`k-dic analyse` calls a strict run exactly as before. Under the robust profile:

- **A stated noise the photos far exceed (RQ8R B1).** Static images measure the sensor noise; loaded photos differ by
  far more, and under that noise the robust run was refused outright (RQ8's series) or kept 33 % of its values in
  5.6 times the time (the open-hole record). The stated noise is now tried first and set aside, for the rest of the
  run, as soon as a photo solved under it keeps fewer than `min_kept_share` of its points or the series is refused
  under it (`kdic.robust.noise_choice`); the series is then solved as a run without static images. The result's
  noise source is then the engine's own estimate, robust.json's "noise" and one summary sentence say why. On the
  open-hole band (three photos) the run with static images takes 1.5 times the run without (was 5.6) and gives its
  values.
- **One progress line per photo.** A `progress` callable receives a `kdic.robust.progress.PhotoProgress` (a
  `FieldProgress`) after the engine's solve of each photo and after the ladder of each photo it worked on: photo k of
  n, points kept, marked, lost, seconds so far. `k-dic analyse` prints them under the robust profile ("progress: ").
- **A lost patch climbs the ladder.** A photo that keeps 90 % climbs all the same when its lost points hold a
  connected patch of at least `RobustOptions.min_lost_patch` (4 [prop]) lattice points; a photo with a few lost
  points gets the light climb (neighbours and relaxed acceptance at the run's subset) (`kdic.robust.patches`). This
  also gives back, marked, the few points the high-pass prefilter cost on glare_spots_L3 and nov11_strain_steps_30.
- **The run's notes** (`kdic.robust.notes`) say when a match prefilter is on and which noise the values stand on.
- **Time.** The ladder of a photo shares its image pair and noise tables between its subset sizes (the engine's own
  pair-part cache): 50 s in place of 119 s of ladder on two photos of the open-hole band.
- `kdic.robust.run._preflight` moved unchanged to `kdic.robust.preflight.at_start`.

## TRAIN8 fix round, unit FIX-SEED (unreleased; ruling 240 D2, D3): honest marks in the robust profile

The strict profile is untouched: no value, status, flag, digest, golden or tolerance of a strict run moves. Under the
robust profile:

- **A repeating pattern (D2).** A photo whose every seed is ambiguous keeps its values only when they agree with the
  motion of the photos before within half the pattern's period (`kdic.robust.ambiguity`); else they are given back
  and the photo is solved again from that motion, without the whole-image search, or refused with its sentence. Every
  value of such a photo is marked KEPT_LOW_QUALITY and states a sigma of at least the period (times the number of
  ambiguous photos it stands on), including every point a ladder rung adds. robust.json's frames carry "ambiguity".
- **HIGH_UNCERTAINTY (D3).** New flag bit 12 (4096): a kept value whose 3 stated sigma reach 0.5 px, or whose sigma is
  unknown, carries this warning mark; a value more than max(0.25 px, 3 sigma) from its neighbours' prediction first
  gets that distance into its sigma (`kdic.robust.marks`). Every export names the bit in its flag list.
- **ADAPTED_SUBSET is information.** The run's summary lists the warning marks (KEPT_LOW_QUALITY, HIGH_UNCERTAINTY,
  RECOVERED) on its "marked:" line and every other bit on an "information (not a warning):" line.

## TRAIN8 robustness, unit RQ6 (unreleased; D-166 to D-166e): strain and mm output that survive imperfect fields

No displacement, strain of record, digest, golden or tolerance moves: `metrology.strain`, the run's record
(kdic-refresults/2, px) and every result file's canonical arrays are unchanged. What changes for a user:

- **mm by default (D-166c).** With an image scale in the run, `k-dic figures` and `kdic.make_figures` draw
  displacement in mm (`--units auto`, the new default; `px` and `mm` stay available by name), and a figure's document
  records the unit drawn. The CSV export has the mm columns first (x_mm, y_mm, u_mm, v_mm, ...), px beside, and a
  `# displacement:` line with the scale and its source text; HDF5 and MAT name `displacement_unit` and `displacement`
  and MAT gains the mm variables (listed under "derived", read by `kdic.io.mat.read_derived`). Without a scale every
  file says "px (no image scale in this run ...)". The NPZ export stays the canonical px record.
- **The scale from a known width (D-166d).** `k-dic scale --width-mm W --edges A,B [...] --source TEXT --out FILE`
  (or `--px-per-mm S`) writes a kdic-scale/1 file; `k-dic analyse --scale FILE` puts it into the run's settings with
  its source text (`Scale.note`, absent from the settings document when unset, so no existing document or
  settings_id moves; shown in the report's scale row). `kdic.scale_from_width`, `kdic.scale_from_px_per_mm`,
  `kdic.load_scale`.
- **Robust fields.** `k-dic fields RUN` and `kdic.robust_fields(result, settings)` (kdic-robust-fields/1): the
  normalised median test marks OUTLIER points (kept, exported, left out of strain fits by default;
  `kdic.post.outliers`); strain on incomplete windows by a quality-weighted least-squares plane (at least 5 usable
  points off one line, never across a mask or a DISCONTINUITY point, also at nodes whose own point is missing), with
  flags and a stated enlargement factor of its uncertainty (`kdic.metrology.strain_robust`); an optional display
  fill whose values are INTERPOLATED and live in columns of their own (`kdic.post.gapfill`); maps with every flag
  marked (`--maps`, `kdic.post.robust_maps`). The post-processing bits are `kdic.post.quality.PostFlag`, an array of
  their own (`post_flags`) beside the record's flags; `kdic.status.Flag` is unchanged.
- Interface pin moved: tests/test_s7_interfaces.py `test_analyse_cli_defaults` gains `scale=None` (old: no such
  key; new: `--scale FILE`, default None; why: D-166c, D-166d).

## TRAIN8 unit RQ5: robust matching on poor patterns and uneven light (unreleased; D-166 to D-166e)

Every option is off by default, and a run without it is the run it was: the settings document, the settings_id, the
guide key, every reported array and the result digest are unchanged (the whole kdic suite passes with no expectation
moved). What every run does see: `meta.flag_bits` of a results file names two more bits, 10 ADAPTED_SUBSET and 11
KEPT_LOW_QUALITY, set only by the options below.

- `Subset.adaptive = AdaptiveSubset(max_size, step=10, sigma_target_px=0.05, keep_low_quality=True,
  keep_zncc_min=0.5)` (GPG row A6; `kdic.core.adaptive_subset`). Each point starts at the smallest subset of the
  ladder S, S + step, ... <= max_size whose predicted translation uncertainty meets the target, and a point that ends
  FLAT, DEGENERATE, REJECTED_NOISE, MAX_ITER, DIVERGED or SINGULAR is solved again on the next size before it is
  marked. A point reported on a larger subset has flag ADAPTED_SUBSET, and its size is in
  `blocks["adaptive_subset"]["subset_size"]` and in adaptive_subset.npz of the run folder. With `keep_low_quality` a
  dense point that converged but failed the acceptance at every size (ZNCC >= keep_zncc_min) is reported with flag
  KEPT_LOW_QUALITY and sigma_u, sigma_v multiplied by sqrt(max(1, znssd_ratio)). Why: on the 11 Nov 2026 demo images
  (hand-sprayed speckle, 2.4 to 3.0 features across 21 px) most of the field was empty. Measured on a synthetic pair
  of that kind (2.7 features across 21 px, low contrast, known motion, 150 points): 128 accepted and an RMS error of
  0.098 px at a fixed 21 px; 150 accepted and 0.048 px with adaptive subsets (sizes 21 to 51 px).
- `ImageOp.match_prefilter(name, sigma, size=None)` in `image_filtering` (GPG row A2; `kdic.image.match_prefilter`),
  applied by the engine to both images of every pair: "highpass" and "local_contrast" against light that changes
  inside a subset, "gaussian" against noise. The zero-normalised criterion already removes one gain and one offset
  per subset (KR-010 (a)); these are for what it cannot remove. Measured (21 px subset, 150 points): light whose ratio
  between the two images changes by 12 % across a subset: 27 accepted and 0.29 px RMS without, 132 accepted and
  0.044 px with highpass sigma 6 px (coarse pattern). Stated bias on a noise-free pair with 2 % stretch, where the
  unfiltered solve is exact: at most 0.007 px RMS and 0.0005 px mean (highpass and local_contrast sigma 6 to 16 px,
  gaussian sigma 1 px); bound SRQ5.match_prefilter_bias = 0.01 px. Gaussian sigma 1 px against noise of 8 GL: RMS
  0.167 -> 0.095 px. A Gaussian run is a smoothed run: without a noise model of images prepared alike it takes
  KR-011's fallback acceptance and reports no predicted sigma. GPG row A2's own `gaussian` op is still refused.
- `kdic.robust_matching.profile(settings)` returns the settings with adaptive subsets (up to min(3 S, S + 40) px)
  and the highpass prefilter (sigma S / 3 px) on.
- Refused rather than ignored where an option is not applied: `kdic.solve_points`, and with it the noise-floor and
  budget commands that call it; the exact form of the strain sigma and of `neighbour_rho` (the stationary form
  stays). The discontinuity tests judge an adapted point on the settings' subset.

## TRAIN8 extras, X3-LOADS: force with every photo (unreleased; package version 0.1.0.dev1)

- New command `k-dic loads RECORD ... --out DIR` and API names `kdic.loads_table`, `kdic.gauge_strain` and
  `kdic.write_loads` (D-167f X3): one row per photo of an acquisition record with its time since the operator's start
  mark, the testing machine's stroke and force interpolated to that time, the force uncertainty from the time link
  (carried through the local force rate), the nominal stress of a stated cross-section and the mean axial and lateral
  strain of a `k-dic gauges` gauge; outputs loads.csv, loads.json (schema `kdic-loads/1`), a figure and a manifest.
  Without a machine record the stroke implied by a stated constant speed is given, marked "derived from the stated
  speed". New modules `kdic.post.machine_record` (a tolerant reader of the machine's exported table),
  `kdic.post.photo_times`, `kdic.post.loads` and `kdic.post.loads_out`; guide `docs/LOADS.md`. Post-processing only:
  no analysis result, default or canary digest moves; no existing module is edited.
- LOADS-FIX (12 Nov 2026, after the real machine exports of 11 Nov arrived): the stroke column is chosen by its name
  and its length unit (the machine's `%` columns are left out; equal columns give the first; different ones are
  refused; a note says which was read), so the exports read without `--stroke-column`; a record with several start
  marks is linked at the first by default, with a note; rows of frame_times.csv without a file name (photos missed in
  a camera drop-out) are left out and counted; a journal line that is not a JSON object, or a mark without an integer
  host time, is refused instead of crashing; the default offset uncertainty is 1 s [prop] (was 0.3 s); the machine
  record's notes reach the command's output; docs/LOADS.md section 6 carries each check's result on the real
  exports. New module `kdic.post.machine_units` (moved unchanged out of `machine_record`). Post-processing only.
- LOADS-FIX2 (12 Nov 2026, after the review of LOADS-FIX): `k-dic loads` prints notes and refusals with what the
  console cannot encode replaced (no UnicodeEncodeError on a cp1252, cp437 or ascii stream); a stroke column in a
  unit K-DIC does not know is refused again until `--stroke-unit` gives it (only a known non-length unit such as
  `%` is left out); stroke columns are compared within half their last printed digits, a blank one is called
  blank, and a header bracket that is a name gives way to the units row; a row of frame_times.csv with a capture
  time but no file name has its own note; the figure draws Korean header names with an installed Hangul font (else
  the column by its position and unit) and states the engine's version and "development build"; photos before
  the machine's Start get the record's first sample, "at rest, before Start". New module
  `kdic.post.machine_stroke` (the stroke choice, moved out of `machine_record`). Post-processing only.

## Plan S7b, S7 part 2 for Lab Release 1.0 (unreleased; package version 0.1.0.dev1)

- Lane VSG-CONTRACT (TRAIN7), lead rulings 105 (g), 112 (d) and 153 (a): `k-dic vsg-study` and
  `kdic.metrology.vsg_study.vsg_study` write the study schema `kdic-vsg-study/2` (FR-049's "study schema the
  VSG-CONTRACT lane lands"), which adds to /1 `measure` (G-1, the settings' strain measure), `record` (G-2, RECORD or
  NON-RECORD with its reasons, the join of the record blocks of every analysis the study ran; an analysis without one
  counts as "no record class"), `noise_factor` and `undersampling_steps` (G-5, the two factors the rules applied) and
  `series.cut[k].start_px` (G-3, the arc length from the line's first vertex to the cut's first kept sample, so
  `start_px + distance_px` is the distance along the line). The two factors are named constants owned by the study,
  `NOISE_FACTOR = 3` (Caution 5.5) and `UNDERSAMPLING_STEPS = 3` (Caution 5.6); `row_verdict` reads them, and
  `rule_label` and `labels()` build the rules' label from them when the study runs, so the label states the rule the
  document records. The contract `validation/contracts/kdic_s8_outputs.schema.json` and its package copy gain
  `vsg_study_2` and `vsg_record` (announced in plans/logs/S89_NOTES.md at landing); /1 stays unchanged and
  readable: `floors_io` checks an explicit kind (`kdic-vsg-study/1`, `kdic-vsg-study/2`) as that version only, and
  the bare kind `vsg-study`, which kdic's one reader passes (`k-dic report`'s attached documents,
  `report/attached.py`), accepts either, so a /1 folder made before this lane still attaches. The line cut
  (`cut_samples`, `cut_profile`) moved unchanged into `kdic.metrology.vsg_cut` (KR-155's 400 lines) and is
  re-exported by `vsg_study`. No number moves: both factors stay 3, every label keeps its bytes, and no tolerance,
  golden or calibrated value changes.
- TRAIN8 unit T8-PAT (D-166, D-167a; advisory, KR-084): `kdic.image.pattern.pattern_report` sees through uneven
  light and glare. Every field it had keeps its value bit for bit (checked against 998e21cb on 19 inputs). Beside
  them it now carries `normalised` (the same pattern measures on the locally normalised image, a 31 px z-score over
  the unclipped ROI pixels), `light_gradient` and `clipped_fraction` (each its own line in `lines()`), and `advice`
  (the smallest odd subset with three features across, GPG2 5.2.7; a doubtful advice keeps its value with a mark);
  `cautions()` gives the warnings of the measure the advice stands on. New options `saturated=` (the reader's map)
  and `normalise_window=`; new module `kdic.image.pattern_light`. On frame 0 of the 11 Nov 2026 open-hole record
  the report read 39 % dark, 1.8 features across 21 px and a 483 px autocorrelation width; it now also reads 48 %,
  3.8 and 5.1 px, a light gradient of 2.9x, 9.8 % clipped, and advises a subset of at least 19 px. No number of an
  analysis moves: nothing in the engine reads the report.
- Step I's landing, lead ruling 134 (b): R2-e's test (KR-050 (c) on translation_kr050c) asserts the design z of
  S7B.md:835, z >= 9.14 per component, from V2's recorded per-increment sigma 0.00590 px and b(0.25) 1.548e-4 /
  1.546e-4 px (cited, never fitted) over the n points compared, and logs it with the stricter z on K-DIC's sigma_acc
  (an upper bound). On the registered case (n 1170): design z 9.2224 (u) / 9.2105 (v), stricter 7.9896 / 7.9957.
  Test only; no number moves.
- Step I's landing, lead ruling 134 (d): tests/test_reference_partitioned.py and tests/test_api_inputs.py are split
  under KR-155's 400 lines (test_reference_partitioned_data.py, test_api_inputs_preview.py), the tests moved
  unchanged (5598 collected ids before and after, the same apart from the module path); the docstring line of
  `kdic.sweep` is wrapped. No number moves.
- Step I's landing, lead ruling 131 (b) (2): `kdic.sweep(..., floor_noise=...)` without `floor_images` is refused
  before any run, with the sweep's other refusals ("floor noise ... a floor noise is given but no static images"). It
  was accepted and ignored: with no static images there is no floor run to use it. No number moves.
- Step I's landing, lead ruling 129 (b): every floor of static images takes ruling 127 (b)'s rule through one helper,
  `metrology.floors.floor_noise` (a given noise, else the static images' own model, as `k-dic analyse --static`
  builds it), which `static_floor` uses. The sweep's floor link (`k-dic sweep --floor A B`,
  `kdic.sweep(floor_images=...)`) analysed its static images with the sweep's own noise argument (S5's single-image
  estimate when none was given); its floor run now takes the static images' own model unless `floor_noise=` is given,
  and the members keep the sweep's noise. The VSG study's floor at each VSG (`k-dic vsg-study --static`,
  `vsg_study(static=...)`) takes the same rule; a given `noise` still reaches every analysis (lead ruling 58 1.29
  (a)). Why, as ruled: one floor has one floor_id wherever it is measured. The noise model is not a setting, so no
  settings_id moves. Wave 5's review probe, ST2 S 9 line (`--subset 9 --line 250 --shape-function affine6`): the
  sweep's floor_id `203a75d6` -> `b8e8c904`, which `k-dic noise-floor` and the floor run made with `--static REF
  NOISY2` give; u spatial sigma 0.021553494384 -> 0.021548210833 px; settings_id `d7863326` before and after. The
  VSG study's floors on test_vsg_study_inputs' synthetic series do not move (9 of 9 rows equal); no VSG study or
  sweep output is stored or pinned. The KR-083 pre-test already passed the same model and is unchanged.
- Step I's landing, lead ruling 127 (b): the floor of static images is measured with the noise model built from those
  same static images. `metrology.floors.static_floor` gives the engine
  `image.noise_model.build_noise_model(reference_static=...)` of its static images, as `k-dic analyse --static` builds
  it, unless the caller passes `noise`; so `kdic.noise_floor`, `k-dic noise-floor` and `k-dic run --static` get it,
  and the KR-083 pre-test keeps the model it passes (built from the same static images). Why, as ruled: static images
  are a static pair by construction, and S5's single-image estimate is a fallback with no bound on its error. The
  noise model is not a setting, so no floor's settings_id moves. On S8v's four Star floor pairs (store f85f4a5c)
  `k-dic noise-floor` and `k-dic calibrate` of the floor run made with `--static REF NOISY2` now give one floor_id
  each, the floor run's: ST2 S 9 line `b8e8c904` (noise-floor gave `203a75d6`), ST4 S 9 line `a1b86aa7` (`b2f12099`),
  ST4 S 39 line `5cb64519` (`1b1f48f8`), ST4 S 9 band `bd73744d` (`96ee50cd`). Their u and v spatial sigmas as
  noise-floor measures them move by at most 5.33e-6 px (ST4 S 9 line v 0.0221088670 -> 0.0221035377 px), the points
  the single-image own-node rule had withheld returning to CONVERGED (1990, 1990, 1960, 5970 -> 1991, 1991, 1961,
  5973). That withholding is a cost of the own-node rule on crack-free single-image static pairs, stated beside ruling
  118's cost below: 1, 1, 1 and 3 points on these four pairs, 6 of the 11916 points their static-pair runs accept; it
  withholds a point and never gives a number (ruling 87 (c)). `validation/criteria/provisional/
  s7b_discontinuity.json`'s `derivation.single_image_own_node` states it; text only, no value moves.
- Step I's landing, lead ruling 123 (b): the runs_26oct fixture folders (`kdic/tests/fixtures/figures/runs_26oct/
  p20_DSC00098`, `p25_DSC00104`) are re-recorded with their `rerecord.py` on step I's code, after DISC3's round 5.
  The reason, as ruled: the gated acceptance (e414f11a, already in step I's base fa77247d; k_acc 1.83 -> 1.13 with
  k_acc_ungated 1.83 in the effective block), not TRAIN5, which the committed folders predate; and DISC3's
  single-image rules. The effective settings_id moves `5f494d58d460` -> `4c654ba1b223`
  (`test_figures_rundata.py::test_the_26_oct_run_folders_are_accepted` pins the new one); the requested id
  `36174093ff10` is unchanged. Status counts, committed -> re-recorded: p20 CONVERGED 56, MAX_ITER 282, DIVERGED 114,
  DISCONTINUITY 9214 -> CONVERGED 289, MAX_ITER 282, DIVERGED 114, REJECTED_NOISE 8981; p25 CONVERGED 14, MAX_ITER 16,
  DISCONTINUITY 9636 -> CONVERGED 590, MAX_ITER 16, REJECTED_NOISE 9060 (DISC2's counts, and the 26 Oct runs'; u and
  v bit-equal to the 26 Oct runs at every converged point). Result digests `450dca8f76a5` -> `9c897ea2af04` (p20) and
  `bf32ee73cfa9` -> `7fcf44e1145a` (p25). Their diagnostics state the guide's reach for 285 and 586 points.
- Step I's landing, lead ruling 125 (c): the guide-reach sentence of the single-image own-node rule (the entry on lead
  ruling 123 (a) below) names the points it covers: "crack check by the guide not available for K points: the guide
  reached N of M nodes", K the accepted points the rule spared in the frame because the guide solved no node in their
  neighbourhood (on the full photos p20 285, p25 586, cs3 136 and cs10 86, the points the rule withheld before
  DISC3's round 5). `k-dic report` and `report_for_result` state it with K. No threshold on the guide's reach is
  introduced: the sentence stands wherever the rule spared a point. `validation/criteria/provisional/
  s7b_discontinuity.json`'s `derivation.single_image_own_node` gains the rule's neighbourhood condition (lead ruling
  123 (a)) and this sentence; text only, no value moves. Only the state text of tests (a) and (b) changes; no status,
  u or v of any run moves.
- Step I's landing, lead ruling 101 (a)(1): TRAIN5's CF-3 retention test (`kdic/tests/test_field_solver_retention.py`;
  AUD2 CF-3, carried into `core/frame_loop.py` at the trial merge) follows D-k's fixture rule (lead ruling 78 (a)): its
  series is the float render stated at `sup.FS10` (peak 701 GL), not a uint8 render clipped at 255 (about 9800 of
  90000 pixels per image), which D-81b's saturation exclusion masked entirely ("MASKED 200"). Its own digests are
  re-recorded on step I's code with the CF-3 change undone and are equal with it: result `641be429` -> `f31c4469`
  (2 frames) and `26d8a074` -> `2427f5d6` (8 frames), noise_model `2deb00c6` -> `bea8f183` and `5dadb6aa` ->
  `8f575744`; acceptance `324e9617` and `d3b0f518` unchanged. The CF-3 assertions are unchanged (at most 2 solvers
  alive, not 8; a flat peak) and fail on the undone code (8 alive). The nocov mark (lead ruling 120) stays. These are
  the test's own digests, not product goldens; no engine value moves.
- Step I's landing re-records the training project's settings under the defaults in force (lead rulings 89 (b), 80 (a)
  and 95 (c); ruling 101 (a)(3)): `make_training.py settings --date 2026-11-02` writes `training/settings.json` with
  S7b's seven settings fields at their defaults, so its settings id moves from `7563fd13...b95dae` to
  `bddf7237...bf2111` (the default id of `AnalysisSettings()` above). Only settings.json, its SHA256SUMS line,
  limits.json's two settings hashes (`applies_to.settings_id`, `applies_to.inputs["settings.json"]`), LIMITS_BASIS.md
  (the re-record listed after 2026-11-01's) and FROZEN_SHA256 change; the re-record did not refuse, so no setting the
  limits apply to and no limit value moves, and every image and truth file is byte-equal. `training/tests/
  test_version.py` re-pins SETTINGS_ID, SETTINGS_SHA256, LIMITS_SHA256 and SHA256SUMS_SHA256 with ruling 89 (b) as the
  reason and lists both re-records; README.md's "Versions" and reference_run/README.md name the second re-record.
- Step I's landing, lead ruling 118 (b) CW-2: `kdic/tests/test_notebook.py`'s floor check (its line 105) moves to the
  one stamp of ruling 112 (b)(4). The quick-start notebook's floor is stamped with the floor run's effective settings
  (`ea4a6d4f...` on the training project, where the run's settings are `bddf7237...`), so the test now asserts that
  this id is `floors._bound` of the run's settings and that A10 binds the floor COMPLIANT (in the notebook's report
  and on the floor made again in the test), instead of equality with the requested id.
- Step I's landing, lead ruling 112 (a): STRAIN-25L's round-2 review gap GW1 is a test
  (`test_strain_unequal_scales.py::test_the_floor_of_a_displacement_qoi_under_unequal_scales_carries_no_strain_label`):
  a displacement-only floor under unequal scales carries no strain label and equals the equal-scale floor (kills
  mutant R10, the label on every QOI's floor). No code changes.
- Step I's landing, lead ruling 99 (ee): the S7b pin file's rule (`kdic/tests/test_s7b_interfaces.py`) says that a
  pinned signature change is announced by a notes file or by a lead ruling that names it; ruling 99 (a) is the
  announcement of 8c79ae29 (`image_base=None` in `_analyse_run.run`'s pin). No pin changes.
- Step I's landing, lead rulings 112 (c)(5) and 118 (a): `validation/criteria/provisional/s7b_discontinuity.json`'s
  derivation gains the ROI-edge rule of tests (a) and (b) (`derivation.test_a.roi_edge`, `derivation.test_b.roi_edge`,
  the text of plans/logs/STEPI_DISC3.md 8.5) and the single-image own-node rule (`derivation.single_image_own_node`,
  from its 8.1 and ruling 118 (a)(3), (6)). Text only: alpha_field, the thresholds and every other value are unchanged.
- The single-image own-node rule (the entry on lead ruling 112 (c)(1) below) withholds a point only where the guide
  solved a node in the point's neighbourhood: a node inside its subset (Chebyshev distance below S / 2), an own node
  or a lattice neighbour of one, whose status is CONVERGED or a solve that failed (not NOT_REACHED, REJECTED_NOISE or
  MASKED). An unreached own node is then a local hole, not a guide that never spread (lead ruling 123 (a)). On the
  full 26 Oct photos the guide left 4098 (p20) and 4095 (p25) of 4103 nodes NOT_REACHED, and the rule had withheld
  285 of 289 and 586 of 590 accepted points; on the K-DIC-controlled series 136 (frame 3, a static pair) and 86
  (frame 10, +5 px). Default runs of these four pairs now give DISC2's counts (p20 CONVERGED 289, p25 590, cs3 27332,
  cs10 19817; no DISCONTINUITY). V1's b9 points (384, 296) and (384, 300) stay withheld (accepted guide nodes 7 and 8
  px away, inside the 21-px subset). A frame where the rule spared an accepted point this way states, in tests (a)
  and (b)'s state (diagnostics.json `discontinuity.per_frame[].tests_run`, and the run's for its first frame), "crack
  check by the guide not available: the guide reached N of M nodes" (N: the guide nodes not NOT_REACHED or MASKED; M:
  all its nodes); `k-dic report` and `report_for_result` state each distinct such sentence. The own-node words of
  that state name the condition. Why the guide reaches so few nodes on these photos (its nodes refused as noise stop
  the spread, inferred) is not changed. Numbers move only at points the rule no longer withholds (DISCONTINUITY ->
  CONVERGED, u and v restored); plans/logs/STEPI_DISC3.md, round 5. `fires_c` moved to `core.discontinuity_sides`
  unchanged (KR-155).
- Discontinuity test (c)'s smooth-field allowance takes the largest curvature that consecutive usable guide nodes show
  on the predicting node's own side, from the node outwards over the prediction distance, instead of the curvature
  between the node and the next node only (lead ruling 118 (a)(4), option B; `core.discontinuity_sides.allowance`).
  The window never reaches towards the tested point, so the faces of a step still give no allowance. Measured
  (plans/logs/STEPI_DISC3.md sections 8.2 and 10): default runs of VD-SY-SIN S49 and VD-SY-CHIRP S29 no longer mark 236
  and 15 points DISCONTINUITY; VD-C2-ST4 S19 270 -> 49; the Star rows' frame 2 lose most (c) flags; D6-D8 and D13's
  true-crack detections are unchanged. Test (a)'s flags on the smooth strips stay (ruling 118 (a)(5)). The allowance
  only grows, so (c) can only flag fewer points; u and v are unchanged.
- A run whose noise model is S5's single-image estimate states the cost of that path (lead ruling 118 (a)(1)): in the
  record's diagnostics, tests (a) and (b)'s state (diagnostics.json `discontinuity.tests_run` and every frame's) is now
  "not run: single-image noise estimate (S5's fallback; no bound on its error). crack detection reduced: tests (a) and
  (b) need a noise measurement from a static pair; on this run points beside a crack may be reported valid, with
  errors up to about 0.1 px in the synthetic check; measure the noise from a static pair for crack work. own guide
  nodes unsolved: a point S6 accepted whose own guide nodes are all unsolved or unreached is withheld as
  DISCONTINUITY with no test bit." The last sentence names the own-node flag, which carries no test bit (ruling 118
  (a)(6); no contract change). `k-dic report` of such a run folder (this text or DISC2's shorter one) states the
  crack-detection sentence among the report's statements; a folder whose diagnostics.json cannot be read says so.
  `kdic.report.run_report.report_for_result` (the quick-start notebook's report) states it too for such a result, from
  its diagnostics block (lead ruling 122 (a)).
  "about 0.1 px" is the measured synthetic maximum: 0.076 px on V1's b9 case and 0.091 px on D0's ROI, frame 1 (the
  next entry; plans/logs/STEPI_DISC3.md section 9). Numbers are unchanged. The runs_26oct goldens, re-recorded at step
  I's landing, carry the new text.
- On the single-image path (S5's single-image noise estimate: tests (a) and (b) not run), a point that S6 accepted
  (CONVERGED) whose own guide nodes, the nodes at Chebyshev distance below the guide step (its node at a node, its
  cell's corners in a cell), are all ones the guide never solved to convergence or never reached (a status other than
  CONVERGED, REJECTED_NOISE or MASKED) is withheld: DISCONTINUITY, its prior status CONVERGED kept, no level-1 test bit
  (lead ruling 112 (c)(1), a regression of the single-image gate below). On VD-SY-CRACK img 0 -> 1 with no noise model
  (V1's test_b9: S = 21, lattice 4, guide step 1) the straddlers (384, 296) and (384, 300), whose own nodes are
  NOT_REACHED, had been reported CONVERGED; they are withheld again. They are 2 of the straddlers that the
  single-image gate returned to valid (35 of 155 on that case; 29, 2 and 3 of 114 on D0's ROI; the gate's entry
  below). A node refused as noise does not count (lead ruling 118 (a)(3)); on the measured single-image runs the rule
  withholds no other point (VD-SY-4PB S49, VD-SY-SIN S49, VD-SY-CHIRP S29, the real crop p25, VD-SY-CRACK on D0's and
  D13's ROIs at the default guide). plans/logs/STEPI_DISC3.md, round 2.
- Memory: the ROI-edge rule's pixel masks (`core.residual.roi_keep`, `roi_edge`) gather BLOCK points at a time, so a
  frame no longer holds (n, N) int64 row and column arrays for every point (2627 MiB at 2000 x 2000 px, S = 49, step
  8; 434 MiB after, the 109 MiB bool result included). Values are unchanged (lead ruling 112 (c)(3)).
- Discontinuity test (a) reads a subset's residual only over its pixels at Chebyshev distance greater than track M's
  exclusion margin (tap reach + m, rule 7: 11 px at interpolant degree 3, 19 px at 5) from every pixel outside the
  run's ROI, with its nu scaled by their fraction; test (b), whose own ratio is S6's over the whole subset, is not
  judged at a point whose subset comes within that margin. A point away from the ROI's edge takes the same arithmetic
  as before (lead ruling 105 (e), V1's S-4). On VD-SY-4PB with its material mask as the ROI (S = 21, lattice 7, a
  static-pair noise model), tests (a) and (b) marked 40 to 74 points a frame DISCONTINUITY, all on the first lattice
  row, whose subsets end on the material's edge row: there the current image's samples carry the background beyond
  the material within the interpolant's reach (subset residual 59.6 to 78.8 times the noise on that row, about 1 on the
  others), and S6 had rejected most of them as noise. With the change they keep their prior status (0 flags). A step
  across a band still flags its straddlers by test (a) where part of their subset lies within the margin. Runs
  without a ROI are unchanged. plans/logs/STEPI_DISC3.md.
- Discontinuity tests (a) and (b) are not run on a run whose noise model is S5's single-image estimate (no noise
  given; tests_run "not run: single-image noise estimate (S5's fallback; no bound on its error)"); test (c) runs.
  Step I's wave-2 review: a default run of the 26 Oct a7 II pair p25 (a rigid +5 screen px shift of a monitor
  speckle) marked 9636 of 9666 points DISCONTINUITY, every one by test (a) (threshold 1.2756 at nu 1318; r_a median
  2.90 over the 9060 points S6 had rejected as noise, 1.65 over its 590 accepted points). Tests (a) and (b) read the
  residual against the model's chi-square null, which a single-image estimate does not bound; on real photos the
  residual of a rigid registration exceeds it from image content that does not follow the motion, and S6 already
  reports it as REJECTED_NOISE. The flagged points keep their prior status. Runs with a noise model from static
  images or a given sigma are unchanged (every synthetic discontinuity test). plans/logs/STEPI_DISC2.md.
  This is a ruled change of the detector's default rule (lead ruling 103 (a)) to S7B_TRACKS section 1, "Detection
  is on by default", whose only reduced state was "no noise model: (b) only"; a single-image (lower-confidence)
  noise estimate is now a second reduced state, "(c) only", and the run's diagnostics state it in tests_run. Its
  cost is accepted and disclosed with the review's numbers: on test_discontinuity_field's synthetic step pair, 15
  of 15 straddling points move from DISCONTINUITY to REJECTED_NOISE; on VD-SY-CRACK img 0 -> 4, 24 of 45 straddling
  points flagged becomes 9 of 45 (with the case's static noise model it stays 24 of 45). Correction (lead ruling 112
  (c)(1)): a flagged point's status moves from DISCONTINUITY to its prior status, so a point whose prior status was
  CONVERGED newly reports as valid. Measured extent (lead ruling 118 (a)(2), the review's B-1; plans/logs/
  STEPI_DISC3.md section 9): on VD-SY-CRACK with no noise model, straddlers (D0's rule) that f7c66a1a withheld and
  this gate reports CONVERGED are 35 of the 155 on V1's b9 case (img 0 -> 1, S = 21, lattice 4, guide step 1; 0 on
  img 0 -> 2 and 0 -> 4) and 29, 2 and 3 of the 114 on D0's ROI at default settings, frames 1-3 (0 on frame 4 and on
  D13's ROI, img 0 -> 4); no non-straddler moved this way. Of them the single-image own-node rule (this section's
  second entry) withholds 2 again, b9's (384, 296) and (384, 300); the rest stay valid, a disclosed cost (ruling 118
  (a)). Their |v - v_true| has median 0.025-0.027 px and maximum 0.076-0.091 px, against the intact CONVERGED points'
  median 0.003-0.004 px and 99th percentile 0.011-0.015 px of the same runs. Beside this cost, the own-node rule's
  cost on crack-free single-image static pairs (lead ruling 127 (b)): it withholds 1, 1, 1 and 3 accepted points on
  S8v's Star floor pairs ST2 S 9 line, ST4 S 9 line, ST4 S 39 line and ST4 S 9 band analysed as single images, 6 of
  the 11916 points their static-pair runs accept; it never gives a number (ruling 87 (c)), and the floor of static
  images is measured with their own noise model, where the rule does not run (this section's entry on lead ruling
  127 (b)). For crack detection, measure the noise
  from a static pair (or give it); a default run on single images runs test (c) only, and states so (the first
  entry). The committed runs_26oct goldens (`kdic/tests/fixtures/figures/runs_26oct`) are re-recorded at step I's
  landing with this reason (rerecord.py): their status counts move as listed in plans/logs/STEPI_DISC2.md section 4;
  u and v are unchanged.
- Step I's merge of main 9fe3607a (TRAIN3, TRAIN4; lead ruling 91 (h)) re-records the S7 canaries once more
  (`validation/harness/canaries.d/S7.json`, `kdic/tests/test_canaries_field.py`; invariant I5). Both sides had
  re-recorded them: this branch for S7b's seven settings fields (the step-I entry below), main for the gated
  PROVISIONAL acceptance on the field path (unit S6.1-L and lane lowc-land, lead rulings 58 1.9 and 72 (d): the guide
  key hashes the applied rule document, and the settings echo carries k_acc 1.21 with k_acc_ungated 1.83 and
  noise_share_gate 0.5 at S = 31). On the merged code the guide digests move from `0dc2d38b` to `01fc07c0` (VD-SY-TR
  pair), `33669c4c` to `d0901cab` (Star 1 strip), `1a98adda` to `ba851edd` (VD-AX-SMOKE shift) and `92084434` to
  `46192560` (VD-AX-SMOKE quadratic12), and the echoed settings_ids from `9535bbd6` to `bddddcdf` (the first two),
  `ae988a10` to `1d849860` and `cf048074` to `8f4b1e3b`. Every result digest, point count and accepted count is
  unchanged. The training item of the step-I entry below is undone at this merge: training/ is main's (lead rulings
  80 (a), 89 (b), 91 (g)). X0's extraction digests (`kdic/tests/test_s7b_extraction.py`, VD-SY-TR) move by the same
  cause, the guides only: single reference `c771ac13`, `9a1f07ae` to `b4da251b`, `a725d491`; incremental `9e2e49e8`,
  `97b5b8ae`, `b3301ad1` to `198bdb71`, `bf34ce00`, `2c3075f1`. The result digests, every array digest and the point
  and accepted counts equal the goldens, through `solve_field` and `analyse` alike.
- Discontinuity test (a) no longer reads an intact field's curvature as a discontinuity (lead ruling 78 (a), step I
  class 6). On S8 B's sinusoidal VSG fixture (u = 0.5 sin(2 pi x / 48), S = 21, affine) test (a) flagged 90 of 169
  points, against the rule's own field bound of 1.8e-5 for any flag on that frame: its chi-square null holds only
  when the shape function represents the warp, and an affine subset leaves a second-order misfit that grows with
  the curvature. Test (a) now reads the residual less its least-squares fit on the directions of a smooth warp one
  order above the run's basis (`core.residual.beyond_smooth`: the reference gradients times every monomial up to
  the basis degree + 1, with the grey-level offset and gain), and test (b) scales the point's own ratio by the same
  share. A projection only lowers the residual energy, so alpha_field, the Bonferroni level, the thresholds and the
  field bound stand unchanged; residual_norm (KR-217) is unchanged. In an affine run the projection is skipped where
  the guide shows no curvature across p: the misfit that the gradient difference of p's left and right predicting
  nodes predicts for the subset (`core.discontinuity_sides.hessian`) is below 1 / nu, one of the null's degrees of
  freedom (the null already leaves 2 + n_p of them unremoved). There test (a) reads e itself, so a straddler between
  rigid or affine faces keeps its full power: with the projection everywhere, D7's splice at t = 0.5 px, S = 21 left 3
  of D0's 14 judged straddlers unflagged (k_max 1; 0 before the change, 1 with the gate). Test (c) had the same defect: its first-order
  predictions over >= S miss an intact field by the second-order term, with opposite signs across an inflection
  (S8 B's inputs fixture, u = 0.5 sin(2 pi x / 96): 48 points flagged by (c) alone) and by u_xy d_x d_y where a node
  lies off p's row. A miss now counts beyond z sigma_pred plus the node's smooth-field allowance
  |h_aa| d_a^2 / 2 + |h_ab d_a d_b|, the Hessian column estimated from the gradient difference between the node and
  the next usable node beyond it on its own side (`core.discontinuity_sides`, which also takes `_rows` and
  `_side_nodes` unchanged for KR-155's 400 lines); a node without such a neighbour does not predict. Both nodes lie on
  the node's side of p, so a step's faces give no allowance. A run with curvature can report fewer DISCONTINUITY
  points than before (status and the diagnostics' `tests` move there; nothing else). Tests:
  `test_discontinuity_field.py::test_an_intact_curved_field_is_not_flagged_within_the_rules_own_bound`,
  `test_discontinuity_smooth.py::test_c_never_fires_on_a_sinusoid_across_its_inflections`,
  `::test_the_allowance_is_the_second_order_term_from_the_node_s_own_side` and
  `::test_hessian_is_the_guide_s_curvature_across_the_point` (new); `test_vsg_study.py` and
  `test_vsg_study_inputs.py` run again.
- Two settings fields, landed together so that every `settings_id` changes once (plan S7b I0 item 2, risk 2):
  `Reference.average_n` (int >= 1, default 1; GPG row A3, KR-052: the static images averaged into the reference;
  a value above 1 is refused before any run in this build, plan S7b-2) and `AnalysisSettings.discontinuity =
  Discontinuity(level=1, alpha_field=None)` (row kdic.discontinuity, KR-090: level 1, the subset tests, is the
  default, so detection is on in every run; levels 2-4 are refused "not in this build", KR-091; `alpha_field` None
  takes the PROVISIONAL value of plan S7b track D's file). Table 6.2 gains the kdic.discontinuity row, and row A3
  names an averaged reference. `kdic.Discontinuity` is public.
- Every `settings_id` changes, because the canonical form gains the two fields. The golden id of
  `AnalysisSettings()` moves from `7563fd13...b95dae` to `0bfd8bac...561fda`
  (`kdic/tests/test_settings.py::test_default_settings_id_golden`). The settings documents recorded in
  `validation/harness/canaries.d/S7.json` move from `f1cc4152` (VD-SY-TR pair and Star 1 strip) to `b8835e2f`, from
  `892f8cff` (VD-AX-SMOKE shift) to `a49c3200` and from `635c3527` (VD-AX-SMOKE quadratic12) to `3256e049`, and the
  effective settings_ids of their summaries from `eb376715` to `6010907b`, from `60fb4e23` to `0fbb438e` and from
  `4fdb0164` to `2b728861`, so `from_document` refuses them and `kdic/tests/test_canaries_field.py` fails until they
  are re-recorded. Main's
  training project (`training/settings.json`, the frozen `limits.json`) moves from `892f8cff` to `a49c3200` (S7's
  L-1, the lead's re-freeze). `canaries.d/S6.json` states its settings_ids as metadata only. These goldens are
  re-recorded once, after X0's `Compat` switches (track X) move every id again on lane/S7b, at the integration step
  (plan S7b section 2, "Rebase" (4)); on main the two land as one change. No result digest, guide key or guide
  digest moves: `result_digest` covers the arrays only, the guide key hashes neither the reference row nor the
  discontinuity row, and the four S7 canaries replayed with their settings rebuilt under the new fields give their
  golden result and guide digests. The key of K-DIC's seeded routines (`kdic.seeds.local_job_key` of the inputs and
  the settings_id) moves with the id, so a run whose seeding falls back to ORB or AKAZE features may seed elsewhere
  (lead ruling 27 (a)'s side item for S7b: a seeding key free of the step).
- The frame loop and the run path of `kdic.analyse` moved, unchanged in behaviour, into `core/frame_loop.py` and
  `commands/_analyse_run.py` behind `core.frame_context.FrameContext` (plan S7b I0 item 4); the result, guide and
  array digests on VD-SY-TR equal those before the move (`kdic/tests/test_s7b_extraction.py`).
- Every frame runs `core.frame_hooks.after_dense` (saturation exclusion, then discontinuity detection); until tracks
  M and D land their functions are no-ops recording the state "stub", so no value moves. A result gains the optional
  `residual_norm` (F, P) (KR-217; NaN where not CONVERGED; outside `result_digest`) and nested items in its
  `diagnostics` (discontinuity, masks, compat), `reference` (average_n, reference_images, update_frames, schedule,
  trigger, k_upd) and `labels` (guide) blocks; `RESULT_BLOCKS` is unchanged.
- Every complete run folder holds `diagnostics.json` (kdic-run-diagnostics/1) and `diagnostics.npz` (the per-point
  test bits, prior statuses and saturation masks), and `residual_field.npz` when asked, each written after the result
  files and before `provenance.json`, listed there and in the manifest, with the run_id, the result digest and the
  release identity; contract `validation/contracts/kdic_s7b_outputs.schema.json` (approval by the lead pending).
  `commands.analyse.RUN_FILES` gains the two diagnostics files.
- `k-dic analyse` gains `--reference partitioned|leapfrog` with `--every`, `--auto` and `--leap`, `--average-n`,
  `--interpolant-degree 3|5`, a repeatable `--seed X,Y` (S10R R-02), `--strain-method WG|CD|PLS1|PLS3|FE_triangle`,
  `--strain-window` and `--strain-measure` (row A9, STAGE_B_SEAMS J4) and `--residual-field`
  (`commands/_analyse_options.py`); the partitioned, leapfrog and averaged references are refused before any run in
  this build. `_analyse_options.settings_from_argv(argv)` builds the settings and ROI mask of an option list exactly
  as `k-dic analyse` does (S8's predictor stream). There is no `--job-key` option (lead ruling 27 (a)). Without the
  new options the settings, and their settings_id, are those of S7's CLI.
- Refusals: the partitioned (periodic and automatic), leapfrog and averaged references are refused before any run,
  "not in this build" (`core.reference_schedule.refusal`; plan S7b-2 builds them). Every other engine text that named
  "Lab Release 1.1" now reads "not in this build" (masks, non-integer points, `single(frame != 0)`, MAT export), and
  `kdic.analyse` refuses a format it does not write into the run folder with the fix `k-dic export RUN --format ...`.
  The two `breadth_first` compat texts read "not in this build" too since X0 (below).
- OpteCAL compatibility (KR-140), the refusal version of plan S7b X0 (track X): `Compat` gains
  `unscaled_convergence`, `float32_coefficients`, `tm_sqdiff_seed` and `roi_erosion` (bool, default False, after
  `gain` and `c_metric`), each refused when set, "not in this build" (`core.compat.refusal`; track X builds them at
  S7b-2), so no entry ignores one; `Propagation.breadth_first` is refused before any run and by the guide in the same
  form, and `core.reference.LAB_1_1` is gone. `k-dic analyse` gains `--compat optecal-1.0.8`, refused in this build
  (the profile sets every switch), and a repeatable `--compat-switch NAME` (`commands/_compat_options.py`): gain,
  c_metric and tap_rule run, the others are refused. `core.pair_prep.prepare_pair` applies `core.compat.float32_pair`
  (the same pair in this build) before the exclusion margin. Every `settings_id` moves again: the default from
  `0bfd8bac...561fda` to `bddf7237...bf2111`. Because the guide key hashes the compat switches, every guide key and
  guide digest moves too, while no result digest or reported array does: on I0's VD-SY-TR cases
  (`kdic/tests/test_s7b_extraction.py`) the single-reference guides move from `a8032d67`, `6c926453` to `5b8dc3c0`,
  `7faeb439` and the incremental ones from `aa9d3f63`, `a9a53590`, `c042f819` to `d6b00e92`, `c412007e`, `5f7f2941`,
  with the result digests and every array digest equal to the goldens. Those guide goldens and the S7 canaries are
  re-recorded once, at the integration step (plan S7b section 2, "Rebase" (4)); no golden is edited here.
- OpteCAL compatibility (KR-140), plan S7b track X (X1, X2): every switch runs and none is refused "not in this
  build". `Compat.unscaled_convergence` (the IC-GN convergence test on the increment's true-derivative norm,
  1e-4, 25 iterations; `core.icgn` gains the kernel argument), `Compat.float32_coefficients` (`compat.float32_pair`),
  `Compat.tm_sqdiff_seed` (`core/compat_seed.py`; `Seed.method` "tm_sqdiff"), `Compat.roi_erosion`
  (`grid.roi_mask_for`), `Propagation.breadth_first` (`core/compat_wave.py`, with the 8-neighbourhood; refused before
  a run with 4) and the C classes of `Compat.c_metric`, which now decide the acceptance (`compat.c_status`). The
  profile `--compat optecal-1.0.8` sets every switch and is named, with the switches on, in the diagnostics compat
  block, provenance.json and every export (npz/HDF5 meta, a CSV comment line). No settings field, settings_id,
  guide key or default digest moves: a default run is unchanged bit for bit (its compat block stays
  `{"switches_on": []}`, its provenance and exports carry no compat entry).
- Step I, item D-k (lead ruling 78 (a)): the four I0 stub-state pins re-recorded. Track M's built masks block states
  w_max's state "PROVISIONAL" where I0's stub wrote "stub", and the run folder's `masks.saturation_exclusion` is the
  engine's sentence ("saturation exclusion (D-75c): 0 of N point solutions MASKED ...; no saturated pixel in any
  image" on S7's fake world) where the stub wrote "not applied" (`kdic/tests/test_s7b_seam.py` 2,
  `kdic/tests/test_s7b_run_folder.py` `[single]`, `[incremental]`; plans/logs/S7B_M.md item 20, group A). No value
  of the engine moves.
- Step I re-records, once, for S7b's seven settings fields (`Reference.average_n`, `Discontinuity.level` and
  `alpha_field`, `Compat.unscaled_convergence`, `float32_coefficients`, `tm_sqdiff_seed`, `roi_erosion`; lead rulings
  44 (d) and 78 (a), classes 3 and 5; lane stepi-rerec, plans/logs/STEPI_REREC.md). Each re-record shows that only
  these fields move it:
  - The golden id of `AnalysisSettings()` moves from `7563fd13...b95dae` to `bddf7237...bf2111`
    (`kdic/tests/test_settings.py::test_default_settings_id_golden`). Without the seven fields its identity payload
    hashes to `7563fd13...b95dae` again.
  - The S7 canaries (`validation/harness/canaries.d/S7.json`, `kdic/tests/test_canaries_field.py`): each settings
    document is rebuilt with its stored values unchanged and the seven fields at their defaults. The documents move
    from `f1cc4152` to `05e44498` (VD-SY-TR pair and Star 1 strip), from `892f8cff` to `38a058f8` (VD-AX-SMOKE
    shift) and from `635c3527` to `170995ba` (VD-AX-SMOKE quadratic12), and the summaries' effective settings_ids
    from `eb376715` to `9535bbd6`, from `60fb4e23` to `ae988a10` and from `4fdb0164` to `cf048074`. The guide
    digests move (`5229ab4a` to `0dc2d38b`, `3a1cd8a5` to `33669c4c`, `e96d5790` to `1a98adda`, `2c1619e7` to
    `92084434`) only because the guide key hashes X0's four Compat fields: with those cut from the key, every
    recomputed guide digest equals the recorded one. Every result digest, point count and accepted count is unchanged.
  - X0's extraction digests (`kdic/tests/test_s7b_extraction.py`, VD-SY-TR): only the guide digests move. The
    single-reference guides move from `a8032d67`, `6c926453` to `c771ac13`, `9a1f07ae` and the incremental ones from
    `aa9d3f63`, `a9a53590`, `c042f819` to `9e2e49e8`, `97b5b8ae`, `b3301ad1`; the result digests, every array digest
    and the point and accepted counts equal the goldens, through `solve_field` and `analyse` alike. Only the guides'
    `key` array moves, by two causes: X0's four Compat fields in the key's compat block (X0's `5b8dc3c0`, `7faeb439`
    and `d6b00e92`, `c412007e`, `5f7f2941` above, which every S7b lane tip still gives), and the applied acceptance
    rule's `source` text in the key, which names landed S6's package-data copy `kdic/core/s6_k_acc.json` (S6's R-04
    fix, lead ruling 20 (c)) instead of `validation/criteria/provisional/s6_k_acc.json`, the same move that
    re-recorded the S7 canaries' guide digests at S7's landing (lead ruling 42 (a)). With both undone, in chain order,
    every recomputed guide digest equals the I0 golden.
  - The training project's suggested settings (`training/settings.json`, the training owner's document, ruling
    78 (a) class 5): rebuilt with every stored value unchanged (so `seeding.uniqueness_ratio` stays null, S7's L-1
    is not decided here) and the seven fields at their defaults; its settings_id moves from `892f8cff...df5c3` to
    `38a058f8...8c2e`, and its line in `training/SHA256SUMS` from `168e6e10` to `7017b287`. The frozen
    `limits.json`, `LIMITS_BASIS.md` and `FROZEN_SHA256` are unchanged: `limits.json` still binds the old
    settings.json bytes and settings_id (`applies_to`), which the lead re-freezes with L-1 (D-65a).
  - The self-test fixture of `k-dic verify self` (`kdic/_selftest/settings.json`, S9 part R's document, ruling 78 (a)
    class 5): S9R_selftest_band.md defines its settings as the release defaults with S = 21 px and a 21 px lattice,
    and `test_verification_self.py` checks exactly that. S9 R wrote it on a base before S6's ruling 6 and S7's
    ruling 11, so beside the seven fields at their defaults two stored values move to the release defaults:
    `solver.max_iter` 500 -> 50 (ruling 6) and `seeding.uniqueness_ratio` null -> 1.1 (ruling 11). Its settings_id
    moves from `6906294e...d4d9` to `d8030573...5096`. `golden.json`, regenerated by `tools/make_selftest_golden.py
    golden`, moves only its `settings_id`: the result digest `efbcddcd...`, u, v, the machine record and the advisor
    values are byte-identical, and `k-dic verify self` passes (n-conformance r = 0.9189, band [0.7111, 1.3422]).
- Step I, item D-k, class 1 (lead ruling 78 (a)): each synthetic fixture states a full scale at or above its own
  grey levels. Track M's saturation exclusion (D-81b, `core.pair_prep.saturation_maps`) reads a pixel at or above the
  stated full scale as saturated and masks every subset within reach of one; the S6 and S7 float renders (default
  spots of 80-160 GL on 40 GL) peak at 268-941 GL but stated the 8-bit 255, so 43 tests saw MASKED points. Float
  fixtures now state the 10-bit full scale (`FS10 = 1023.0` in `kdic/tests/_full_scale.py`, re-exported by
  `_s6_support`); fixtures written as 8-bit files, and test_screen_noise's pair whose 8-bit FLAT threshold
  (tau = 0.50 GL/px) is the subject, keep 255 with smaller spots (amplitude 40-80 GL, spots of 20-80 GL) and, for the
  files, a guard that no grey level is clipped (`uint8_file` or an assertion). No tolerance, golden, baseline or
  engine value moves (16 test files and the support module; plans/logs/STEPI_DK.md).
- Step I, wave 2: FIG's re-records for S7b's seven settings fields (lead rulings 44 (d) and 91 (d), classes 5 and
  18; lane stepi-fig, plans/logs/STEPI_FIG.md):
  - The real run folders of `test_figures_rundata.py::test_the_26_oct_run_folders_are_accepted`. The two 26 Oct a7 II
    pairs (`p20_DSC00098`, `p25_DSC00104` of `validation/monitor_speckle/results/2026-10-26_manual`) predate the seven
    fields, so their settings.json fails its own settings_id; they are that experiment's record and stay as they
    are. Both pairs are re-run by this tree's K-DIC (`kdic/tests/fixtures/figures/runs_26oct/rerecord.py`: the same
    photos, sha256 checked; the 26 Oct settings.json with only the seven fields added at their defaults; the same
    exports and facade call as s07) into complete run folders in `kdic/tests/fixtures/figures/runs_26oct/`, which
    the test now reads in place of the folders beside the data root. The requested settings_id moves from
    `3e0358dacb64` to `36174093ff10` and the effective one from `d2dbde51df6a` to `5f494d58d460`, both equal to
    `AnalysisSettings.from_dict` of the stored documents. The points are the same 9666 per pair; every point
    CONVERGED in both runs has bit-equal u and v. The statuses move: S7b-D's discontinuity test (a) (level 1,
    PROVISIONAL alpha_field 1e-3) flags every 26 Oct REJECTED_NOISE point and 233 of 289 (p20) and 576 of 590 (p25)
    26 Oct CONVERGED points (reported to the lead; the test checks the folders' acceptance and settings_ids only).
  - FIG's golden images (`kdic/tests/fixtures/figures/golden/`, `test_figures_golden.py`), regenerated with
    `KDIC_FIG_REGENERATE_GOLDEN=1`. Only the footer's run id moves: it is `local-` + 16 hex of the job key of the
    image hashes and the settings_id, which the seven fields move (map_u and cuts `local-bbea20cac017cf3c`, summary
    `local-6e8eba41eb4021f1`; the result digest `315e9b0a55b3` is unchanged). Before the re-record, every pixel that
    differs from the old golden lies on the footer line carrying the run id (map_u 14777, cuts 14777, summary 16279
    pixels); no other pixel moves. sha256: map_u `9eda6f11...` -> `9bfd5bc7...`, cuts `1058ad2a...` -> `e1bc61c8...`,
    summary `e20b5a5e...` -> `92164f10...`.

## Lab Release 1.0 integration and the `kdic.api` facade (unreleased; package version 0.1.0.dev1)

- Teeth T2 (ARCH 7.10, gap RR-08; lane TEETH-T2): `KDIC_MUTANT=T2` makes the IC-GN warp translation-only. The
  increment solves the translation block of the reference Hessian and every gradient term stays zero (the
  initial warp's gradients are dropped); FA-GN refuses the mutant. `SolverOptions.translation_only` carries it
  from `solve_points` and `PairSolver`, as T12's fastmath. Off (the default) nothing changes: no digest moves.
- New public names in `kdic.api` (and as `kdic.<name>`), registered after the command names and never shadowing
  one (spec 002 plan, lead rulings 1-2; `contracts/kdic_engine_api.md`): `Refusal` (rule, cause, fix, next step,
  subject, `rule_id`), `SeriesRefused` and `RunRefused` (ValueErrors carrying `.refusals`), `open_series`,
  `preview_points`, `advisor_noise`, `StrainSpec`, `release_info`, `RefusedError`, `STATUS_NAMES`, `check_run`,
  `run_analysis`, `strain`, `noise_floor` and `replay_run`; also `kdic.api.refusal_from_engine` and
  `kdic.api.RULES`. `kdic.Cancelled` and `kdic.FieldProgress` are S7's command names (`commands/analyse.API`); the
  facade no longer declares `Cancelled` again, which made `kdic.api` raise RegistryError on the merged tree
  (INT-R4, S7's landing precondition I-7). The facade computes no number: every array is the engine's.
- `k-dic report` (`report_run`, the window's "Save report") gains `## Valid points per image`: each analysed
  image's valid points (n of N and %) from the run's result file, and a warning naming every image without a
  valid point, so "complete" never stands alone over empty images (lead ruling 61 (b)). It needs only the
  result file's `valid` array, names images by number when `images` or `frame_index` are absent, and is left
  out when there is no `valid`. With no `hardware.json`, GPG Table 6.1's H1 (camera), H2 (image size) and H9
  (exposure time) come from the sealed record named in `run_info.json` (`kdic.report.record_rows`); every other
  row stays "not provided" (KR-200). No digest moves.
- `kdic.check_analysis` takes the run's `noise`, `full_scale`, `progress` and `cancel` (lead ruling 60 (c), (d);
  G-7, G-8): it seeds frame 1 once, as `analyse` will, refuses a noise or full scale `analyse` refuses without
  seeding, reports the seed search to `progress` and stops on `cancel` (`kdic.Cancelled`). Without them it is
  unchanged. `check_run` takes `progress` and `cancel` too and calls it; the facade no longer reaches S7's private
  `commands.analyse._refusals`. PREP's T041: settings whose crop op does not declare `positions_frame = "analysed"`
  are refused before a run starts by `check_analysis` and `analyse` alike (rule "preprocessing settings"). No digest
  moves.
- Import cycle (ruling 60 (e)): `kdic.io.provenance` and `kdic.api` import submodules by their full name, so
  `import kdic.io.provenance` works first in a fresh interpreter (it went through `kdic.__getattr__` to `kdic.api`).
  Step I class 19 (lead ruling 91 (f)): S8's `metrology/budget.py`, `metrology/calibration.py` (`kdic.seeds`) and
  `metrology/strain.py` (`kdic.status`), and S9's `commands/run.py` (`kdic.api_run`) import those modules by their
  full name too. The same module objects are bound; no behaviour or digest moves.
- `run_analysis` is `kdic.analyse` after `check_run`; with a run folder it writes `run_info.json`
  (`kdic-api-run/1`: interface, labels, record, noise and mask inputs), after the manifest and bound to it by
  sha256, and `error.json` (`kdic-api-error/1`) when the run ends in an error. `replay_run` re-creates such a run
  after checking every image by sha256, and compares the result arrays and the result digest.
- `check_run` returns exactly the refusals `run_analysis` raises (review round 1, R1-W2): with a run folder also an
  explicit point list, arrays without files and a file listed twice (by path or by content, as `open_series`);
  an unknown export format always. Next steps read "check the run again", in a script as in the GUI.
- `check_run` takes `noise` and `full_scale` (review round 2, R2-W1), and `run_analysis` passes both on, so a run
  the engine would refuse for either is refused as `RunRefused` before any folder is made (it made the folder,
  then raised a plain ValueError or TypeError and left `error.json`). New rule ids `noise` (None, a NoiseModel, or
  an int or float sigma_I, finite and >= 0) and `full scale` (a given full_scale is a finite number > 0; without
  one, every pair of the run, each deformed image with its reference, needs a full scale: the reference image's own
  integer full scale, or else both images are integer arrays of one dtype, whose maximum is taken; so float images,
  such as float32 TIFF files or float arrays, need `full_scale`; review round 3, R3-G1). Both call the engine's own
  checks (`commands/solve_points._noise`, `core/screen._full_scale`), so they cannot drift.
- `kdic/tests/test_canaries_s6.py` recomputes S6's in-process canaries (`canaries.d/S6.json`), which the harness
  leaves to kdic's tests; both digests hold.
- Float image files without a full scale stay the "full scale" refusal of `check_run` and `run_analysis`, before
  any folder, on the tree with S6 and S7 merged (INT-R4, R3-W2): `kdic.check_analysis` now seeds frame 1 and meets
  S6's own sentence there ("give full_scale (grey levels) for float images ..."), which `check_run` leaves to its
  own full-scale rule, with the full_scale it is given; `refusal_from_engine` maps that sentence to "full scale".
- New rule id `seeding` in `RULES` (INT-R4; S7's `core.seed.NoAcceptedSeed`, KR-042): a frame without an accepted
  seed is its own refusal, with the engine's cause and fix and the facade's next step, never "engine refusal"; the
  engine's own "; next step: ..." clause is no longer read into the fix. So is `ambiguous seed (KR-216, lead
  ruling 11)` (S7's `core.seed.AmbiguousSeed`).
- `check_run` seeds frame 1 as the run seeds it, with the run's `noise` and `full_scale` when either is given
  (INT-R4 review round 1, CW-1): `kdic.check_analysis` seeds it with neither (and float arrays not at all), so
  `check_run` returned [] for runs that `run_analysis` then refused under "seeding" (two unrelated float speckles
  with full_scale 65535; float arrays; a sigma_I of 300 GL that makes every seed subset FLAT), and refused under
  "seeding" a run its own full scale seeds (12-bit data in uint16 files with full_scale 4095). With noise or a full
  scale given, `check_run` takes `check_analysis`'s checks without its seeding, so frame 1 is seeded once, not
  twice (INT-R4 review round 2, G-7: a 4000 x 6000 uint16 pair took about 230 s with noise and 125 s without).
- The fix of the rule `a7 II RAW input` reads "Use a build with the RAW reader; do not convert the RAW files
  yourself (User Manual 4.11).", as the User Manual says (4.11, 10.14 N6); it said "or export TIFF images".
- An image file of the series that cannot be opened or decoded is the "image file" refusal of `open_series` and of
  `check_run` with a run folder, naming the file, never an exception of a reader (INT-R4; S7's landing precondition
  I-8, PENDING_FIXES F-18; S7 check 5 CW-5 (c)): `open_series` states an empty file, a cut or damaged TIFF and a file
  held open by another program as S7's `UnreadableImageError` ("<name>: the file cannot be read (<cause>); fix:
  <fix>"; it raised cv2.error, struct.error or PermissionError), K-DIC's own refusals unchanged; `check_run`'s run
  folder rules leave a held file to `check_analysis`'s refusal (they raised UnreadableImageError).
- The run report states the acceptance the run applied (INT-R4; lead ruling 13, ANALYSE review R1-W3, KR-026):
  `kdic.report.run_report.build_report` takes `acceptance` (the result's `acceptance` block, which
  `report_for_result` passes) and restates Table 6.2's row kdic.acceptance through S7's
  `kdic.report.acceptance.with_applied`, in the markdown and in the kdic-table62/1 document: the applied rule with
  its status and basis, the configured one beside it with the difference named; without the block, that the rule is
  not recorded. It never prints the configured value alone (a default run applies the PROVISIONAL k_acc 1.83, not the
  configured 1.5).
- `k-dic report` (`report_run`, which the GUI's "Save report" writes verbatim) starts with the Lab Release label line
  of `kdic.release` (INT-R4; ANALYSE review R1-G4; spec 002 FR-002), as every export and the run report core do.
- Status and held-out texts by lead ruling 32 (d) (INT-R4; D-74, D-74c, D-64d): `kdic.release.VERIFICATION_STATUS`
  and the run report's status read "no verification record yet: formal verification in progress (S10)" (no later
  release named; after S10 the KVR label); the held-out guard (`kdic.io.heldout.GUARD`, its docstring, its refusal
  and the facade's rule words) reads "refused in the app; only the S10 harness in gate mode runs these images
  (D-64d, D-74)", with no "available from" release. `heldout_sha256.json` was rebuilt by `kdic.io.heldout_build`
  (its `available_from` is that sentence; nothing else changed; `--check` matches). The guard's behaviour is
  unchanged.
- `kdic.default_acceptance_rule()` (lead ruling 90 (a); DEFAULTS-GATED round 2): a read-only description of K-DIC's
  default acceptance rule, the rule a run applies when the acceptance field's origin is "default": noise-referenced;
  form `k_acc_n/1` with parameters alpha, c_rho and c_h (the PROVISIONAL file's); on a subset of N pixels whose noise
  share exceeds `noise_share_gate` (core/icgn.py ANDERSON_GATE, 0.5) the threshold min(k_acc(N), `k_acc_ungated`),
  and `k_acc_ungated` (the file's 1.83) elsewhere; `k_acc(n_pixels)`, `form_value()`, `to_dict()`, `describe()`.
  A PROVISIONAL file whose c is not c_rho c_h is refused. kdic-defaults/1 amendment (the harness's defaults record):
  a gated default's acceptance.k_acc states this form, `{"form": "k_acc_n/1", "parameters": {...}}`, never a scalar,
  and `kdic-verify defaults check` compares the record's form, gate and ungated threshold with this description.
  Checked against KR-026: kdic.Acceptance, AnalysisSettings and every settings_id are unchanged; settings are
  validated as before; the effective settings echo and the requested settings in every output are unchanged; no
  setting is altered silently. No digest moves.

## Plan S7, field engine for Lab Release 1.0 (unreleased; package version 0.1.0.dev1)

- Package version 0.1.0.dev1 (D-65b: Lab Release 1.0 ships as 0.1.0.devN, a development build before the verified
  0.1.0), in `kdic/__init__.py` and `pyproject.toml` together; `kdic.release.is_lab_version` accepts it.

- `kdic.analyse`, `kdic.check_analysis`, `kdic.run_state`, `kdic.export_result`, `kdic.load_result`; `k-dic analyse`
  and `k-dic export`. Grid and point sets (KR-040), FFT-ZNCC seeding with trial rotations, ORB fallback with one
  OpenCV thread and the derived seed, and the uniqueness ratio (KR-042, KR-043, KR-216); a batched top-K guide on a
  settings-only lattice with its key and digest, and independent dense solves with a retry ladder (KR-041, KR-044,
  KR-060); single and incremental references with composition to frame 0, quadrature sigma_acc and lost tracks
  (KR-050, KR-051, KR-101); CSV, NPZ (refresults/2) and HDF5 exports and the run folder (KR-110, FR-019, FR-024),
  each file carrying the label "Lab Release: formal verification in progress" and the code identity.
  `kdic.Cancelled` and `kdic.FieldProgress` are public names too (the GUI's facade).
- Incremental sigma_acc is an upper bound (S7 review r1, CW-1): consecutive increments share an image, so their errors
  partly cancel and the quadrature sum over-states the chain error (on VD-SY-TR, 12 images: about 1x at frame 1,
  3x at frame 11). The result's `labels.sigma`, and every exported file, say so, citing lead ruling 10. KR-051 (a)
  is restated for Lab Release 1.0 (lead ruling 10, plan mutation 16): the reported incremental sigma bounds the chain
  error from above at every frame; its +-20 % agreement clause moves to Lab Release 1.1 with a telescoping rule
  built from S6's separate reference and current noise terms.
- An ambiguous seed never wins over a unique one: the other candidates of its ROI component, then the feature
  fallback, are tried first (S7 review r1, CW-2; KR-216). An ambiguous seed is refused by default (lead ruling 11):
  `Seeding.uniqueness_ratio` defaults to 1.1 (`AMBIGUITY_RATIO`; it was None), and a component whose only accepted
  seeds are below it refuses the run with rule, cause, fix ("place the seed on a unique feature, or set
  uniqueness_ratio below 1.1 to accept an ambiguous seed, flagged") and next step (`kdic.core.seed.AmbiguousSeed`).
  `kdic.check_analysis` seeds frame 1 to report it, and `kdic.analyse` seeds frame 1 before writing the run folder
  (the run reuses that pair and seed); a later frame's ambiguous seed stops the run naming the frame. A ratio below
  1.1 uses a seed between it and 1.1, and None any accepted seed, as a flagged last resort, reported in
  `labels.warnings` and every exported file (the CLI prints `labels.warnings` on stderr, but it has no seeding
  option, so from the CLI an ambiguous seed is always refused). The default settings change, so the golden
  `settings_id` of `AnalysisSettings()` changes from `892f8cff...df5c3` to `7563fd13...b95dae`. On main the
  training project (D-65a) still stores the old default: `training/settings.json` (uniqueness_ratio null) and the
  frozen `training/limits.json` both carry settings_id `892f8cff...df5c3`; whether they are re-frozen for the new
  default or kept at ratio null on purpose is the lead's decision (S7 check 3 L-1), not yet recorded here. The S7
  canaries replay their recorded settings documents (uniqueness_ratio null), so no canary digest moves;
  `canaries.d/S6.json` still states settings_ids of the old default as metadata.
- A seed is also ambiguous when its runner-up, the best FFT-ZNCC window outside its footprint at the winning trial,
  refined like the seed, passes the ARCH 6.1 acceptance more than S // 2 px from it (S7 check 3, CW-3). The integer
  peaks alone miss a repeat of the texture that sits nearer the integer grid than the true match: on VD-SY-TR binned
  2 x 2 (speckle about 3.3 px) a repeat 250 px away beat a true match half a pixel off by 1.14-1.15, and the default
  returned a converged field off by the repeat with no flag. Such a seed is refused by default and above (the refusal's
  cause names the second place, and both kinds when some seeds of the component were refused by the ratio and the
  others by a second place), and with a ratio below 1.1 or None it is the flagged last resort; its reported uniqueness
  stays the integer ratio. Cost: one more guide solve per accepted seed. No canary digest moves.
- A spread second tier of seed candidates (lead ruling 64 (a), lane S7-SEED). Seeding tried only the 8 most textured
  guide nodes of a ROI component (`MAX_CANDIDATES`), at the trial angles and then at the feature-fallback angle; when
  all of them failed the acceptance, the frame got no seed and stayed empty, although many of its other nodes would
  pass. On the 26 Oct monitor record (a7 II, ROI 1400,300,700,700, default settings), frames img_000012 and
  img_000013 had 0 of 3721 points for that reason: monitor moire made the most textured nodes fail the noise test
  (run wf_2a3cdc78-a0f). Now, when that first tier gives no accepted unique seed, the best-textured node of each cell
  of a 4 x 4 grid over the component (`SPREAD_CELLS` [prop]; not a first-tier node) is tried, in texture order, the
  same way and under the same acceptance, uniqueness and second-match rules; no bar moves. Given seed positions get no
  second tier. Results that move: only frames whose first tier gave no accepted unique seed, which were empty (no
  accepted seed) or used a flagged ambiguous last resort, or refused the run with `AmbiguousSeed`; such a frame is now
  seeded when a spread node passes. On the record, img_000012 and img_000013 now accept 1070 and 855 points, seeded
  at the 1st and 11th spread candidate; img_000003 and img_000016 are byte-identical. No canary digest moves, and
  frames seeded by their first tier are byte-identical (test_seed_spread.py's before/after tests). Cost: at most
  MAX_CANDIDATES + 16 candidates per component, twice with a feature fallback, and only on a frame whose first tier
  fails (on the record about 3.3 s per candidate at a 2012 x 3012 image: 9 s and 34 s more on those two frames).
  A frame where no seed passes in either tier keeps its `NoAcceptedSeed` refusal (KR-042), but its attempt count and
  exit reasons now include the spread tier: up to 2 x (8 + 16) = 48 attempts per ROI component with a feature angle
  and 24 without, where there were at most 16 and 8 (on the record, "16 attempt(s) ... REJECTED_NOISE 16" before),
  and such a frame takes longer to refuse (+46 s measured at 2012 x 3012 without a feature angle: 8 to 24 solves).
- Dense blocks of 128 points per thread (256-16384) and a cancel check between the retry rungs, so a cancel waits
  about one block's time on any PC (S7 review r1, GW-1; SC-007). The block never changes a value.
- Refused, naming Lab Release 1.1: `Propagation.breadth_first`, partitioned and leapfrog references,
  `Reference.single(frame != 0)`, non-integer point lists, crack/hole/exclude masks.
- New canaries, in S6's in-process form (lead ruling 1 of `plans/S7_LAB_TRACKS.md`), in
  `validation/harness/canaries.d/S7.json`, recomputed by `kdic/tests/test_canaries_field.py`; each holds the
  `result_digest` of `kdic.analyse` and the guide digest of every frame (N12). The guide digests first recorded are
  given with the ones `S7.json` holds today, re-recorded at the merge of S6 (the canaries item at the end of this
  section):
  - `S7.sytr_pair_affine6` (VD-SY-TR img_00/img_06 16-bit, ROI 600 x 400, step 10): result `648214a6...7508e1`,
    guide `97d16009...7e6dcd`, now `5229ab4a...467ab5`;
  - `S7.star1_strip_affine6` (VD-C2-ST1, x 1500-1899, y 200-299, step 10, sigma_I 1 GL): result `b02e657c...db32fd`,
    guide `a340e60f...a18b4b`, now `3a1cd8a5...9c0c9e`;
  - `S7.smoke_shift_affine6` (VD-AX-SMOKE shift pair, defaults): result `12454f4a...77b840`,
    guide `2a7354d4...2933b8`, now `e96d5790...196983`;
  - `S7.smoke_affine_quadratic12` (VD-AX-SMOKE affine pair, quadratic-12): result `b1118784...d4a605`,
    guide `6cd17232...771af8`, now `2c1619e7...7c9a01`.
  The digests are equal at NUMBA_NUM_THREADS 1, 8 and 24 and under NUMBA_CPU_NAME=generic (KR-044 (a)). They were
  recorded on the S6 snapshot after its fix round 2; if S6's last review changes a number (W1 max_iter, W6, W7),
  they are re-recorded with that reason. No S6 canary changes.
- Pre-landing round (D-79a): no test carries an expected-failure marker. Under KDIC_STRICT_DATA=1 every skip and
  every expected failure of a data test fails (the shared test-tier block; lead ruling 12's exception is withdrawn).
- A frame without an accepted seed is stated, not silent (S7 seed test A9, lead ruling 6; KR-042):
  `kdic.core.seed.NoAcceptedSeed` gives the rule, the cause (the seed attempts and their exit reasons, MAX_ITER with
  the iteration limit), the fix and the next step. When nothing could then be accepted (frame 1 of a run with one
  frame, or of an incremental run), `kdic.check_analysis` returns it and `kdic.analyse` raises it before the run
  folder exists; otherwise it is a run warning (`labels.warnings`, every exported file, stderr) and part of the
  FR-020 error when no point is accepted. On VD-SY-LOWC at S = 39 and the default max_iter 50 every A9 seed stops at
  MAX_ITER and the run is refused, never accepted as wrong; the unmet target (those seeds accepted) is measured by
  `validation/measurements/s7_a9_lowc_seeds.py` for the S10 register (0 of 55 seeds from the five positions over
  the 11 pairs; 2 of 11 automatic seeds). No canary digest moves: no canary run has a frame without a seed.
- A missing or unreadable ROI mask file is an "ROI" refusal, never an exception of the reader (ANALYSE review r3,
  R3-W1; S7 check 5, CW-5 (a); FR-018): a wrong path, a folder, a file without read permission or held open by
  another program, an empty file (OpenCV's cv2.error before) and a TIFF cut inside its header (tifffile's
  struct.error before). The engine reads its input files through `core.fieldtypes.read_input`, which states any
  failure to open or decode a file as an `UnreadableImageError` (a ValueError naming the file, what is wrong and the
  fix). Only K-DIC's own refusals, ValueErrors of a kdic class (an unsupported or held-back image), pass unchanged;
  any other ValueError is an unreadable file too, with its name and the "copy it again" fix (S7 check 6, NW-1):
  tifffile's TiffFileError on a TIFF cut after its header or with a damaged IFD ("corrupted IFD structure" before,
  with no file name and the ROI's fix) and the reader's plain ValueError on a TIFF with no page. A mask file that
  S5's reader refuses itself (UnsupportedImageError: not an image, a TIFF cut inside its strips) is an unreadable
  mask too (`core.grid`), with the fix "save it again as a PNG or TIFF that K-DIC can read (or copy it again if it
  was cut short)", not the ROI's "draw the ROI inside the image" (NW-1); a series image keeps S5's sentence. So
  `kdic.check_analysis`, `kdic.analyse` (before the run folder) and the facade's `check_run`, `preview_points` and
  `run_analysis` refuse such a mask with the sentence "ROI: the mask image file <name> cannot be read (<cause>);
  fix: <fix>".
- An image of the series that cannot be opened or decoded is a refusal naming the file, never an exception of the
  reader (S7 check 5, CW-5 (c); FR-018): an empty file or a TIFF cut inside its header (`kdic.check_analysis` and
  `kdic.analyse` decode every image before the run), and a file without read permission or held open by another
  program (`core.field.inputs` hashes each file), give "<name>: the file cannot be read (<cause>); fix: <fix>" before
  the run folder exists, and `k-dic analyse` prints it without a traceback. A missing file keeps its "images: image
  not found" refusal.
- `k-dic analyse --roi-mask` reads the mask through the same reader and states any mask it cannot use (unreadable or
  unsupported) by the engine's "ROI" rule; `--static A B` reads the static pair through the same reader; and any
  OSError the command meets (for example a run folder that cannot be made) is one line on stderr with exit status 1,
  never a traceback (S7 check 5, CW-5 (b)).
- Float images without a grey-level full scale are refused before the run folder exists (ANALYSE review r3, R3-W2;
  KR-012 (d)): `kdic.analyse` with a run folder checks every pair's full scale first
  (`core.pairsolve.full_scale_refusals`, the rule of `PairSolver.build`), so no incomplete folder is left; an invalid
  full_scale (not a finite number > 0) is refused the same way. `k-dic analyse` takes `--full-scale GL`.
- An invalid image noise is refused before the run folder exists (S7 check 5, CW-6; the class of R3-W2):
  `kdic.analyse` checks it first (`core.pairsolve.noise_refusals`, the rule of `PairSolver.build`: an S5
  NoiseModel, one sigma_I in GL that is a finite int or float >= 0, or None), with or without a run folder, so
  `noise=-1`, NaN or inf and `k-dic analyse --noise-sigma -1` (or nan) leave no incomplete folder.
- A float image without a finite pixel (every pixel NaN or infinite) is refused before the run folder exists, naming
  the file (S7 check 6, CW-7; the class of R3-W2; FR-018): S6 fills each NaN or infinite pixel with the mean of the
  finite ones (`screen.ImagePair.build`), so it refuses such an image, but only inside `PairSolver.build`, after the
  folder was reserved. The image pass of `kdic.check_analysis` and `kdic.analyse`, which decodes every image of the
  run, now states S6's rule for each float image (`core.pairsolve.finite_refusals`, which calls S6's own
  `screen._filled`), so image 0, image 1 or a later frame, given as a file, a LoadedImage or a float array, with or
  without a run folder, and `k-dic analyse --full-scale GL` leave no incomplete folder.
- The acceptance a run applied is what every record states (lead ruling 13; ANALYSE review R1-W3; KR-026): with the
  acceptance origin "default" a run applies the PROVISIONAL k_acc 1.83 (plan mutation 15), not the configured 1.5.
  `k-dic report` (Table 6.2 row kdic.acceptance) and the `k-dic analyse` printout state the applied rule with its
  status and basis, and the configured one beside it with the difference named when they differ
  (`kdic.report.acceptance`); every exported file carries the applied rule (`meta.acceptance`, an HDF5 attribute and
  a "# acceptance:" CSV line). A run folder that records no applied rule is reported as such, never with the
  configured value as applied.
- Every exported file gives the requested acceptance as configured and the applied one as applied (S7 check 7, CW-8;
  lead ruling 25 (i)): `meta.parameters.requested` of the NPZ, HDF5 and CSV files is the settings as configured
  (k_acc 1.5 with the default settings), as provenance.json's `settings.requested`, and `.effective` the applied
  settings (k_acc 1.83). Before, both came from the effective echo, so the NPZ called the applied value the requested
  one. The result's `settings` block records the configured settings under "requested" (`to_dict()`), and S1's
  `io.schema.to_refresults` takes them as `requested` (None: the settings as given). The NPZ meta
  (`acceptance_statement`), the HDF5 attribute and the CSV "# acceptance:" line add "; configured: ... (origin);
  difference: ..." wherever `kdic.report.acceptance.statement` would (`applied(block, configured, origin)`), and
  nothing when the run applied its acceptance as configured. No digest moves (meta is not hashed).
- Held-back images through the engine's reader (S7 landing round, N5; lane RAW's `kdic.io.heldout`, D-64d): a
  held-back image keeps the guard's own refusal through `core.fieldtypes.read_input` (HeldOutImageError), never the
  "cannot be read" sentence. An unreadable list of held-back images (HeldOutListError) passes `read_input` too, and
  `kdic.check_analysis`, `kdic.analyse` and `k-dic analyse` (with `--roi-mask` or `--static` as well) state it once
  in the guard's words, not once per image as an unreadable file with a "copy it again" fix, and the CLI with no
  traceback. No digest moves.
- An exported file names both settings ids (S7 landing round, lead ruling 42 (d); check 8's decision): `settings_id`
  (meta.provenance of the NPZ, the HDF5 attribute and the CSV "# settings_id:" line) stays the id of the effective
  settings, as applied, and `requested_settings_id` is added, the id of the settings as configured, which
  provenance.json's settings.settings_id and the run's job key use. With the default settings they differ (the
  PROVISIONAL k_acc is applied); a file read back without the new key gets no line for it. No digest moves.
- FA-GN fields carry no predicted sigma, as S6's landed solve_points (S7 landing round, the merge of S6; the lead's
  rulings 18 and 19 (d)): `PairSolver.solve(..., uncertainty=True)` leaves sigma_u, sigma_v and cov_uv NaN for
  FA-GN, and the result's `labels.sigma` (so every exported file) is `FAGN_SIGMA_WITHHELD` with
  `record.sigma_withheld` naming it; IC-GN is unchanged. test_pairsolve.py's B1 pins the pair solver to
  solve_points bit for bit again. The digest of an FA-GN field moves (its sigma columns are NaN).
- Canaries (invariant I5): the guide digests of the four S7 canaries move at the merge of S6's landed code, and
  `canaries.d/S7.json` records them again (S7 landing round, lead ruling 42 (a)). Cause: the guide key hashes the
  applied acceptance rule, and S6's R-04 fix (lead ruling 20 (c)) changed that rule's source text from
  `validation/criteria/provisional/s6_k_acc.json` to its package-data copy `kdic/core/s6_k_acc.json`. Every guide
  array (nodes, warps, status, ZNCC, seeds) and every result digest is unchanged, number for number (the pre-merge
  code and the merged code, compared array by array); the fragment's key names main's lock, on which they are checked.
- Opt-in portable runs (lead ruling 73 (a), lane ENGINE-PORTABLE; PKG round 5's blocker 1). A run folder recorded
  each image's resolved absolute path (index.json, the NPZ `images` array and `meta.inputs.images`, the HDF5 and the
  CSV) and provenance.json's `code.worktree` named the checkout, so a reference run made anywhere names that place
  and the release's C2 string scan refuses it. `kdic.analyse(..., image_base=DIR)` and
  `k-dic analyse --image-base DIR` now make a portable run, and the training project's builder
  (`packaging/pkgtools/rel_training.drive`, D-65a) uses it with the training folder as its base. D-109d's reference
  run is made in the frozen bundle by `kdic_gui.training_reference.make_reference` (PKG round 6, not this lane), which
  passes the same base when PKG round 7 applies it (round 2's lane log names the change). Contract amendment (stated here, checked against KR-026), for a portable run only:
  - `index.json` (`kdic-run-index/1`) gains the key `image_base`: the base folder relative to the run folder, POSIX
    form (for example `../..`); each entry's `path` is the image's path relative to the base, POSIX form;
  - kdic-refresults/2 (`images`, `meta.inputs.images[].path`, in the NPZ, the HDF5 and the CSV): the same relative
    paths, where RESULTS_SCHEMA_v2.md section 2 says "full source paths";
  - provenance.json (`kdic-provenance/1`): `code.worktree` is null (the schema allows it); `git_commit`, `dirty` and
    `code_identity` are as in a default run.
  An image outside the base, a base that is not a folder, a portable run without a run folder, a run folder that
  cannot name the base by a relative path (another drive), and a run folder outside the base (round 2: its
  `image_base` would name the folders between them, for example `../../Users/<name>/project`) refuse the run before
  its folder is written, each with rule, cause, fix and next step (`kdic.io.runstore.portable_refusals`). So a
  portable run's `image_base` is '..' steps only and names no folder. Reading: `RunStore.open` resolves a portable
  run's paths against `<run folder>/<image_base>` wherever the tree now lies, and exposes the base as
  `RunStore.image_base` (None for a default run). KR-026's reconstructability holds: the run's index.json and
  settings.json re-create it, after the tree is moved, with the same result digest (test_portable_run.py; on the
  training project, the lane log). The result digest skips `images` and `meta_json` (RESULTS_SCHEMA_v2 section 6),
  so a portable run and a default run of the same images have the same digest. The default (no base) is unchanged,
  byte for byte in index.json, and no canary or digest moves. Signature: `kdic.analyse` gains `image_base=None`
  (the I0 pin in test_s7_interfaces.py, by the lead's ruling 73 (a)).

## Plan S6, subset solver (landed 2026-10-28, unreleased; package version 0.0.1.dev0)

- `kdic.solve_points` and `k-dic solve-points`: subsets solved at given points with IC-GN (the default) or
  FA-GN, with each point's exit reason, the noise-referenced acceptance, degeneracy screening and the
  predicted per-point sigma (IC-GN only, below).
- Default iteration cap: `Solver.max_iter` (and `kdic.core.icgn.SolverOptions.max_iter`) stays 50 (ARCH 6 row 6)
  for Lab Release 1.0, by the lead's ruling 6 of 2026-10-25 (S6 check 4, W10), which supersedes ruling 5. S6 fix
  round 3 had raised it to 500 (ruling 5, S6 review W1: VD-SY-LOWC needs a median of 76 iterations), which changed
  the golden id of the default settings from `892f8cff...df5c3` to `0db0d005...eaabf`; fix round 4 reverts both, so
  against the landed tree the canonical default settings and their golden id `892f8cff...df5c3` are unchanged and
  the S6 canaries keep their recorded settings_ids. Reason: at 500, low-contrast subsets matched against unrelated
  content reach spurious fixed points that pass the noise-referenced acceptance (VD-SY-LOWC: 1 of 1269 at S = 39,
  79-85 at S = 21); at 50 none converge. Known limitation: on low-contrast images more points stop at the cap
  (MAX_ITER, recorded with every other exit reason); KR-011 (d) on VD-SY-LOWC at S = 39 is below its 0.95 target. A
  user may set a higher cap; S5.5 re-decides the default in 1.1.
- DEGENERATE screening (lead rulings 7, 16 and 21 (a), S6 fix round 7): with a noise model, a subset is DEGENERATE
  when the smaller eigenvalue of its translation structure tensor (Scharr's 3 x 3 derivative at the subset's
  interior pixels, the outer one-pixel ring left out) is not significant above its white-noise expectation at
  z = 3.09. Fix round 6's spline-derivative form (ruling 19 (a)) is withdrawn by ruling 21. The S6 canaries are
  unchanged (digests 276b0f9d..., 1c7dedcc...). Measured cost on the development rows: S = 9 affine-6 acceptance
  0.9880-0.9888 against 0.9905-0.9911 without the translation test (VD-SY-TR, VD-SY-NR20; -0.22 to -0.25 %, ruling
  16's accepted cost), S = 21 rows unchanged, VD-SY-LOWC 0.0866 at S = 21 (0.0876) and 0.0703 at S = 39 (unchanged).
  Known limitation (rulings 19 (b), 21 (c)): strictly 1-D textures with sharp edges or with detail of about 3 px or
  finer are not refused and, under sub-pixel motion, can give wrong displacements along the stripes (measured on
  band-limited two-component stripes: a 3.33 px period safe, 3.00 px not; errors up to about 2 px for detail of
  about 3 px or finer; S6 checks 8 and 9, fix round 8).
- The PROVISIONAL k_acc (1.83) ships as package data, `kdic/core/s6_k_acc.json`, a byte-identical copy of
  `validation/criteria/provisional/s6_k_acc.json` that a test checks, so a wheel-installed kdic finds it (the S10
  rehearsal's R-04, lead ruling 20 (c)); the applied rule's source text now names `kdic/core/s6_k_acc.json`. Values
  and result digests are unchanged.
- FA-GN results carry no predicted sigma in Lab Release 1.0 (lead rulings 18 and 19 (d)): NaN in every sigma column
  and "not validated for FA-GN: per-point sigma under-predicts at small subsets" as the sigma label and in the
  result's record block, the CLI text and the --json document. IC-GN (the default) is unchanged.

## Unreleased (unit S6.1-L, not landed)

- IC-GN's Anderson tail (lead ruling 35 (a), D-95b; a plan mutation of ARCH 6 row 3 inside KR-023): on subsets whose
  noise_share exceeds 1/2, with the ZNSSD gain and the correct taps, the passes from pass 10 on mix the last 6
  iterates by type-II Anderson acceleration; the equation, its fixed point, H, KR-023's test and the cap of 50 map
  evaluations are unchanged, and `blocks['solver']['acceleration']` reports it. VD-SY-LOWC t = 0 at S = 39 now
  accepts 0.988 (zero start) and 0.970 (+-0.5 px) of its points (KR-011 (d), target 0.95; 0.061 and 0.016 before).
  Every point of the 24 KR-080 (b) cases is bit-identical to lane/S6 8b430b8, and the S6 canary digests are
  unchanged (276b0f9d..., 1c7dedcc...).
- Size-aware k_acc (lead ruling 35 (b)): the PROVISIONAL derivation is evaluated at the subset's own pixel count,
  k_acc(N) = ceil(100 chi2.ppf(0.999, nu) / nu) / 100 with nu = N / 1.9733 (1.83 at S = 9, unchanged; 1.32 at S = 21,
  1.21 at S = 31, 1.17 at S = 39); `kdic/core/s6_k_acc.json` and its criteria copy take schema
  `kdic-provisional-k-acc/2` with the formula; a user k_acc is used as given. The echoed settings carry the applied
  value, so the S6 canaries' settings_ids change (S = 31: `835f9b5c...` and `efe344b0...`); their result digests do
  not. With the tail, k_acc 1.83 would accept 3-4 of 1269 VD-SY-LOWC wrong matches at S = 21; k_acc(N) accepts none.
- Fix round 1 (verify round 1, W2 and W3). `kdic.core.accept.resolve_rule` raises ValueError when the PROVISIONAL
  k_acc(N) is asked for without `n_pixels`, instead of applying the S = 9 value at every subset size (a caller such
  as the dense path must pass its subset's pixel count). The tail reports CONVERGED only when a plain pass at the
  reported value also meets KR-023's tol (one more map evaluation, counted under the cap; a point with no pass left
  at the cap is MAX_ITER): before, LOWC S = 21 +-0.5 accepted point (750, 430) at a value whose plain increment was
  1.015e-5 px. On VD-SY-LOWC t = 0 (1269 points) the points that pass the check keep bit-equal u and v and one more
  iteration; the few that fail it are no longer accepted: S = 39 accepts 1252 (zero start, was 1254) and 1230
  (+-0.5 px, was 1231), KR-011 (d)'s 0.95 still met (0.987, 0.969); S = 21 accepts 1056 and 968 (was 1058, 973). The
  24 KR-080 (b) cases stay bit-identical to lane/S6 8b430b8.
- Build round (lead ruling 58 1.9 (a), (b); plans/d92a/ACCEPT_DESIGN.md candidate (ii)). The PROVISIONAL k_acc(N) now
  applies only where its noise-only null holds: on a subset whose noise_share exceeds `icgn.ANDERSON_GATE` = 1/2 the
  threshold is min(k_acc(N), 1.83), and elsewhere 1.83 (S6's rule). The cap changes S <= 7 only (k(7^2) = 2.11 was
  looser than S6). `accept.apply` takes the points' noise share and raises ValueError without it wherever the two
  thresholds differ; `blocks['acceptance']` gains `k_acc_ungated`, `noise_share_gate` and `gated_points`. Correct
  points that k_acc(N) refused on signal-dominated subsets are accepted again: on the design round's probes the step 1
  item 7 rows lose none of 1.83's points (k_acc(N) refused 14313) and the noise-free row translation_fine at S = 31
  accepts 0.9984-1.0 (k_acc(N): 0.7200); the low-contrast wrong matches stay refused (JL2: 0 accepted at S = 21-39).
  Known behaviour (ruling 58 1.9 (d)): on a low-contrast image under strain, a large affine subset can be refused as
  REJECTED_NOISE where the shape function does not fit; a quadratic shape function or a smaller subset avoids it (the
  designer's probe P7: 156 of 51393 correct points, at worst 75 of 1027 at S = 39 affine). The 24 KR-080 (b) cases stay
  bit-identical to lane/S6 8b430b8. icgn.py's shared front end (launch, prepare, reference_variance, the fastmath driver
  copy) moved unchanged to core/drivers.py (KR-155: icgn.py was at 400 lines).
- The full-field path (S7, `kdic.analyse`, `k-dic analyse`) applies the same gated rule (review CW-1, at the merge with
  main fd2ab1d4): `PairSolver.build` resolves the rule at the subset's pixel count and `solve` passes every point's
  noise share, so a default-acceptance analysis judges each point by min(k_acc(N), 1.83) above the gate and by 1.83
  below it, as `solve_points` does. Before this, every default-acceptance analysis on the merged code raised
  ValueError. The field result's acceptance block also reports `gated_points` (the reported points the kernel
  converged above the gate, summed over the frames; `PairSolver.gated_count`). Reference results that move, and why:
  the four S7 canaries (`validation/harness/canaries.d/S7.json`, all S = 31) keep every result digest and accepted
  count, and every guide and reported array is bit-identical to main's; their guide digests move because the guide
  key hashes the applied rule document (now k_acc 1.21, n_pixels 961, k_acc_ungated 1.83, noise_share_gate 0.5), and
  their settings_id moves because the settings echo carries the applied k_acc 1.21 instead of 1.83 (KR-026); none
  of their points is above the gate (gated_points 0). Re-recorded in the same commit. The training project's
  reference run is not recorded yet (`training/reference_run/` holds only its README), so nothing there moves.
  On the merged field path the lane's Anderson tail and k_acc(N) also change S7's low-contrast refusals: the
  VD-SY-LOWC seeds at S = 39 that main refused at KR-042's five positions are accepted (54 of 55 over pairs 1-11,
  main 0 of 55; automatic 11 of 11, main 2 of 11), and a default analysis of VD-SY-LOWC at S = 21 that main refused
  (no seed in frames 3-5) now runs. kdic's A9 test follows (`test_seed_refusal.py`); the S7 verifier's
  `validation/nversion/test_seed_lowc.py` still pins the refusal and is its owner's to restate.

## Unreleased (unit lowc-c, D-92a item C, not landed)

- Guide-neighbour seed fallback (lead ruling 35 (c), L3; KR-042, KR-216): a given seed position (Seeding.positions)
  whose snapped guide node the solver accepts at none of its attempts tries that node's eight guide-lattice
  neighbours before its seed is refused: valid in the pair, in the same ROI component, in Chebyshev order from the
  position, ties by node index, without repeats, searched the same way (the trial angles, then the feature angle).
  It is the last stage of a component, after every given node and the feature fallback, so a seed found before is
  found unchanged; automatic candidates get no neighbours. `Seed.node` and the guide block's "node" name the node
  used, and `NoAcceptedSeed` counts every attempt. No acceptance value, tolerance or golden changes, and no canary
  moves (seeding is not on the canaries' point-solve path). On VD-SY-LOWC at S = 39 with unit S6.1-L's kernel
  (KR-042 (d), S10 row 7): 55 of 55 seeds at the five positions and 11 of 11 automatic (54 of 55 without the
  fallback; pair (0, 7) at the centre is seeded at its neighbour (480, 280)).
- The `NoAcceptedSeed` fix names a larger subset only for what it does: "use a speckle pattern of higher contrast,
  or place the seed (Seeding.positions) on stronger texture; a larger subset raises the seed's uniqueness and lowers
  its sigma, but does not change convergence" (the D-92a judge's measurement: the contraction per pass is the noise
  share, not the subset size). It said "use a larger subset or ...".

## Unreleased (lane lowc-land: units S6.1-L and lowc-c land together, lead ruling 72 (b)-(f), not landed)

- A9 restated for the combined behaviour (lead ruling 72 (b); LOWC_PLAN step 4). kdic's A9 now tests the plan's
  target: over VD-SY-LOWC pairs (0, 1)-(0, 11) at S = 39 and the defaults, KR-042 (d)'s five positions give 55 of 55
  accepted seeds and the automatic candidates 11 of 11, none ambiguous, every u and v within the new id
  S7.kr042d_seed_error (0.5 px, state proposal) of the row's truth (largest 0.332 px). The refusal path (rule, cause,
  fix, next step; nothing written) is re-pinned under L4 at an explicit user max_iter 2 on pairs (0, 6) and (0, 7):
  every attempt stops at MAX_ITER, 18 attempts (the given node and its eight neighbours at two angles).
- L3 edges (lead ruling 72 (f)). A diagonal guide neighbour is read directly from the lattice: from its column of
  `GuideNodes.neighbours` where the table has one, else from the node's lattice cell (the frame-0 lattice of the
  orthogonal columns), so an ROI notch that removes both orthogonal nodes no longer hides it. When a seed comes from
  the fallback, the run says so in its existing warnings text (`labels["warnings"]`, the CLI's stderr and the
  exported meta labels): "frame f, ROI component c: the seed is guide node m at (X, Y), from the guide-neighbour
  fallback (L3, KR-042) of the given position (x, y): the solver accepted no seed at its node k at (x', y')". No
  schema change: `Seed` and the guide block's seed entry keep their fields. `seed.Attempts` also records the centres
  the solver accepted.
- CW-2, how a gated rule is stated (lead ruling 72 (d); the S6.1-L review's CW-2 and N1). Settings contract
  amendment: `Acceptance` gains two optional fields, `k_acc_ungated` and `noise_share_gate` (both or neither,
  noise-referenced only; k_acc applies where a subset's noise share exceeds the gate, k_acc_ungated elsewhere). They
  are absent from the settings document when unset, so every ungated acceptance keeps its settings_id; a user gated
  acceptance is applied as given. The settings echo of a default-acceptance run whose two thresholds differ (S > 9)
  carries the gated form (k_acc 1.21, k_acc_ungated 1.83, noise_share_gate 0.5 at S = 31), never k_acc 1.21 alone, so
  a re-run from the echo with the origin "default", "user" or none reproduces the run (equal result digests; with
  k_acc 1.21 alone a user re-run refused the ungated points between 1.21 and 1.83). The acceptance block gains
  `judged_points` (the kernel-converged points the rule judged, summed over the frames). The report's Table 6.2
  row, the `k-dic analyse` printout and the export stamp state a gated rule with both thresholds, the gate and the
  count, "noise-referenced, gated at noise_share > 0.5: k_acc = 1.21 for the 0 of N converged points above the gate,
  1.83 for the other N (ARCH 6.1)" (per-frame rules: the run's count, without assigning other frames' points), and
  `Acceptance.describe()` of the echo "... k_acc = 1.21 above the gate, 1.83 elsewhere (ARCH 6.1)". At S = 9 (equal
  thresholds) and for a user k_acc the one-threshold words are unchanged. Checked against KR-026: the effective
  settings are still echoed in every output, now as the rule the run applied; the requested settings
  (`settings.requested`, `parameters.requested`) are unchanged in every output; no setting is altered silently.
- Reference results that move, and why (invariant I5): the echoed settings_id of the four S7 canaries
  (`validation/harness/canaries.d/S7.json`, all S = 31) and of the two S6 canaries (`S6.json`, S = 31), re-recorded in
  the same commit: their echo now carries the gated rule. Every result digest, guide digest and accepted count was
  recomputed and is unchanged (the guide key hashes the rule document, which does not change). Run folders written
  before this change keep their one-threshold echo and are read as before.
- TG-3 (lead ruling 72 (e)): a field-path test on B2's row (VD-SY-TRF clean16 img_00 / img_05, sigma 0 noise model,
  S = 31, degree 5) whose ungated points between 1.21 and 1.83 are accepted, killing the S6.1-L review's mutant V02.

## 0.0.1.dev0 (plan S1, unreleased)

- Package skeleton: distribution `pykdic` (named `k-dic` until the S1 landing; renamed before any release, D-36), import `kdic`, console scripts `k-dic` and `kdic`, BSD-3-Clause
  licence with holder Kyeong-Sun Kim (D-13, D-32).
- Data model: `AnalysisSettings` = GPG Table 6.2 with `settings_id` (step included) and
  `displacement_floor_key`; `Execution`; `HardwareRecord` = GPG Table 6.1 and `CameraCalibration` (C1-C6);
  convention block; status codes and flags; immutable `DisplacementResult` and `StrainResult`.
- `settings_id` and `displacement_floor_key` hash the guide step as its value: `guide_step="auto"` and the
  explicit ceil(S/2) give one id, another explicit step another id; the echoed settings keep "auto" (S1 review
  N4). The golden id of the default settings changed from `c8912936...146f9c` to `892f8cff...df5c3`; no floor
  binding had been stored with the old form.
- Metrology record types and the A10 noise-floor binding (COMPLIANT, STEP-RELAXED, NON-COMPLIANT, NO-FLOOR).
  Row A10 prints the D-24 summary at k = 1 and 3 separately for displacement (u, v; px) and strain (exx, eyy,
  exy), with the rule beside the values; `NoiseFloor.summary`, which mixed px and strain in one maximum, is
  replaced by `displacement_summary` and `strain_summary` (S1 review N3).
- `kdic-refresults/2` writer, validator and `result_digest`; the writer refuses any file its validator
  rejects, among them a non-finite `x` or `y` and an `image_sha256` that is not 64 lower-case hex. Run store
  keyed by full file name, frame and sha256; provenance block `kdic-provenance/1`; code identity; seeds;
  the `KDIC_MUTANT` hook.
- GPG Table 6.1 and 6.2 emitters; `k-dic report` and `k-dic verify show` (development build line).
- No correlation algorithm yet.
