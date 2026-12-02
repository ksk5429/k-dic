# K-DIC manual in GPG terms

This manual defines every K-DIC analysis setting in the terms of the iDICs Good Practices Guide, Edition 2 (GPG2).
It has one section for every row of GPG Table 6.2 that `k-dic report` prints (A1 to A10, with A9a to A9f), one
section for every strain method, the map from other codes' parameter names to the GPG's, the Taylor 1/2 convention,
the import-name collision and K-DIC's scope boundary (KR-220). Every row of a K-DIC report links here by its row id.
Section 5 also lists the exit codes of `k-dic analyse` and `k-dic run`, with what the window shows for each.

Each section that names a value ties it to the code, in a table with the columns Statement, Code and Value. The test
`kdic/tests/test_manual_gpg.py` evaluates every Code cell and checks that it returns the Value cell (JSON), and it
checks that every Table 6.2 row the report emitter prints and every strain method the settings accept has a section
here with a formula. A row that the code adds without a section, or a value that drifts, fails that test.

Each formula has a **Figure.** line (D-84b): a link to the Scientific Manual figure that draws it, or a figure of
this page drawn by the committed script `kdic/docs/scripts/manual_figures.py` from the code's numbers, or, for the
three rows whose formula is the identity, the reason that there is no quantity to plot. The same test checks that
each Scientific Manual link names a figure of that manual with its number, and that this page's figures are the
script's output with no number in a caption that the script does not plot.

Sources: KDIC_REQUIREMENTS.md KR-220 (this manual), KR-200 (Table 6.2), KR-070 and KR-071 (strain methods and their
VSG, with KR merge 1's (d) FE triangle), KR-072 (strain measures), KR-022 (Taylor), KR-153 (names), KR-305 (scope),
and GPG2 sections 5-7 and Appendix C as those requirements quote them. The wording of the term definitions is
adapted from the user manual's chapter 7 (glossary) and `docs/user_manual/reference/parameter_reference.csv`
(D-74f). The image axes, units and sign conventions are in `CONVENTIONS.md` beside this file.

## Index of Table 6.2 rows

| Row | GPG item | Section |
|---|---|---|
| A1 | DIC software manufacturer, package and version | [A1](#a1) |
| A2 | Image filtering | [A2](#a2) |
| A3 | Reference image | [A3](#a3) |
| A4 | Interpolant | [A4](#a4) |
| A5 | Matching criterion | [A5](#a5) |
| A6 | Subset size | [A6](#a6) |
| A7 | Step size | [A7](#a7) |
| A8 | Subset shape function | [A8](#a8) |
| A9 | Data processing and filtering for QOIs | [A9](#a9) |
| A9a | Pre-filtering of displacements | [A9a](#a9a) |
| A9b | Strain tensor | [A9b](#a9b) |
| A9c | Strain window | [A9c](#a9c) |
| A9d | Virtual strain gauge (VSG) size | [A9d](#a9d) |
| A9e | Post-filtering of strains | [A9e](#a9e) |
| A9f | Temporal derivative method | [A9f](#a9f) |
| A10 | Noise floor and bias of QOIs (2D: bias caused by out-of-plane motion) | [A10](#a10) |

Strain methods: [WG](#wg), [CD](#cd), [PLS](#pls), [FE_triangle](#fe_triangle). K-DIC's own rows (`kdic.acceptance`,
`kdic.solver`, `kdic.seeding`, `kdic.propagation`, `kdic.roi`, `kdic.masks`, `kdic.scale`, `kdic.calibration`,
`kdic.compat`, `kdic.provenance_of_choice`, `kdic.optical_lowpass`) are the settings a run needs to be repeated
exactly; the guide does not list them, and `k-dic report` prints them after A10.

## 1. Settings terms

Lengths are in pixels (px) unless a term says data points. With an image scale, a length in mm is the px value
divided by that axis's px/mm (CONVENTIONS.md section 5).

- **L_subset** (subset size): the side length, in px, of the square subset in the reference image (or the diameter
  of a round one). K-DIC takes an odd size, so the subset is centred on a pixel (KR-026). Row A6.
- **L_step** (step size): the spacing, in px, of the lattice of data points at which subset displacements are
  computed. It is not the spatial resolution. Row A7.
- **L_window** (strain window): the number of data points along one side of the group of points used to compute
  strain at one point. It is counted in data points, not px. Row A9c.
- **L*_window**: the strain window in px, L*_window = (L_window - 1) L_step (GPG2 Eqn. 7.4). This is what some codes
  call their "VSG" (section 4).
- **L_VSG** (virtual strain gauge): the region of the image that affects one strain value, estimated by
  L_VSG = (L_window - 1) L_step + L_subset (GPG2 Eqn. 7.3). Its form depends on the method (section 3). Row A9d.
- **subset shape function**: the equation for the displacement inside one subset; K-DIC has `affine6` (6
  parameters) and `quadratic12` (12 parameters, Taylor 1/2 convention). Row A8. It is not the strain shape function.
- **strain shape function**: the function fitted to the displacement data points to compute strain (App. C.3); in
  K-DIC the PLS polynomial of order 1 or 3.
- **element shape function**: the shape functions of a finite element mesh whose nodes are the data points
  (App. C.2); in K-DIC the linear three-node triangle of the FE_triangle method.
- **weighting function**: a function that gives some pixels or data points more influence than others. K-DIC's subset
  weighting is uniform; the PLS fit weights its window's points uniformly. Rows A6 and A9c.
- **reference strategy**: which image a deformed image is compared with: a single reference image (image 0),
  incremental (the previous image, with the increments composed back to image 0), or partitioned (periodic,
  automatic or leapfrog updates of the reference). Row A3.
- **image filtering**: any processing that changes the grey levels of the images before correlation; in K-DIC the
  optional Gaussian pre-filter, together with the camera's optical low-pass record. Row A2.
- **data filtering**: any smoothing of the computed data points: a displacement pre-filter before strain (A9a), the
  smoothing inside a strain window (A9c) and a post-filter of strains (A9e).

## 2. Table 6.2 rows

### A1 DIC software manufacturer, package and version
<a id="a1"></a>

The row names the K-DIC version, the distribution, the code identity and the verification status of the run (the
scope guard). The code identity is a sha256 over the installed package files, so any changed file changes it.

**Formula.** code identity = sha256 over (relative path, NUL, sha256 of the file's bytes, LF) of every package file
in sorted path order (`kdic.identity.code_identity`).

**Figure.** [SM Figure 18.1](../../docs/scientific_manual/figures/sm_18_identity_chain.png): the chain of identities
behind a K-DIC number, with the code identity that this row prints and the record it is compared with.

| Statement | Code | Value |
|---|---|---|
| The distribution name | `kdic.identity.DISTRIBUTION` | `"pykdic"` |
| The row starts with the package name | `kdic.verification.software_line().startswith("K-DIC ")` | `true` |

### A2 Image filtering
<a id="a2"></a>

Every grey-level operation applied to the images, in order: reader conversions, Gaussian filters and crops. The
Gaussian pre-filter is off by default. A digital pre-filter on top of a physical optical low-pass filter warns (GPG1
Rec. 5.1; the `kdic.optical_lowpass` row records yes, no or unknown).

The a7 II RAW (ARW) reader's conversions need the package rawpy (with LibRaw). The release's package list holds
rawpy 0.27.1 with its LibRaw licence texts, but the Python package pykdic declares no rawpy, neither as a dependency
nor as an optional extra: an environment that installs pykdic alone refuses every RAW file, and
`pip install rawpy==0.27.1` adds the reader.

**Formula.** w_k = exp(-k^2 / (2 sigma^2)) / sum_j exp(-j^2 / (2 sigma^2)), k = -r..r, r = (size - 1) / 2, applied
separably (rows, then columns) with the mirror boundary of the interpolant.

**Figure.** [Figure 1](#figure-1) below: the weights w_k for three filters.

<a id="figure-1"></a>

![The weights of the Gaussian pre-filter for three sigma and tap counts](figures/manual_a2_gaussian.png)

*Figure 1. The weights w_k of K-DIC's Gaussian pre-filter, row A2's formula, for sigma = 1 px with 3 and 7 taps and sigma = 2 px with 9 taps; each set sums to 1, and the 3-tap set is 0.2741, 0.4519, 0.2741. Theory figure: no image enters. Source: `kdic/docs/scripts/manual_figures.py`, part `manual_a2_gaussian`; `kdic.image.prefilter.gaussian_kernel`.*

| Statement | Code | Value |
|---|---|---|
| No image filtering by default | `kdic.AnalysisSettings().image_filtering` | `[]` |
| The 3-tap kernel at sigma = 1 | `kdic.image.prefilter.gaussian_kernel(1.0, 3)` | `[0.274068619061197, 0.45186276187760605, 0.274068619061197]` |

### A3 Reference image
<a id="a3"></a>

The reference strategy, by its GPG name with K-DIC's native name in brackets. A single reference compares every
image with image 0. An incremental reference compares image k with image k - 1 and composes the increments back to
image 0, so the output is still the total Lagrangian displacement and its errors add up along the series (GPG2
5.2.1). `k-dic analyse` and the Python API also run the partitioned reference, updated every N images or
automatically (`--reference partitioned --every N` or `--auto`; `kdic.Reference.partitioned`), and the leapfrog
reference, a step of F images (`--reference leapfrog --leap F`; `kdic.Reference.leapfrog`). The window kdic-gui.exe
offers the single and the incremental reference only.

**Formula.** incremental: d_k(X) = d_(k-1)(X) + W_inc(X + d_(k-1)(X)), F_0k = F_inc F_0,k-1, sigma_acc^2 = sum_j
sigma_j^2; single: d_k(X) from the pair (0, k) alone.

**Figure.** [SM Figure 9.1](../../docs/scientific_manual/figures/sm_09_references.png): the pairs of each reference
and the increments composed to the displacement from image 0; [SM Figure 9.2](../../docs/scientific_manual/figures/sm_09_accumulation.png):
the reported sigma of the incremental reference, the quadrature sum of the increments, against the frame number.

| Statement | Code | Value |
|---|---|---|
| The default: a single reference image, frame 0 | `kdic.Reference().gpg_names()` | `["single reference image", "fixed (frame 0)"]` |
| Incremental: the previous frame | `kdic.Reference.incremental().gpg_names()` | `["incremental", "previous frame"]` |
| Partitioned, updated every 5 images | `kdic.Reference.partitioned(every=5).gpg_names()` | `["partitioned", "periodic update every 5 frames"]` |
| Leapfrog, a partitioned reference | `kdic.Reference.leapfrog(2).gpg_names()` | `["partitioned", "leapfrog, step 2"]` |
| The schedule refuses no leapfrog reference | `kdic.core.reference_schedule.refusal(kdic.Reference.leapfrog(2))` | `null` |

### A4 Interpolant
<a id="a4"></a>

The function that gives grey levels between pixel centres: a B-spline of odd degree with the mirror boundary and
float64 coefficients. `tap_rule` `compat` is the OpteCAL compatibility switch (KR-140).

**Formula.** g(x, y) = sum_i sum_j c_ij beta^n(x - i) beta^n(y - j), with beta^n the centred B-spline of degree n
and c_ij the prefiltered coefficients, so that g equals the image at every pixel centre.

**Figure.** [SM Figure 7.1](../../docs/scientific_manual/figures/sm_07_bspline_basis.png): the centred B-spline
basis functions of degree 3 and 5 and their derivatives.

| Statement | Code | Value |
|---|---|---|
| Default degree 5 | `kdic.Interpolant().degree` | `5` |
| Mirror boundary | `kdic.Interpolant().boundary` | `"mirror"` |

### A5 Matching criterion
<a id="a5"></a>

The score of a match between the reference subset f and the deformed subset g. K-DIC uses ZNSSD; the score is not an
uncertainty.

**Formula.** ZNSSD = sum (f~ / |f~| - g~ / |g~|)^2 = 2 (1 - ZNCC), with f~ = f - mean(f), g~ = g - mean(g) and
ZNCC = f~ . g~ / (|f~| |g~|).

**Figure.** [SM Figure 5.1](../../docs/scientific_manual/figures/sm_05_invariance.png): the SSD and the ZNSSD of one
subset under a change of gain and offset; [SM Figure 5.2](../../docs/scientific_manual/figures/sm_05_landscape.png):
the ZNSSD of one subset against the trial shift, with ZNCC = 1 - ZNSSD / 2.

| Statement | Code | Value |
|---|---|---|
| The criterion | `kdic.Criterion().name` | `"ZNSSD"` |
| The acceptance rule a default run applies | `kdic.default_acceptance_rule().describe()` | `"noise-referenced, gated at noise_share > 0.5: k_acc = k_acc_n/1 min(k_acc(N), 1.83) above the gate, k_acc(N) = ceil(100 chi2.ppf(1 - alpha, nu) / nu) / 100 with nu = N / (c_rho c_h), alpha = 0.001, c_rho = 1.48, c_h = 1.3333333333333333; 1.83 elsewhere (ARCH 6.1; PROVISIONAL)"` |
| The acceptance rule and the number a settings file states | `kdic.Acceptance().describe()` | `"noise-referenced, k_acc = 1.83 (ARCH 6.1)"` |

### A6 Subset size
<a id="a6"></a>

L_subset in px (and in mm with a scale), the subset shape (square or circle) and the subset weighting function.
A subset below 21 px warns (GPG Rec. 5.1).

**Formula.** L_subset = 2M + 1 px; the square subset holds the pixels |dx| <= M, |dy| <= M about its centre pixel.

**Figure.** [Figure 2](#figure-2) below: a subset of 2M + 1 px, and two default subsets one step apart (row A7).

<a id="figure-2"></a>

![A 7 px subset on the pixel grid, and two 31 px subsets one 11 px step apart with their overlap](figures/manual_a6_a7_subset_step.png)

*Figure 2. (a) The square subset of row A6 for M = 3: the 7 x 7 px whose offsets from the centre pixel (orange) are at most M. (b) Two default subsets of 31 px whose centres are one default step of 11 px apart: they share 20 px of their width, an overlap of 64.5 %, row A7's formula. Explanatory diagram: no image enters. Source: `kdic/docs/scripts/manual_figures.py`, part `manual_a6_a7_subset_step`; `kdic.Subset().size`, `kdic.AnalysisSettings().points.spacing` and `.overlap_percent`.*

| Statement | Code | Value |
|---|---|---|
| Default subset 31 px | `kdic.Subset().size` | `31` |
| Uniform weighting | `kdic.Subset().weighting` | `"uniform"` |

### A7 Step size
<a id="a7"></a>

L_step in px, the point set (lattice, line cut, band or explicit points) and the overlap. The default step is
ceil(L_subset / 3); a lattice step outside 1/3 to 1/2 of the subset warns (GPG rule of thumb).

**Formula.** overlap = (L_subset - L_step) / L_subset x 100 % (GPG2 Eqn. 7.2).

**Figure.** [Figure 2](#figure-2) in A6, panel (b): two default subsets one step apart and their overlap.

| Statement | Code | Value |
|---|---|---|
| Default step ceil(31 / 3) = 11 px | `kdic.AnalysisSettings().points.spacing` | `11` |
| Default overlap | `kdic.AnalysisSettings().overlap_percent` | `64.51612903225806` |

### A8 Subset shape function
<a id="a8"></a>

The subset shape function family and its solver (IC-GN by default). The quadratic family follows the Taylor 1/2
convention (section 5).

**Formula.** affine6: u(dx, dy) = u + u_x dx + u_y dy, and the same for v; quadratic12 adds
1/2 u_xx dx^2 + u_xy dx dy + 1/2 u_yy dy^2.

**Figure.** [SM Figure 4.1](../../docs/scientific_manual/figures/sm_04_affine_modes.png): the six modes of affine6;
[SM Figure 4.2](../../docs/scientific_manual/figures/sm_04_quadratic_modes.png): the six second-order modes that
quadratic12 adds.

| Statement | Code | Value |
|---|---|---|
| Default family | `kdic.ShapeFunction().family` | `"affine6"` |
| Its parameter count | `kdic.ShapeFunction().n_params` | `6` |
| The convergence rule (row kdic.solver): tolerance in px | `kdic.Solver().tol_px` | `1e-05` |

### A9 Data processing and filtering for QOIs
<a id="a9"></a>

The quantity of interest (displacement, strain or both) and, for strain, the method with its GPG App. C class.
Sub-rows A9a to A9f give the strain chain; for a displacement-only run they print "N/A (QOI: displacement)".

**Formula.** H = du/dX (the displacement gradient in the reference frame), F = I + H; each strain measure is a
function of H (A9b), and H comes from the method (section 3).

**Figure.** [SM Figure 13.1](../../docs/scientific_manual/figures/sm_13_measures.png): one homogeneous extension,
F = diag(1 + du/dX, 1), and the strain measures as functions of its gradient.

| Statement | Code | Value |
|---|---|---|
| Default QOI | `kdic.QOIProcessing().quantities` | `"displacement"` |

### A9a Pre-filtering of displacements
<a id="a9a"></a>

A smoothing of the displacement data points before strain. K-DIC accepts only `none`; for PLS the row names the
strain-window fit itself (App. C.3), which is the smoothing.

**Formula.** u_pre(X) = u(X) (no displacement pre-filter).

**Figure.** none: no quantity to plot (the formula is the identity; the row records that no displacement
pre-filter is applied).

| Statement | Code | Value |
|---|---|---|
| The only pre-filter | `kdic.QOIProcessing().prefilter` | `"none"` |

### A9b Strain tensor
<a id="a9b"></a>

The strain measure, in the reference configuration, with tensor shear (KR-072; CONVENTIONS.md section 3).

**Formula.** small: e = (H + H^T) / 2; Green-Lagrange: E = (F^T F - I) / 2; Almansi: e = (I - (F F^T)^-1) / 2
(spatial); Hencky: ln U = ln(F^T F) / 2; gradient: H itself, with e = (H + H^T) / 2 beside it.

**Figure.** [SM Figure 13.1](../../docs/scientific_manual/figures/sm_13_measures.png): the small, Green-Lagrange,
Almansi and Hencky strain of one homogeneous extension up to 20 %, and their difference from the small strain.

| Statement | Code | Value |
|---|---|---|
| The measures | `kdic.metrology.strain.MEASURES` | `["small", "green_lagrange", "almansi", "hencky", "gradient"]` |
| Green-Lagrange E_xx at du/dx = 0.01 is 0.01 + 0.01^2 / 2 | `float(kdic.metrology.strain.strain_measures(0.01, 0.0, 0.0, 0.0, "green_lagrange")[0])` | `0.01005` |

### A9c Strain window
<a id="a9c"></a>

L_window in data points: 2m + 1 for PLS (half-width m), 3 for CD, none for WG (C.1) and FE_triangle (C.2).

**Formula.** L_window = 2m + 1 (PLS); L*_window = (L_window - 1) L_step px (GPG2 Eqn. 7.4).

**Figure.** [SM Figure 13.2](../../docs/scientific_manual/figures/sm_13_stencils.png): the data points of the
window of CD and of a 5 x 5 PLS window; [SM Figure 14.1](../../docs/scientific_manual/figures/sm_14_vsg.png): the
span L*_window of a window of five data points.

| Statement | Code | Value |
|---|---|---|
| PLS half-width m = 2 gives 5 data points | `kdic.metrology.vsg.pls_window_points(2)` | `5` |
| A 15-point window at step 7 is 98 px | `kdic.metrology.vsg.eqn_7_4(7, 15)` | `98` |

### A9d Virtual strain gauge (VSG) size
<a id="a9d"></a>

The VSG estimate of the run's method, in px and in mm with a scale, with its label (KR-071). It is an estimate: ten
parameters set the true VSG (GPG2:3213-3215).

**Formula.** L_VSG = (L_window - 1) L_step + L_subset (GPG2 Eqn. 7.3); WG: L_VSG = L_subset approximately (App. C.1).

**Figure.** [SM Figure 14.1](../../docs/scientific_manual/figures/sm_14_vsg.png): the window span and the subset that
make up L_VSG; [SM Figure 13.2](../../docs/scientific_manual/figures/sm_13_stencils.png): the VSG of WG, CD and PLS
as dashed squares.

| Statement | Code | Value |
|---|---|---|
| GPG2 Table 6.2: 21 px, step 7, 15 points | `kdic.metrology.vsg.vsg("PLS", 21, 7, window_points=15).px` | `119` |
| GPG2 Table 5.2: 37 px, step 7, 11 points | `kdic.metrology.vsg.vsg("PLS", 37, 7, window_points=11).px` | `107` |
| GPG2 Example 2.2: 31 px, step 11, 11 points | `kdic.metrology.vsg.vsg("PLS", 31, 11, window_points=11).px` | `141` |

### A9e Post-filtering of strains
<a id="a9e"></a>

A smoothing of the strain field after the method. K-DIC accepts only `none` in this release (KR-209 adds a Gaussian
and an average filter later).

**Formula.** e_post(X) = e(X) (no post-filter).

**Figure.** none: no quantity to plot (the formula is the identity; the row records that no strain post-filter is
applied).

| Statement | Code | Value |
|---|---|---|
| The only post-filter | `kdic.QOIProcessing().postfilter` | `"none"` |

### A9f Temporal derivative method
<a id="a9f"></a>

The method for a velocity or strain rate from a series. K-DIC forms none in this release; each image's QOI is its
own (KR-160 for series outputs).

**Formula.** q_k = q(image k) (no temporal derivative).

**Figure.** none: no quantity to plot (the formula is the identity; the row records that no temporal derivative is
formed).

| Statement | Code | Value |
|---|---|---|
| The only temporal derivative | `kdic.QOIProcessing().temporal_derivative` | `"none"` |

### A10 Noise floor and bias of QOIs (2D: bias caused by out-of-plane motion)
<a id="a10"></a>

The noise floor attached to the run, measured from static images with exactly the run's settings (`k-dic
noise-floor`), and the bias ledger. Without a floor the row prints NO-FLOOR. For 2D-DIC the out-of-plane bias is the
false strain of section 7 of CONVENTIONS.md (KR-085).

**Formula.** floor = k s, k = 1 and 3, with s the standard deviation (ddof = 1) of the QOI over the valid points of
each static frame (spatial), of each point over the frames (temporal) or over all values (pooled); out-of-plane
false strain = d1 / (d1 + delta) - 1.

**Figure.** [SM Figure 15.1](../../docs/scientific_manual/figures/sm_15_spatial_temporal.png): the spatial, temporal
and pooled standard deviations of a static stack; [SM Figure 15.3](../../docs/scientific_manual/figures/sm_15_coverage.png):
what the floor at k = 1 and 3 covers; [SM Figure 16.2](../../docs/scientific_manual/figures/sm_16_out_of_plane.png):
the out-of-plane false strain against the stand-off distance and the motion.

| Statement | Code | Value |
|---|---|---|
| The coverage factors | `kdic.metrology.floors.K_VALUES` | `[1, 3]` |
| The three statistics | `kdic.metrology.floors.STATISTICS` | `["spatial", "temporal", "pooled (GPG2 Ex. 5.1)"]` |
| 1 mm away at 250 mm stand-off | `kdic.design.out_of_plane.false_strain(250.0, 1.0)` | `-0.003984063745019917` |

## 3. Strain methods

The method is a required setting of a strain QOI. Each method gives the displacement gradient H at a data point;
the measure of A9b follows from H.

<a id="wg"></a>
### WG warp gradient of each subset

**GPG class.** App. C.1 subset shape function

**Formula.** H = [[u_x, u_y], [v_x, v_y]], the gradient parameters of the point's own converged subset warp; no
strain window.

**VSG.** L_VSG = L_subset approximately (App. C.1); Eqn. 7.3 does not apply without a window. This is OpteCAL's method.

**Figure.** [SM Figure 13.2](../../docs/scientific_manual/figures/sm_13_stencils.png), panel (a): the subset's own
gradient and its VSG.

| Statement | Code | Value |
|---|---|---|
| WG's class | `kdic.StrainMethod("WG").gpg_method` | `"C.1 subset shape function"` |
| WG's VSG at 31 px | `kdic.metrology.vsg.vsg("WG", 31).px` | `31` |
| Its label | `kdic.metrology.vsg.vsg("WG", 31).label` | `"App. C.1 estimate"` |

<a id="cd"></a>
### CD central differences

**GPG class.** App. C.6 finite difference

**Formula.** du/dX at node i = (u_(i+1) - u_(i-1)) / (2 L_step), and the same along y; where one neighbour is
missing, the forward (u_(i+1) - u_i) / L_step or backward (u_i - u_(i-1)) / L_step difference, flagged
REDUCED_WINDOW.

**VSG.** L_VSG = 2 L_step + L_subset, Eqn. 7.3 with L_window = 3, since 2h = L*_window = 2 L_step (GPG2:6276).

**Figure.** [SM Figure 13.2](../../docs/scientific_manual/figures/sm_13_stencils.png), panel (b): the three data
points of a central difference and its VSG.

| Statement | Code | Value |
|---|---|---|
| CD's class | `kdic.StrainMethod("CD").gpg_method` | `"C.6 finite difference"` |
| 29 px at step 4 | `kdic.metrology.vsg.vsg("CD", 29, 4).px` | `37` |
| Its window | `kdic.metrology.vsg.vsg("CD", 29, 4).window_points` | `3` |

<a id="pls"></a>
### PLS pointwise least squares

**GPG class.** App. C.3 strain shape function

**Formula.** u(dX, dY) = sum over a + b <= n of c_ab dX^a dY^b, fitted by least squares to the (2m + 1) x (2m + 1)
data points of the window (order n = 1, a plane, or n = 3, a cubic); du/dX = c_10 and du/dY = c_01 at the centre,
and the same for v. Near a mask or an edge the fit uses the window's valid points connected to the centre, flagged
REDUCED_WINDOW.

**VSG.** L_VSG = 2m L_step + L_subset, Eqn. 7.3 with L_window = 2m + 1. KR-070's documented default is PLS order 1,
m = 2.

**Figure.** [SM Figure 13.2](../../docs/scientific_manual/figures/sm_13_stencils.png), panel (c): the 5 x 5 window of
a PLS plane (m = 2) and its VSG; [SM Figure 14.1](../../docs/scientific_manual/figures/sm_14_vsg.png): the VSG of a
window of five data points.

| Statement | Code | Value |
|---|---|---|
| PLS's class | `kdic.StrainMethod("PLS", 1).gpg_method` | `"C.3 strain shape function"` |
| m = 2, 29 px at step 4 | `kdic.metrology.vsg.vsg("PLS", 29, 4, half_width=2).px` | `45` |

<a id="fe_triangle"></a>
### FE_triangle linear triangles on the data lattice

**GPG class.** App. C.2 finite element shape functions

**Formula.** H_T = sum_k u_k grad N_k on each used triangle T with nodes k = 1, 2, 3 and linear shape functions
N_k, a constant gradient over T; H(point) = mean of H_T over the used triangles that have the point as a vertex
(six at an interior point, all of equal area). Each lattice cell (i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1) is
split into two triangles along the diagonal from (i, j) to (i + 1, j + 1). A triangle is used only when its three vertices may
enter a strain window (KR-075) and it does not cross a mask; a point with fewer triangles is flagged
REDUCED_WINDOW, a point with none has no strain (KR-070 (d)).

**VSG.** L_VSG = 2 L_step + L_subset, Eqn. 7.3 with L_window = 3, labelled "App. C.2 estimate" [Inf] (KR-071); at a
REDUCED_WINDOW point (n - 1) L_step + L_subset with n the larger extent, in data points, of its used triangles. The
anchor is S = 29 at step 4: 37 px inside, 33 px when the used triangles lie in one cell. The method is built by plan
S8 track F; until it lands, row A9d prints "not estimated" for it.

**Figure.** [Figure 3](#figure-3) below: the triangles of the split rule at an interior point and the VSG anchor.

<a id="figure-3"></a>

![The six triangles at an interior data point, and the 37 px virtual strain gauge at a 29 px subset and a 4 px step](figures/manual_fe_triangle.png)

*Figure 3. The FE_triangle method on a 3 x 3 patch of data points. (a) Each lattice cell is split into 2 triangles along the diagonal from (i, j) to (i + 1, j + 1); the 6 shaded triangles have the interior point (orange) as a vertex, and the mean of their gradients is its H. (b) For a 29 px subset at a step of 4 px the used triangles span 3 data points, so L_VSG is 37 px (orange; the dashed squares are the subsets of the outer points), and 33 px when they lie in one cell. Drawn from the split rule of KR-070 (d) as this section states it, not from track F's code. Source: `kdic/docs/scripts/manual_figures.py`, part `manual_fe_triangle`; `kdic.metrology.vsg.eqn_7_3`.*

| Statement | Code | Value |
|---|---|---|
| FE_triangle's class | `kdic.StrainMethod("FE_triangle").gpg_method` | `"C.2 finite element shape functions"` |

## 4. Other codes

### Native names of other codes

Parameter names of other codes and the GPG term each one equals (KR-220's map, stated at the level of the
requirement; K-DIC's own settings use the GPG terms).

| Code | Native name | GPG term | Note |
|---|---|---|---|
| OpteCAL | `spacing` | L_step | the distance between data points in px |
| Ncorr | `spacing` | L_step - 1 | the number of pixels skipped between data points, so L_step = spacing + 1 |
| DICe | `VSG` | L*_window | the strain window in px, not the GPG's L_VSG, which adds L_subset |

So a DICe "VSG" of 50 px with a 29 px subset is a GPG L_VSG of 79 px, and an Ncorr spacing of 3 is a K-DIC step
of 4 px.

## 5. Conventions

### Taylor 1/2 convention of the quadratic shape function

The quadratic shape function's parameters are true derivatives (KR-022):
u(dx, dy) = u + u_x dx + u_y dy + 1/2 u_xx dx^2 + u_xy dx dy + 1/2 u_yy dy^2, and the same for v. GPG2 Eqn. 5.3b
prints the quadratic terms without the 1/2, so a code that follows Eqn. 5.3 literally reports half of K-DIC's
u_xx. Every result file carries the note in `meta.native_convention_note`; CONVENTIONS.md section 4 has the
parameter order.

| Statement | Code | Value |
|---|---|---|
| The quadratic family's Taylor factors of the u block | `kdic.core.basis.get_basis("quadratic12").mono_coef` | `[1.0, 1.0, 1.0, 0.5, 1.0, 0.5]` |

### Import name collision

K-DIC's PyPI distribution is `pykdic`, its import name is `kdic` and its command is `k-dic` (KR-153). An unrelated
PyPI package named `kdic` installs a module `kDic`. On a case-insensitive file system such as NTFS, `kDic` and
`kdic` are the same folder, so installing both breaks K-DIC. K-DIC checks this at run time:
`kdic.identity.import_name_report()` reports a `kdic.__file__` outside the pykdic installation, a version that is
not pykdic's, or an installed distribution named `kdic`, and `k-dic verify show` prints every problem it finds. The
fix is `pip uninstall kdic`, then reinstall `pykdic`.

| Statement | Code | Value |
|---|---|---|
| The distribution K-DIC checks for | `kdic.identity.DISTRIBUTION` | `"pykdic"` |

### Exit codes of `k-dic analyse` and `k-dic run`

`k-dic analyse`, `k-dic run` and the Analyse tab of the window run the same engine, and for the same inputs they end
in the same class: complete, refused or error. A script reads the class from the exit code, and the window shows it
as the word of its run panel. A refusal of the inputs ends `k-dic analyse` with code 1 and `k-dic run` with code 3;
the other codes mean the same in both commands.

| Exit code | `k-dic analyse` | `k-dic run` | The window shows |
|---|---|---|---|
| 0 | a complete run folder | a complete run folder, or a replay whose every array equals the old run's | "complete" |
| 1 | bad input, or the inputs are refused before the run and nothing is written; under `--profile strict` also a run that fails, with its reason | bad input, an error with its reason (a file or folder that cannot be read or written is named, with the system's reason), or a replay that differs from the old run | "refused" when the inputs are refused |
| 2 | a usage error: an unknown option or a missing argument | the same | nothing: the window has no command line |
| 3 | not used | the inputs are refused before anything ran, with the sentence "Refused, rule ...": a refusal of the check, an output folder that is not empty, a sealed record or an image whose checksum differs | "refused" |
| 4 | the run started and gave no field: no point was accepted in any frame (FR-020), or the robust run refused the series after every fallback; one plain sentence says why | the same, with the same sentence | "error", with that sentence |
| 5 | an internal error; one plain sentence and no traceback, which names the run folder when that folder keeps the record in crash.json; when the PC ran out of memory, the sentence says so and advises a larger step between the points or a smaller region | the same, with the same sentence; also an internal error in the check before the run, which writes nothing | "error", with that sentence |
| 130 | the run was interrupted from the keyboard (Ctrl+C); one plain sentence and no traceback | the same | nothing: the window stops a run with its Cancel button, and the run reads "cancelled" |

`k-dic analyse` gives code 4 under the robust profile, which is its default; under `--profile strict` a run that
fails with a reason (no point accepted, an ambiguous seed, an error of the operating system) ends with code 1 and the
reason. An internal error ends `k-dic analyse` with code 5 and a Ctrl+C with code 130 under either profile, each with
one plain sentence and no traceback; under `--profile strict` no crash.json is written, so the sentence names no
record. `k-dic run` gives codes 4 and 5 under either profile: it passes
on the code that the run's refusal carries, and that code is `k-dic analyse`'s. `k-dic run` never ends with a Python
error: an internal error ends with code 5 and the plain sentence wherever it happens, the check before the run
included, and an error of the operating system ends with code 1 and one sentence that names the path and the reason.
Under the robust profile `k-dic analyse` says an error of the operating system in the same words, with code 1, and so
do both commands for a full disk while the run's files are written (the sentence then names the crash.json the run
folder keeps): it is no internal error. When the run folder is complete and a later step fails (the summary, the
noise floor or the strain beside it, run_info.json), the sentence says that the folder is complete and what was not
made, with the code of the cause. The window says these sentences in its run panel.
A Python script that calls `kdic.analyse` gets the engine's own exception instead of a code; its `plain_sentence`
is the sentence of codes 4 and 5, and it names the run folder when that folder keeps crash.json. The table is checked
against the code by `kdic/tests/test_t8_tidy_exit_codes.py`, and the two statements on `k-dic run` by
`kdic/tests/test_t8_runx2_no_traceback.py`.

| Statement | Code | Value |
|---|---|---|
| `k-dic analyse`, bad or refused inputs | `kdic.commands.analyse.EXIT_FAILED` | `1` |
| `k-dic analyse`, a run that gave no field | `kdic.commands.analyse.EXIT_NO_POINT` | `4` |
| `k-dic analyse`, an internal error | `kdic.commands.analyse.EXIT_CRASHED` | `5` |
| `k-dic analyse`, interrupted from the keyboard | `kdic.commands.analyse.EXIT_INTERRUPTED` | `130` |
| `k-dic run`, bad input, an error with its reason or a replay that differs | `kdic.commands.run.EXIT_FAILED` | `1` |
| `k-dic run`, refused inputs | `kdic.commands.run.EXIT_REFUSED` | `3` |

### Scope boundary

K-DIC supplies measurements, their uncertainty and their time base (KR-305). It does no Kalman filtering or model
updating of the offshore wind turbine twin, which is paper7's job, and no hardware control of the HBM QuantumX
data acquisition, which is `kaist_dt`'s job; its own model updating is limited to the specimen-level tools KR-170 to
KR-172. The interfaces to both are files. The verified scope of a build is a second boundary: `k-dic verify show`
prints the verification record a build cites, and a run whose settings, images or code identity lie outside it is
labelled "outside verified scope" with its reasons, or "no verification record: development build" when the build
cites none.
