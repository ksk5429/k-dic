# K-DIC conventions

This page states every convention K-DIC's numbers follow: the image axes and origin, the reference configuration,
the shear and strain conventions, the Taylor 1/2 convention of the shape functions, units and their factors, the
polar outputs and the sign of out-of-plane motion. It is written for anyone who compares K-DIC results with another
code, with a theory, or with a measurement.

Each statement that names a value is tied to the constant or function that implements it, in a table with the
columns Statement, Code and Value. The test `kdic/tests/test_conventions_doc.py` evaluates every Code cell and checks
that it returns the Value cell (JSON), so this page and the code cannot drift apart. The test also checks that every
public name of `kdic.conventions` appears in a table (D-83e; plan S9 part D, D5).

The Scientific Manual's Figure 1.3 draws the conventions of sections 1 to 3, and each of those sections links it in
its Figure line (D-84b). The test `kdic/tests/test_manual_gpg.py` checks that each link names that figure by the
number the Scientific Manual gives it.

Sources: KDIC_REQUIREMENTS.md KR-100 to KR-103 (pixel coordinates, Lagrangian outputs, the convention block,
units and axes), KR-022 (the Taylor 1/2 convention), KR-072 (strain measures), KR-085 (out-of-plane motion), and
the user manual's chapters 3, 4 and 7, from which the wording is adapted (D-74f).

## 1. Image axes and origin, y down

Coordinates are 0-based, and (0, 0) is the centre of the top-left pixel, so pixel centres sit at integers. x is the
column index and grows to the right; y is the row index and grows **down** (KR-100). This is the DIC Challenge
analysis convention. Angles are positive from +x towards +y, which is clockwise on the screen because y points down.

```
 (0,0) ------------------> x (column)
   |   [0,0] [1,0] [2,0]
   |   [0,1] [1,1] [2,1]     each [x,y] is a pixel centre
   |   [0,2] [1,2] [2,2]
   v
   y (row)          an angle runs from +x towards +y: clockwise as seen on the screen
```

**Figure.** [SM Figure 1.3](../../docs/scientific_manual/figures/sm_01_conventions.png), panel (a): pixel indices
start at 0 and the integer coordinate is the centre of a pixel; panel (c): angles run from +x towards +y.

Every result file carries this as a machine-readable convention block, `kdic.conventions.convention_block()`
(KR-102), and a reader can rebuild a dicbench `Convention` from that block alone.

| Statement | Code | Value |
|---|---|---|
| Indices are 0-based | `kdic.conventions.convention_block()["index_base"]` | `0` |
| Integer coordinates sit at pixel centres | `kdic.conventions.convention_block()["integer_at"]` | `"center"` |
| x is the column index | `kdic.conventions.convention_block()["x"]` | `"column"` |
| y is the row index | `kdic.conventions.convention_block()["y"]` | `"row"` |
| y points down | `kdic.conventions.convention_block()["y_down"]` | `true` |
| Lengths are in pixels | `kdic.conventions.convention_block()["length_unit"]` | `"px"` |
| Angles run from +x towards +y | `kdic.conventions.convention_block()["angle_positive"]` | `"+x towards +y (clockwise on screen)"` |
| The dicbench Convention rebuilt from the block | `kdic.conventions.dicbench_convention_fields(kdic.conventions.convention_block())` | `{"x0": 0, "y0": 0, "scale": 1, "y_up": false, "sign": 1, "points": "reference", "shear": "tensor"}` |

## 2. Lagrangian reference configuration

K-DIC is Lagrangian (KR-101). A displacement u(X) is given at a reference point X, and the point moves to
x = X + u(X). It is the total displacement from image 0: every result is relative to the first image of the series,
so the image you intend as the reference must come first. u > 0 is to the right and v > 0 is down. In the image
model, deformed(X + d(X)) = reference(X).

**Figure.** [SM Figure 1.3](../../docs/scientific_manual/figures/sm_01_conventions.png), panel (b): the total
Lagrangian displacement from image 0, stored at the reference position X, with u positive to the right and v positive
down; panel (c): gradients are derivatives with respect to X.

Gradients are du_i/dX_j in the reference frame, that is, the displacement gradient H = F - I. Strains are in the
reference configuration unless an output is marked spatial; of the measures, only Almansi is a spatial (Eulerian)
measure. DIC Challenge commanded fields (Samples 14 and 15) are Eulerian, and comparing them naively with a
Lagrangian result causes errors.

| Statement | Code | Value |
|---|---|---|
| Points are reference points | `kdic.conventions.convention_block()["points"]` | `"reference"` |
| Displacement is total Lagrangian from image 0 | `kdic.conventions.convention_block()["displacement"]` | `"lagrangian_total_from_image0"` |
| Gradients are d/dX in the reference frame | `kdic.conventions.convention_block()["gradient"]` | `"d/dX, reference frame (F - I)"` |
| The strain measures K-DIC computes | `kdic.metrology.strain.MEASURES` | `["small", "green_lagrange", "almansi", "hencky", "gradient"]` |

## 3. Tensor shear and engineering shear

K-DIC reports shear as the **tensor** component: e_xy = (du/dy + dv/dx) / 2 for the small-strain measure. The
**engineering shear** is twice that, gamma_xy = 2 e_xy. Where an output gives engineering shear it is labelled so
(KR-072). Before you compare a shear value with another code, check which of the two it uses: a factor of 2 is the
most common mismatch.

**Figure.** [SM Figure 1.3](../../docs/scientific_manual/figures/sm_01_conventions.png), panel (c): shear is the
tensor component.

| Statement | Code | Value |
|---|---|---|
| Shear is the tensor component | `kdic.conventions.convention_block()["shear"]` | `"tensor"` |
| Small-strain e_xy for du/dy = dv/dx = 0.002 is 0.002 (tensor; engineering gamma_xy = 0.004) | `float(kdic.metrology.strain.strain_measures(0.0, 0.002, 0.002, 0.0, "small")[2])` | `0.002` |
| e_xx is du/dx for the small-strain measure | `float(kdic.metrology.strain.strain_measures(0.003, 0.0, 0.0, 0.0, "small")[0])` | `0.003` |

## 4. The Taylor 1/2 convention of the shape functions

The parameters of the quadratic shape function are true derivatives, with Taylor's factor 1/(a! b!) (KR-022):

u(dx, dy) = u + u_x dx + u_y dy + 1/2 u_xx dx^2 + u_xy dx dy + 1/2 u_yy dy^2

and the same for v. So u_xx is the second derivative itself, not twice it. Codes that store the coefficient of
dx^2 instead report half of K-DIC's u_xx. Every K-DIC result file writes this note into
`meta.native_convention_note`.

| Statement | Code | Value |
|---|---|---|
| The note written into every result file | `kdic.conventions.QUADRATIC_NOTE` | `"quadratic shape-function parameters are true derivatives (Taylor's 1/2 convention): u(dx, dy) = u + u_x dx + u_y dy + 1/2 u_xx dx^2 + u_xy dx dy + 1/2 u_yy dy^2"` |
| Quadratic parameter order | `kdic.core.basis.get_basis("quadratic12").param_names` | `["u", "u_x", "u_y", "u_xx", "u_xy", "u_yy", "v", "v_x", "v_y", "v_xx", "v_xy", "v_yy"]` |
| Taylor factors 1/(a! b!) of the u block | `kdic.core.basis.get_basis("quadratic12").mono_coef` | `[1.0, 1.0, 1.0, 0.5, 1.0, 0.5]` |
| Affine parameter order | `kdic.core.basis.get_basis("affine6").param_names` | `["u", "u_x", "u_y", "v", "v_x", "v_y"]` |

## 5. Units and their factors

Results are in pixels. The image scale is stored in **px/mm** (the GPG unit), separately for x and y, each with a
standard uncertainty and a source (`calibration_target`, `fiducials` or `fov_estimate`) (KR-103). Note the direction
of the unit: px/mm, not mm/px. A millimetre value is the pixel value divided by its own axis's scale: x and u by
s_x, y and v by s_y (the `*_mm` columns of `kdic.io.export`; the bracketed mm of GPG Table 6.2). The scale is an
ROI average, because it varies with position. Other length units follow from mm by the exact length of one unit
in mm: value_in_unit = value_mm / length, with 1 in = 25.4 mm and 1 ft = 304.8 mm exactly. `kdic.conventions.mm_to`
divides the length as written by that exact factor and rounds once, so 25.4 mm is exactly 1 in; the rounded
reciprocals (value_mm x factor) are kept for callers that multiply, and can differ from it in the last digit.

| Statement | Code | Value |
|---|---|---|
| The scale's fields: per-axis px/mm, their uncertainties, the source and its note in words (D-166d) | `sorted(kdic.Scale.__dataclass_fields__)` | `["note", "px_per_mm_x", "px_per_mm_y", "source", "u_x", "u_y"]` |
| The length of one unit in mm (exact by definition) | `kdic.conventions.MM_PER_UNIT` | `{"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "ft": 304.8}` |
| Unit factors from mm, the rounded reciprocals (cm = mm x 0.1, m = mm x 0.001, in = mm / 25.4, ft = mm / 304.8) | `kdic.conventions.UNIT_FACTORS_FROM_MM` | `{"mm": 1.0, "cm": 0.1, "m": 0.001, "in": 0.03937007874015748, "ft": 0.0032808398950131233}` |
| 10 mm is 1 cm | `kdic.conventions.mm_to(10.0, "cm")` | `1.0` |
| 1000 mm is 1 m | `kdic.conventions.mm_to(1000.0, "m")` | `1.0` |
| 25.4 mm is 1 in | `kdic.conventions.mm_to(25.4, "in")` | `1.0` |
| 76.2 mm is 3 in | `kdic.conventions.mm_to(76.2, "in")` | `3.0` |
| 304.8 mm is 1 ft | `kdic.conventions.mm_to(304.8, "ft")` | `1.0` |

## 6. User axes and polar outputs

The image axes of section 1 are fixed. For reporting, K-DIC also takes user axes (KR-103): an origin in pixels (a
float), a rotation angle and a handedness. With `y_up` true the user's y axis points up the image, so angles are
counter-clockwise on the screen. Vectors and tensors are rotated consistently (Q^T E Q). Polar outputs are given
in the reference polar frame about the user origin: for a rigid rotation by delta-theta about that origin, a point
at radius r has u_r = r (cos delta-theta - 1) and u_theta = r sin delta-theta (KR-103's acceptance; a small-angle
form u_r = 0, u_theta = r delta-theta is wrong for a finite rotation).

These functions are `kdic.post.coords` (plan S8 track B, B2); their values are checked by track B's tests against
KR-103's formula within `S8.kr103_polar`. The rows below tie this page to the axes type and the function names.

| Statement | Code | Value |
|---|---|---|
| User axes: an origin in px, an angle in degrees and a handedness | `sorted(kdic.post.coords.Axes.__dataclass_fields__)` | `["angle_deg", "origin_px", "y_up"]` |
| A y-up axes object keeps its handedness | `kdic.post.coords.Axes(origin_px=[10.5, 20.25], angle_deg=30.0, y_up=True).y_up` | `true` |
| Polar outputs come from one function | `callable(kdic.post.coords.polar)` | `true` |
| Rotation into user axes comes from one function | `callable(kdic.post.coords.to_axes)` | `true` |

## 7. The sign of out-of-plane motion

2D DIC reads an out-of-plane translation as a uniform false strain (GPG2 Example 2.1, Eqn. 2.1c; KR-085):

false strain = d1 / (d1 + delta) - 1

with d1 the stand-off distance and delta **positive away from the camera**. A test piece that moves away looks
smaller, so the false strain is negative (an apparent contraction); one that moves towards the camera gives a
positive false strain (an apparent expansion). 1 mm at a 250 mm stand-off is about -0.4 % away and +0.4 % towards
(GPG2 Table 2.1). `k-dic design` uses the same function (KR-205), and the measured counterpart is KR-203 (c).

| Statement | Code | Value |
|---|---|---|
| 1 mm away from the camera at 250 mm | `kdic.design.out_of_plane.false_strain(250.0, 1.0)` | `-0.003984063745019917` |
| 1 mm towards the camera at 250 mm | `kdic.design.out_of_plane.false_strain(250.0, -1.0)` | `0.004016064257028162` |
| No motion, no false strain | `kdic.design.out_of_plane.false_strain(1000.0, 0.0)` | `0.0` |
