"""The template of every run figure: canvas, type, colours, marks, footer and the fixed texts (spec 004 FR-010,
FR-016, FR-023, FR-036, FR-038-FR-040, FR-048; contract §8).

Provenance: written by the lane FIG builder from spec 004 and the author's figure rules (gem_style_v2 FIGURES.md
item 1: 10 pt text and ticks, 11 pt axis labels, 12 pt panel letters, nothing below 9.5 pt); figkit's export rules
(an exact canvas, never "tight", `42:figkit/style.py:100-101`; dates out, TrueType fonts embedded,
`42:figkit/export.py:78-88`) and the harness's pyplot-free figures (`validation/harness/.../figures.py:4-8`) are
re-implemented here; no third-party code. The colours were measured against both colour tables before the tests
(plans/logs/FIG.md): every no-value colour and the mark ink lie at least 10 dE00 from every table entry (an
engine convention, as is min 10 dE00 under deutan and protan; not a standard: only WCAG 3:1 is one).
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path

CANVAS_W_MM = 160.0              # SFIG.canvas_width_mm (STY:9)
DPI = 300                        # SFIG.png_dpi
MM = 1 / 25.4                    # inch per mm
TEXT_PT, LABEL_PT, PANEL_PT = 10.0, 11.0, 12.0
LINE_PT, MARK_EDGE_PT = 0.75, 0.75
INK = "#000000"                  # text and axes
NO_VALUE_GROUND = "#9A9A9A"      # failed, masked and hole cells (min 16.11 dE00 to the tables)
NO_VALUE_HATCH = "#6E6E6E"       # its diagonal hatch (18.77 dE00; blends with the ground >= 16.11)
NO_VALUE_PATTERN = "///"
MARK_INK = "#3B2A4A"             # the one ink of every mark (12.83 dE00; contrast 4.62:1 on the ground)
CONVERGED_GREY = "#4D4D4D"       # converged cells of the status map (15.28 dE00)
DOT_PATTERN = "...."             # the dot hatch of FR-048 (dots, never the fill's diagonals)
DOT_INK_LIGHT, DOT_INK_DARK = "#262626", "#FFFFFF"   # dots on a light cell, dots on a dark cell (split at L* 50)
SERIES = (("#3B2A4A", "-", "o"), ("#7A7A7A", "--", "s"), ("#3B2A4A", ":", "^"))   # cut curves: colour, style, mark
BAND_FILL = "#D9D9D9"            # the floor band behind a cut curve
GREEK_EPS, MU = "\u03b5", "\u00b5"
STRAIN_UNIT = MU + GREEK_EPS     # microstrain (Q5, D-76e)
SIGMA = "\u03c3"


# ---------------------------------------------------------------- template parameters (T044; D-76c, D-76f)
# The style variants put to the author change only these, LINE_PT, NO_VALUE_PATTERN and DOT_PATTERN (they change the
# look only: kdic/tests/test_figures_template.py); the chosen values are fixed here before the code freeze. Changing
# one regenerates the golden images (kdic/tests/test_figures_golden.py).
REFERENCE_ALPHA = 1.0            # the reference image around the lattice: 1 shown as recorded, below 1 dimmed
COLOUR_BAR_H_MM = 4.0            # the height of a colour bar
COLOUR_BAR_W_FRAC = 1.0          # the colour bar's width as a share of the map's width
COLOUR_BAR_CENTRED = False       # a shorter bar centred under the map (False: from the map's left edge)
COLOUR_BAR_FIRST = False         # the colour bar right under the map's x axis and the scale bar below it
MARK_SCALE, MARK_MIN_PT, MARK_MAX_PT = 0.6, 3.0, 6.0   # a mark is this share of a cell, within these sizes
HATCH_LINE_PT = 0.6              # the strokes of the no-value fill's diagonals and of the dot hatch
CUT_LINE_PT, CUT_MARKER_PT = 1.0, 3.5                  # the curves of a cut and the marker of each point on them
CUT_SIDE_BY_SIDE = False         # two cut panels in one row (False: one above the other)
LEGEND_ABOVE = False             # the legend above the panels (False: below them)
LEGEND_BALANCED = False          # a legend grid of whole rows, 1 x n or n/2 x 2 (False: two columns when they fit)
FOOTER_PACKED = True             # footer items joined by " | " up to the canvas width; False: one item per line
FOOTER_RULE_PT = 0.0             # a rule of this width above the footer (0: none)
# Not a template parameter of D-89a: the compact footer (draw_map.compact_footer), the default since D-97a (FR-036,
# at most seven lines); FOOTER_PACKED is then not used. False gives the layout before D-97a.
FOOTER_COMPACT = True

@dataclass(frozen=True)
class Mark:
    marker: str
    label: str
    ink: str = MARK_INK


# K-DIC's ten failure reasons in five classes, one shape each (spec "Words used here"; kdic/status.py:13-24); the
# strain failure (NO_WINDOW, metrology/strain.py:36) has a sixth shape. MASKED and holes carry the fill only.
FAILURE_CLASSES = {
    "did not converge": ("MAX_ITER", "DIVERGED"),
    "poor pattern": ("FLAT", "SINGULAR", "DEGENERATE"),
    "outside or not reached": ("OUT_OF_BOUNDS", "NOT_REACHED"),
    "rejected": ("REJECTED_NOISE", "DISCONTINUITY"),
    "bad input": ("NAN_INPUT",),
}
STRAIN_FAILURE = "strain not computed (too few valid neighbours)"
MARKS = {
    "did not converge": Mark("x", "did not converge"),
    "poor pattern": Mark("o", "poor pattern (flat, singular or degenerate subset)"),
    "outside or not reached": Mark("^", "outside the image or not reached"),
    "rejected": Mark("D", "rejected (noise test or discontinuity)"),
    "bad input": Mark("s", "bad input (not a number in the image)"),
    STRAIN_FAILURE: Mark("+", STRAIN_FAILURE),
}
# A kept value with a warning mark of the register (kdic.flag_words; T8-FLAGS items 4 and 5, D-167e): a hollow
# hexagon, a shape no failure class uses, on the value's coloured cell. One grouped legend entry: six marks beside
# the six failure classes, the fill and the dots would pass LEGEND_MAX, so each mark and its count are in the notes.
WARNING = "warning"              # the key of the warning mark among a cut's marks
WARNING_MARK = Mark("h", "a value kept with a warning mark (each mark and its count in the notes)")
NO_VALUE_LABEL = "no value: failed, masked or no point"
CONVERGED_LABEL = "converged"


def class_of(status_name: str) -> str | None:
    for cls, names in FAILURE_CLASSES.items():
        if status_name in names:
            return cls
    return None


LEGEND_MAX = 8                   # SFIG.legend_entries_max (42:INSPECTION_GUIDE.md:72)


def check_legend(entries) -> None:
    if len(entries) > LEGEND_MAX:
        raise ValueError(f"a legend holds at most {LEGEND_MAX} entries, got {len(entries)}")


def legend_handlers() -> dict:
    """A merged legend entry (a tuple of marks, FIG-A1) shows its marks side by side, none drawn over another."""
    from matplotlib.legend_handler import HandlerTuple  # noqa: PLC0415
    return {tuple: HandlerTuple(ndivide=None, pad=0.0)}


# ---------------------------------------------------------------- fixed texts (no run data in them)
RECORD_LINE = "Drawing of a run's results; not part of the verification record"   # FR-036 (C11 fallback home)
STATUS = "RESULT of a K-DIC run; a drawing of its results, not part of the verification record"
LENS_STATEMENT = "as measured on the recorded images; lens-corrected values are not drawn in this build"
LENS_FLOOR = ("lens distortion: not visible in static images (it needs rigid-translation images, "
              "GPG2:3417-3422)")
NO_STRAIN = "strain: not computed in this run (GPG row A9: displacement)"
NO_SIGMA = "\u03c3: not in this run"
NOT_ATTACHED = "noise floor: not attached to this run"
SAMPLED = "map sampled for display: one cell is smaller than one pixel"
CELL_NOTE = ("a cell marks where a value was measured, not the spatial resolution (the subset and, for strain, the "
             "virtual strain gauge set that)")
DECIMATION = ("a reference image larger than the output is decimated for display (nearest pixel), which can alias "
              "its speckle; the analysed values are never resampled")
AXES = ("axes in px of the analysed image: x to the right, y downward, (0, 0) at the centre of the top-left pixel; "
        "u > 0 points right, v > 0 points down (total displacement from image 0)")
TENSOR_SHEAR = f"{GREEK_EPS}xy is the tensor shear, half the engineering shear \u03b3xy"
SUPERPIXEL = "1 px is one 2 x 2 superpixel of the a7 II RAW image"
FLOOR_LABEL = "static images: the frame's mean subtracted"
BAND_LABEL = "per-component floor"
LIMIT_RULE = "smallest 1-2-5 value at or above the {p}th percentile of |{q}| over the valid points of all frames"
NO_CONVERGED = "no converged point in this frame"
FIXED_TEXTS = (LENS_FLOOR, NO_STRAIN, "GPG row A9", "GPG row A2", "GPG row A3", "KR-202", "KR-103", "D-24",
               "GPG2:3417-3422", "GPG2:3414-3416", "1-2-5", "2 x 2", "(0, 0)", "Lab Release 1.1", "Table 6.2",
               "A10", "A9a-A9e", "A1", "A9", "u > 0", "v > 0", "image 0", "k = 1", "k = 3")


# ---------------------------------------------------------------- type and rcParams (contract §8)
@functools.cache
def font_file() -> Path:
    """DejaVu Sans from matplotlib's own data folder (FR-038), never a font-list lookup: this PC also holds a copy
    in C:\\Windows\\Fonts, and a lookup by name depends on the scan order (review R1, N5)."""
    import matplotlib  # noqa: PLC0415
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    if not path.is_file():
        raise FileNotFoundError(f"the shipped font {path.name} is missing from matplotlib's data folder")
    return path


def font(size: float = TEXT_PT, weight: str = "normal"):
    from matplotlib.font_manager import FontProperties  # noqa: PLC0415
    if weight != "normal":
        return FontProperties(fname=font_file().with_name("DejaVuSans-Bold.ttf"), size=size)
    return FontProperties(fname=font_file(), size=size)


def rc() -> dict:
    return {
        "font.family": "sans-serif", "font.size": TEXT_PT, "text.parse_math": False, "axes.unicode_minus": True,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "standard", "savefig.pad_inches": 0.0,
        "path.simplify": False, "image.interpolation": "nearest", "image.resample": False,
        "axes.linewidth": LINE_PT, "xtick.major.width": LINE_PT, "ytick.major.width": LINE_PT,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0, "lines.linewidth": 1.0, "hatch.linewidth": HATCH_LINE_PT,
        "axes.edgecolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.labelcolor": INK, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": False, "axes.formatter.useoffset": False, "svg.hashsalt": "kdic-figures",
    }


def new_figure(width_mm: float, height_mm: float):
    """A pyplot-free Figure with an Agg canvas, of the exact canvas size."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: PLC0415
    from matplotlib.figure import Figure  # noqa: PLC0415
    fig = Figure(figsize=(width_mm * MM, height_mm * MM), dpi=DPI)
    FigureCanvasAgg(fig)
    return fig


def footer_segments(release: dict, run_id: str, digest: str, drawn_by: str | None) -> list[str]:
    """FR-036: the run's own release name, label and verification state (never retyped), the run id, a short
    result digest, the record line and, when another build draws, "drawn by K-DIC <version>"."""
    segs = [f"{release['name']} | {release['label']}", str(release["verification"]),
            f"Run {run_id} | result {digest[:12]}", RECORD_LINE]
    if drawn_by:
        segs.append(f"drawn by K-DIC {drawn_by}")
    return segs
