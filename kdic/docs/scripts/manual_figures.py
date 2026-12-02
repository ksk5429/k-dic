"""The figures of kdic/docs/MANUAL.md that the Scientific Manual has none for (D-84b, D-98a; lead ruling 53 1.11 (s)).

Usage: python -I kdic/docs/scripts/manual_figures.py [OUT_DIR]   (default: kdic/docs/figures)

Each part draws one formula of MANUAL.md with the numbers of the code that implements it, writes <part>.png, and
writes every plotted number to manual_figures_data.json, which test_manual_gpg.py compares with the code and with the
numbers in MANUAL.md's captions. Theory and explanatory diagrams: no image and no correlation enter.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

import kdic  # noqa: E402
from kdic.image.prefilter import gaussian_kernel  # noqa: E402
from kdic.metrology.vsg import eqn_7_3  # noqa: E402

BLUE, ORANGE, GREY = "#1f77b4", "#ff7f0e", "#7f7f7f"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "figures"


def a2_gaussian_data() -> dict:
    kernels = []
    for sigma, size in ((1.0, 3), (1.0, 7), (2.0, 9)):
        w = gaussian_kernel(sigma, size)
        r = size // 2
        kernels.append({"sigma": sigma, "size": size, "k": list(range(-r, r + 1)), "w": [float(x) for x in w],
                        "sum": float(w.sum())})
    return {"kernels": kernels}


def a6_a7_subset_step_data() -> dict:
    settings = kdic.AnalysisSettings()
    size, step = kdic.Subset().size, settings.points.spacing
    return {"M": 3, "demo_size": 2 * 3 + 1, "subset_px": size, "step_px": step, "shared_px": size - step,
            "overlap_percent": settings.overlap_percent}


def _triangles(cells: int) -> list[list[list[int]]]:
    """MANUAL.md's split rule: cell (i, j) to (i + 1, j + 1) cut along its diagonal from (i, j) to (i + 1, j + 1)."""
    out = []
    for i in range(cells):
        for j in range(cells):
            out.append([[i, j], [i + 1, j], [i + 1, j + 1]])
            out.append([[i, j], [i, j + 1], [i + 1, j + 1]])
    return out


def fe_triangle_data() -> dict:
    cells, node, subset, step = 2, [1, 1], 29, 4
    triangles = _triangles(cells)
    at_node = [t for t in triangles if node in t]
    return {"cells": cells, "points_per_side": cells + 1, "node": node, "triangles": triangles, "triangles_per_cell": 2,
            "triangles_at_node": len(at_node), "subset_px": subset, "step_px": step,
            "vsg_px": eqn_7_3(subset, step, 3), "vsg_one_cell_px": eqn_7_3(subset, step, 2)}


def a2_gaussian_draw(d: dict, fig) -> None:
    ax = fig.add_subplot(1, 1, 1)
    colours = (BLUE, ORANGE, GREY)
    shifts = (-0.12, 0.0, 0.12)
    for kern, colour, shift in zip(d["kernels"], colours, shifts):
        k = [x + shift for x in kern["k"]]
        ax.vlines(k, 0, kern["w"], color=colour, lw=1.6)
        ax.plot(k, kern["w"], "o", color=colour, ms=4,
                label=f"sigma = {kern['sigma']:g} px, {kern['size']} taps")
    ax.set_xlabel("tap k (px)")
    ax.set_ylabel("weight w_k")
    ax.set_ylim(0, 0.5)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Gaussian pre-filter weights (row A2)", fontsize=9)


def a6_a7_subset_step_draw(d: dict, fig) -> None:
    ax1, ax2 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
    m, n = d["M"], d["demo_size"] + 4
    for x in range(n):
        for y in range(n):
            inside = abs(x - n // 2) <= m and abs(y - n // 2) <= m
            ax1.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fc=BLUE if inside else "white", ec=GREY,
                                    lw=0.4, alpha=0.35 if inside else 1.0))
    ax1.add_patch(Rectangle((n // 2 - 0.5, n // 2 - 0.5), 1, 1, fc=ORANGE, ec=GREY, lw=0.4))
    ax1.set_xlim(-0.5, n - 0.5)
    ax1.set_ylim(n - 0.5, -0.5)
    ax1.set_aspect("equal")
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_title(f"(a) M = {m}: {d['demo_size']} x {d['demo_size']} px subset", fontsize=9)
    s, step = d["subset_px"], d["step_px"]
    half = (s - 1) / 2
    for cx, colour in ((0, BLUE), (step, ORANGE)):
        ax2.add_patch(Rectangle((cx - half - 0.5, -half - 0.5), s, s, fill=False, ec=colour, lw=1.5))
        ax2.plot([cx], [0], "o", color=colour, ms=4)
    ax2.add_patch(Rectangle((step - half - 0.5, -half - 0.5), d["shared_px"], s, fc=GREY, alpha=0.25, lw=0))
    ax2.annotate("", xy=(step, half + 4), xytext=(0, half + 4), arrowprops={"arrowstyle": "<->", "lw": 0.8})
    ax2.text(step / 2, half + 7, f"step {step} px", ha="center", fontsize=8)
    ax2.text(step / 2, 0, f"shared\n{d['shared_px']} px", ha="center", va="center", fontsize=8)
    ax2.set_xlim(-half - 4, step + half + 4)
    ax2.set_ylim(half + 10, -half - 4)
    ax2.set_aspect("equal")
    ax2.set_yticks([])
    ax2.set_xlabel("x (px)")
    ax2.set_title(f"(b) {s} px subsets, overlap {d['overlap_percent']:.1f} %", fontsize=9)


def fe_triangle_draw(d: dict, fig) -> None:
    ax1, ax2 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
    node = d["node"]
    for tri in d["triangles"]:
        used = node in tri
        ax1.add_patch(Polygon(tri, closed=True, fc=BLUE if used else "white", alpha=0.35 if used else 1.0,
                              ec=GREY, lw=0.8))
    cells = d["cells"]
    pts = [(i, j) for i in range(cells + 1) for j in range(cells + 1)]
    ax1.plot([p[0] for p in pts], [p[1] for p in pts], "o", color=GREY, ms=4)
    ax1.plot([node[0]], [node[1]], "o", color=ORANGE, ms=7)
    ax1.set_xlim(-0.3, cells + 0.3)
    ax1.set_ylim(cells + 0.3, -0.3)
    ax1.set_aspect("equal")
    ax1.set_xticks(range(cells + 1))
    ax1.set_yticks(range(cells + 1))
    ax1.set_xlabel("column i (data points)")
    ax1.set_ylabel("row j (data points)")
    ax1.set_title(f"(a) {d['triangles_at_node']} triangles at an interior point", fontsize=9)
    s, step = d["subset_px"], d["step_px"]
    half = (s - 1) / 2
    for k, colour in ((-1, BLUE), (1, BLUE)):
        c = k * step
        ax2.add_patch(Rectangle((c - half - 0.5, c - half - 0.5), s, s, fill=False, ec=colour, lw=1.0, ls="--"))
    g = d["vsg_px"] / 2
    ax2.add_patch(Rectangle((-g, -g), 2 * g, 2 * g, fill=False, ec=ORANGE, lw=1.6))
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            ax2.plot([i * step], [j * step], "o", color=GREY, ms=3)
    ax2.plot([0], [0], "o", color=ORANGE, ms=5)
    ax2.set_xlim(-g - 3, g + 3)
    ax2.set_ylim(g + 3, -g - 3)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x (px)")
    ax2.set_title(f"(b) VSG {d['vsg_px']} px ({d['vsg_one_cell_px']} px in one cell)", fontsize=9)


FIGURES = {
    "manual_a2_gaussian": (a2_gaussian_data, a2_gaussian_draw, (5.0, 3.0)),
    "manual_a6_a7_subset_step": (a6_a7_subset_step_data, a6_a7_subset_step_draw, (7.0, 3.8)),
    "manual_fe_triangle": (fe_triangle_data, fe_triangle_draw, (7.0, 3.4)),
}


def figure_data() -> dict:
    """Every plotted number, by part, as the code gives it (JSON types)."""
    return json.loads(json.dumps({part: make() for part, (make, _, _) in FIGURES.items()}))


def main(out_dir: Path = DEFAULT_OUT) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = figure_data()
    with plt.rc_context({"font.size": 8}):
        for part, (_, draw, size) in FIGURES.items():
            fig = plt.figure(figsize=size, dpi=150)
            draw(data[part], fig)
            fig.tight_layout()
            fig.savefig(out / f"{part}.png", metadata={"Software": None})
            plt.close(fig)
    (out / "manual_figures_data.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT)
