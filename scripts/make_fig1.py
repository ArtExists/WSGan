"""Figure 1 schematic: class tree, shared noised trunk, split time t_a, handover t_h, warm-start path.

Illustration only: no data, no measured numbers. Output: results/figures/fig1_schematic.{png,pdf}
Run: python scripts/make_fig1.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"

SEEN = "#2b6cb0"      # seen classes
UNSEEN = "#c0392b"    # unseen class u
OTHER = "#9aa5b1"     # other subtree
NOISE = "#555555"     # T-noise baseline
INK = "#222222"

plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})


def smooth(x0, x1, y0, y1, n=100):
    """Smooth step curve from (x0, y0) to (x1, y1)."""
    x = np.linspace(x0, x1, n)
    s = (x - x0) / (x1 - x0)
    return x, y0 + (y1 - y0) * (3 * s ** 2 - 2 * s ** 3)


def node(ax, x, y, label, color, filled=True, r=0.33, fs=10):
    ax.add_patch(plt.Circle((x, y), r, facecolor=color if filled else "white", edgecolor=color, lw=2, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=fs, zorder=4,
            color="white" if filled else color, fontweight="bold")


def panel_tree(ax):
    ax._fig1_title = "(a) Class tree"
    edges = [((2.5, 4.0), (1.0, 2.6)), ((2.5, 4.0), (4.0, 2.6)),
             ((1.0, 2.6), (0.3, 1.0)), ((1.0, 2.6), (1.7, 1.0)),
             ((4.0, 2.6), (3.0, 1.0)), ((4.0, 2.6), (4.0, 1.0)), ((4.0, 2.6), (5.0, 1.0))]
    for (x0, y0), (x1, y1) in edges:
        ax.plot([x0, x1], [y0, y1], color="#888888", lw=1.5, zorder=1)
    node(ax, 2.5, 4.0, "r", "#666666")
    node(ax, 1.0, 2.6, "b", OTHER)
    node(ax, 0.3, 1.0, "", OTHER)
    node(ax, 1.7, 1.0, "", OTHER)
    node(ax, 4.0, 2.6, "a", INK)
    node(ax, 3.0, 1.0, "c₁", SEEN)
    node(ax, 4.0, 1.0, "c₂", SEEN)
    node(ax, 5.0, 1.0, "u", UNSEEN, filled=False)
    ax.annotate("a: deepest ancestor of u\nwith seen descendants", xy=(4.3, 2.75), xytext=(4.0, 3.75),
                fontsize=8.5, ha="left", va="bottom", color=INK,
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.8))
    ax.text(3.5, 0.4, "seen", ha="center", va="top", fontsize=9, color=SEEN)
    ax.text(5.0, 0.4, "unseen", ha="center", va="top", fontsize=9, color=UNSEEN)
    ax.set_xlim(-0.2, 6.6)
    ax.set_ylim(-0.2, 4.8)
    ax.set_aspect("equal")
    ax.axis("off")


def panel_diffusion(ax):
    ax._fig1_title = "(b) Generation along diffusion time"
    T, t_b, t_h, t_a, x0 = 0.0, 1.6, 4.0, 5.3, 9.0   # x-axis runs from t = T (left) to t = 0 (right)
    y_root, y_b, y_a = 2.4, 0.5, 3.3
    leaves = {"u": (4.4, UNSEEN), "c₂": (3.3, SEEN), "c₁": (2.2, SEEN)}

    # class-mean branches: the coarse split happens early, the children of a split late at t_a
    ax.plot([T + 0.4, t_b], [y_root, y_root], color="#666666", lw=6, solid_capstyle="round", alpha=0.35)
    x, y = smooth(t_b, t_b + 1.3, y_root, y_b)
    ax.plot(x, y, color=OTHER, lw=3, alpha=0.4)
    ax.plot([t_b + 1.3, x0], [y_b, y_b], color=OTHER, lw=3, alpha=0.4)
    x, y = smooth(t_b, t_b + 1.3, y_root, y_a)
    ax.plot(x, y, color=INK, lw=5, alpha=0.3)
    ax.plot([t_b + 1.3, t_a], [y_a, y_a], color=INK, lw=5, alpha=0.3, solid_capstyle="round")
    for name, (yl, col) in leaves.items():
        x, y = smooth(t_a, t_a + 2.0, y_a, yl)
        ls = (0, (3, 2)) if name == "u" else "-"
        ax.plot(x, y, color=col, lw=3, alpha=0.45, ls=ls)
        ax.plot([t_a + 2.0, x0], [yl, yl], color=col, lw=3, alpha=0.45, ls=ls)
        ax.text(x0 + 0.2, yl, name, va="center", fontsize=10, color=col, fontweight="bold")
    ax.text(x0 + 0.2, y_b, "leaves of b", va="center", fontsize=8.5, color=OTHER)
    ax.text(t_h - 0.15, y_a + 0.3, "shared trunk of a", ha="right", va="bottom", fontsize=8.5, color=INK)

    # split time t_a and handover t_h (vertical guides kept clear of the labels)
    ax.plot([t_a, t_a], [-0.55, 5.3], color=INK, lw=1, ls=":")
    ax.text(t_a + 0.1, -0.6, "$t_a$: split time of a\n(E-cls probe)", ha="left", va="top", fontsize=8.5)
    ax.plot([t_h, t_h], [-0.55, 5.3], color=UNSEEN, lw=1.2)
    ax.text(t_h - 0.1, 5.3, "$t_h$: handover\n$\\lambda_h=\\lambda_a-2\\log s$", ha="right", va="top",
            fontsize=8.5, color=UNSEEN)

    # T-real warm start: a seen feature of c1, forward-noised to t_h, then reverse with u's attributes
    yc1, yu = leaves["c₁"][0], leaves["u"][0]
    ax.plot(x0 - 0.05, yc1, "o", color=SEEN, ms=7, zorder=5)
    ax.add_patch(FancyArrowPatch((x0 - 0.15, yc1 - 0.05), (t_h + 0.12, y_a - 0.08),
                                 connectionstyle="arc3,rad=-0.35", arrowstyle="-|>", mutation_scale=12,
                                 color=SEEN, lw=1.5, ls=(0, (4, 3)), zorder=4))
    ax.text(7.0, 0.95, "forward-noise a real seen\nfeature of c₁ to $t_h$", ha="center", va="center",
            fontsize=8.5, color=SEEN)
    ax.plot(t_h, y_a, "o", color=UNSEEN, ms=8, zorder=6)
    x, y = smooth(t_h, x0 - 0.1, y_a, yu)
    ax.plot(x[:-4], y[:-4], color=UNSEEN, lw=2.2, zorder=4)
    ax.annotate("", xy=(x0 - 0.05, yu), xytext=(x[-5], y[-5]),
                arrowprops=dict(arrowstyle="-|>", color=UNSEEN, lw=2.2, mutation_scale=12), zorder=4)
    ax.text(7.0, 5.0, "reverse diffusion with\nu's attributes (T-real)", ha="center", va="center",
            fontsize=8.5, color=UNSEEN)

    # T-noise baseline: full reverse path from pure noise
    ax.plot(T + 0.1, -0.6, "s", color=NOISE, ms=6)
    x, y = smooth(T + 0.1, x0 - 0.1, -0.6, yu + 0.12)
    ax.plot(x, y, color=NOISE, lw=1.3, ls=(0, (2, 2)))
    ax.text(T + 0.1, -1.0, "T-noise baseline: full path\nfrom $x_T\\sim\\mathcal{N}(0,I)$", fontsize=8.5, color=NOISE, va="top")

    # time axis
    ax.annotate("", xy=(x0 + 0.3, -1.8), xytext=(T, -1.8), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1))
    ax.text(T, -2.0, "t = T (noise)", fontsize=9, va="top")
    ax.text(x0 + 0.3, -2.0, "t = 0 (features)", fontsize=9, va="top", ha="right")
    ax.text((T + x0) / 2, -2.0, "sampling direction", fontsize=9, va="top", ha="center", color="#666666")
    ax.set_xlim(-0.3, 10.6)
    ax.set_ylim(-2.6, 5.9)
    ax.axis("off")


def panel_classifier(ax):
    ax._fig1_title = "(c) GZSL classifier"
    boxes = [(0.2, 3.0, "real seen\nfeatures", SEEN), (0.2, 1.1, "synthetic unseen\nfeatures\n(N per class)", UNSEEN)]
    for x, y, txt, col in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 2.6, 1.1, boxstyle="round,pad=0.08", facecolor="white",
                                    edgecolor=col, lw=1.8))
        ax.text(x + 1.3, y + 0.55, txt, ha="center", va="center", fontsize=8.5, color=col)
        ax.annotate("", xy=(3.55, 2.75), xytext=(x + 2.7, y + 0.55),
                    arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.2))
    ax.add_patch(FancyBboxPatch((3.6, 2.2), 2.2, 1.1, boxstyle="round,pad=0.08", facecolor="#f3f4f6",
                                edgecolor=INK, lw=1.5))
    ax.text(4.7, 2.75, "softmax\nclassifier", ha="center", va="center", fontsize=9)
    ax.text(4.8, 1.75, "test on seen + unseen\nclasses: U, S, H", ha="center", va="top", fontsize=8,
            color="#444444")
    ax.set_xlim(0, 6.2)
    ax.set_ylim(0.3, 5.2)
    ax.axis("off")


def main() -> None:
    fig = plt.figure(figsize=(13.5, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.9, 0.95], wspace=0.08)
    axes = [fig.add_subplot(gs[i]) for i in range(3)]
    for ax, draw in zip(axes, (panel_tree, panel_diffusion, panel_classifier)):
        draw(ax)
    fig.canvas.draw()   # apply the equal aspect of panel (a) so titles can share one baseline
    for ax in axes:
        fig.text(ax.get_position().x0, 0.93, ax._fig1_title, fontsize=11, fontweight="bold", ha="left")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig1_schematic.{ext}", dpi=300, bbox_inches="tight")
    print("saved", OUT / "fig1_schematic.png")


if __name__ == "__main__":
    main()
