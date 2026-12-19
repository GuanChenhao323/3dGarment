"""Analytical sketch of three declarations at the same fixed receiver length."""

from matplotlib.patches import Polygon
from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt


def figure():
    plt.rcParams.update(
        {
            "svg.hashsalt": "one-stitch",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    f = plt.figure(figsize=(12, 3.75))
    left = f.add_axes([0.015, 0.045, 0.325, 0.90])
    left.set_xlim(-10, 223)
    left.set_ylim(-15, 183)
    left.set_aspect("equal")
    left.axis("off")
    left.text(0, 170, "One proposed stitch", weight="bold", size=13, color=INK)
    left.add_patch(
        Polygon(
            [(-2, 135), (190, 135), (188, 86), (0, 86)], fc="#e2f1ee", ec=TEAL, lw=1.2
        )
    )
    left.add_patch(
        Polygon([(4, 45), (184, 45), (184, 14), (4, 14)], fc="#e7eef4", ec=INK, lw=1.2)
    )
    for x in (0, 188):
        left.plot([x, 4 if x == 0 else 184], [86, 45], "--", lw=1, color=SLATE)
    for y, x, c in [(86, 0, TEAL), (45, 4, INK)]:
        left.plot([x, 188 - x], [y, y], "-o", color=c, lw=3, ms=5)
    left.text(94, 109, "Sleeve edge   188 mm", ha="center", color=INK, size=10.5)
    left.text(94, 62, "paired edges", ha="center", color=SLATE, size=10)
    left.text(94, 25, "Cuff   180 mm", ha="center", color=INK, size=10.5)
    ax = f.add_axes([0.50, 0.205, 0.475, 0.615])
    f.text(
        0.35,
        0.875,
        "Sleeve lengths allowed by each declaration",
        weight="bold",
        size=13,
        color=INK,
    )
    f.text(
        0.35,
        0.792,
        "Cuff held at 180 mm, before evaluation tolerance",
        color=SLATE,
        size=10,
    )
    ax.set_xlim(172, 234)
    ax.set_ylim(-0.55, 2.78)
    ax.axvline(188, ymax=0.89, color=RUST, lw=1.4, ls="--", zorder=1)
    ax.text(189, 2.45, "proposed 188", color=RUST, size=9.5)
    for i, (title, a, b, label) in enumerate(
        [
            ("Equal", 180, 180, "180"),
            ("Ease up to 5%", 180, 189, "180–189"),
            ("Gather at 1.25×", 225, 225, "225"),
        ]
    ):
        y = 2 - i
        ax.plot([172, 234], [y, y], color=LIGHT, lw=0.9, zorder=0)
        ax.text(170, y, title, va="center", ha="right", size=10.8, color=INK)
        ax.plot([a, b], [y, y], "-o", ms=7, color=TEAL, lw=4)
        ax.text(b + 1.7, y, label, va="center", size=10, color=TEAL, weight="bold")
    ax.set_xticks([180, 190, 200, 210, 220, 230])
    ax.set_yticks([])
    ax.tick_params(length=0, labelsize=9.5, colors=SLATE)
    ax.set_xlabel("Sleeve edge length (mm)", labelpad=6, color=SLATE)
    for s in ax.spines.values():
        s.set_visible(False)
    return f


if __name__ == "__main__":
    f = figure()
    path = ROOT / "paper/one_stitch.svg"
    f.savefig(path, metadata={"Date": None})
    path.write_bytes(
        (
            "\n".join(s.rstrip() for s in path.read_text("utf8").splitlines()) + "\n"
        ).encode()
    )
    plt.close(f)
