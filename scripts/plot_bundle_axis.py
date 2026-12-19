"""Show predicted feasibility and reference-assisted coverage without pooling images across fits."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    plt.rcParams.update(
        {
            "svg.hashsalt": "bundle-axis",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    b = rows("axisgrade_bounds")
    s = rows("axisgrade_scores")
    fig = plt.figure(figsize=(12, 5.35))
    fig.text(
        0.027,
        0.91,
        "How much of the program can the representation express?",
        color=INK,
        weight="bold",
        fontsize=16,
    )
    fig.text(
        0.027,
        0.842,
        "Designs passing each test under unrestricted seam assignment. Values are means over three fits on the same inputs.",
        color=SLATE,
        fontsize=10,
    )
    fields = [
        ("mapped", "Compatible stitched graph", SLATE),
        ("vocabulary_side", "Type and direction only", RUST),
        ("vocabulary", "Training medians", RUST),
        ("free_grid", "Shared grid", RUST),
        ("fixed_grid", "Shared grid, predicted roles", RUST),
        ("median", "Predicted roles, median", TEAL),
        ("axis", "Predicted roles and amount", TEAL),
    ]
    for j, (tag, title, maximum, step) in enumerate(
        [
            ("all", "A    All 500 designs", 350, 50),
            ("unseen", "B    111 unseen contours", 35, 5),
        ]
    ):
        ax = fig.add_axes([0.265 + 0.373 * j, 0.218, 0.325, 0.52])
        ax.set_xlim(0, maximum)
        ax.set_ylim(6.6, -0.6)
        ax.set_xticks(range(0, maximum + 1, step))
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0, labelcolor=SLATE, labelsize=9, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.xaxis.grid(color=LIGHT, linewidth=0.7)
        ax.set_title(title, loc="left", weight="bold", color=INK, fontsize=11, pad=10)
        ax.axhline(4.5, color=LIGHT, lw=1.0)
        for y, (field, label, color) in enumerate(fields):
            values = (
                [int(r[field]) for r in b if r["support"] == tag]
                if field != "axis"
                else [
                    int(r["possible"])
                    for r in s
                    if r["support"] == tag and r["method"] == "axis"
                ]
            )
            assert len(values) == 3
            avg = sum(values) / 3
            ax.barh(y, avg, height=0.52, color=color)
            ax.text(
                avg + 0.014 * maximum,
                y,
                f"{avg:.1f}",
                va="center",
                fontsize=9,
                color=INK,
                weight="bold",
            )
            if not j:
                ax.text(
                    -0.032,
                    y,
                    label,
                    ha="right",
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    fontsize=10,
                    color=color,
                )
    fig.text(
        0.027,
        0.09,
        "Orange rows use the reference to select a compatible assignment of operations or amounts. Teal rows use the generated instructions.",
        size=9,
        color=SLATE,
    )
    fig.text(
        0.027,
        0.043,
        "Every row relaxes geometric matching. A compatible program may still fail when drawn, projected or cut.",
        size=9,
        color=SLATE,
    )
    return fig


if __name__ == "__main__":
    f = figure()
    out = ROOT / "paper/bundle_axis.svg"
    f.savefig(out, metadata={"Date": None})
    out.write_bytes(
        (
            "\n".join(s.rstrip() for s in out.read_text("utf8").splitlines()) + "\n"
        ).encode()
    )
    plt.close(f)
