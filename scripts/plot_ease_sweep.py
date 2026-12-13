"""Plot both validation outcomes across the full measured-label threshold sweep."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    grid = {r["minimum"]: r for r in rows("ease_thresholds") if r["support"] == "total"}
    assert len(grid) == 12 and all(r["n"] == "500" for r in grid.values())
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "svg.hashsalt": "ease-sweep-1212",
            "axes.labelcolor": SLATE,
        }
    )
    f, axs = plt.subplots(1, 2, figsize=(11.6, 4.3))
    f.subplots_adjust(left=0.064, right=0.96, top=0.724, bottom=0.22, wspace=0.24)
    f.text(
        0.04,
        0.92,
        "Changing the minimum ease inferred from edge lengths",
        color=INK,
        weight="bold",
        size=16,
    )
    f.text(
        0.04,
        0.846,
        "500 development images   /   Frozen Separate drawings and gather decisions   /   No new geometry solve",
        color=SLATE,
    )
    for ax, (k, title, limit, step) in zip(
        axs,
        [
            ("joint", "Designs passing both checks", 100, 20),
            ("ease_three", "Correct ease instructions", 400, 100),
        ],
        strict=True,
    ):
        v = [int(grid[str(i)][k]) for i in range(11)]
        p = int(grid["program"][k])
        i = v.index(max(v))
        ax.set_title(title, loc="left", fontsize=12, pad=9, color=INK, weight="bold")
        ax.set_xlim(-0.4, 10.4)
        ax.set_ylim(-limit * 0.035, limit)
        ax.set_xticks(range(11))
        ax.set_yticks(range(0, limit + 1, step))
        ax.tick_params(length=0, colors=SLATE, pad=5, labelsize=9)
        ax.grid(axis="y", color=LIGHT)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.axhline(p, ls=(0, (5, 3)), lw=1.8, color=TEAL)
        ax.text(
            10.3,
            p + limit * 0.025,
            f"Program labels   {p}",
            ha="right",
            color=TEAL,
            weight="bold",
            fontsize=9,
        )
        ax.plot(range(11), v, color=RUST, lw=2, marker="o", ms=5)
        ax.annotate(
            f"Best measured   {v[i]}",
            (i, v[i]),
            xytext=(4, -27 if i == 0 else 8),
            textcoords="offset points",
            ha="left" if i == 0 else "center",
            color=RUST,
            fontsize=9,
            weight="bold",
        )
        ax.set_xlabel("Extra minimum excess (%)", labelpad=7)
    f.text(
        0.04,
        0.042,
        "Designs must pass rule and geometry checks. A correct ease instruction has the right donor and cap within 3 mm of the request.",
        color=SLATE,
        size=9,
    )
    return f


if __name__ == "__main__":
    fig = figure()
    path = ROOT / "paper/ease_sweep.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_bytes(
        (
            "\n".join(x.rstrip() for x in path.read_text(encoding="utf8").splitlines())
            + "\n"
        ).encode()
    )
    plt.close(fig)
