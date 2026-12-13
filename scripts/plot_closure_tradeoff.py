"""Render joint criteria from aggregate development tables only."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows

ARMS = (
    ("equal", "Equal"),
    ("local", "Local lookup"),
    ("backoff", "Backoff lookup"),
    ("separate_fixed", "Fixed ratio"),
    ("separate", "Predicted"),
    ("small", "Motion switch"),
)
COLUMNS = (
    ("t2", "T2 pass", 500),
    ("verified", "Verified", 500),
    ("nonmodal_hit", "Nonmodal gather hit", 986),
)


def figure():
    data = {
        r["method"]: r for r in rows("closure_concentration") if r["support"] == "all"
    }
    controls = {
        r["method"]: r for r in rows("geometry_controls_500") if r["support"] == "total"
    }
    assert controls["separate"]["nonmodal"] == "986"
    assert all(int(data[k]["n"]) == 500 for k, _ in ARMS)
    assert data["separate"]["verified"] == controls["separate"]["verified"]
    plt.rcParams.update(
        {
            "svg.hashsalt": "closure-tradeoff",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.35))
    fig.subplots_adjust(left=0.177, right=0.984, top=0.71, bottom=0.179, wspace=0.19)
    fig.text(
        0.025,
        0.917,
        "Garment verification and local gather accuracy favor different methods",
        color=INK,
        weight="bold",
        size=16,
    )
    fig.text(
        0.025,
        0.854,
        "Same 500 development images   /   15 rejected drawings count as failures   /   Higher is better",
        color=SLATE,
        size=10,
    )
    for ax, (key, title, n) in zip(axes, COLUMNS, strict=True):
        ax.set_xlim(0, 68)
        ax.set_ylim(-0.55, len(ARMS) - 0.45)
        ax.set_axisbelow(True)
        ax.set_xticks([0, 20, 40, 60], ["0", "20%", "40%", "60%"])
        ax.tick_params(length=0, colors=SLATE, labelsize=9, pad=5)
        ax.set_yticks([])
        ax.set_title(title, loc="left", color=INK, weight="bold", size=11, pad=14)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color=LIGHT, linewidth=0.7)
        for pos, (m, label) in enumerate(reversed(ARMS)):
            color = {"separate": TEAL, "small": RUST}.get(m, SLATE)
            v = int(data[m][key])
            x = 100 * v / n
            if ax is axes[0]:
                ax.text(
                    -3,
                    pos,
                    label,
                    va="center",
                    ha="right",
                    color=color,
                    size=10,
                    weight="bold" if color != SLATE else "normal",
                )
            ax.barh(
                pos, x, height=0.33, color=color, alpha=1 if color != SLATE else 0.68
            )
            if v == 0:
                ax.scatter(
                    [0],
                    [pos],
                    s=15,
                    marker="o",
                    edgecolor=color,
                    facecolor="white",
                    clip_on=False,
                    zorder=3,
                )
            ax.text(
                x + 1.5,
                pos,
                f"{v}",
                va="center",
                ha="left",
                color=color,
                weight="bold",
                size=9,
            )
    fig.text(
        0.025,
        0.033,
        "Labels are counts. The first two columns use 500 designs. The third uses 986 matched gathers with a ratio other than 1.1.",
        size=9,
        color=SLATE,
    )
    return fig


if __name__ == "__main__":
    f = figure()
    p = ROOT / "paper/closure_tradeoff.svg"
    f.savefig(p, metadata={"Date": None})
    p.write_bytes(
        (
            "\n".join(line.rstrip() for line in p.read_text("utf8").splitlines()) + "\n"
        ).encode()
    )
    plt.close(f)
