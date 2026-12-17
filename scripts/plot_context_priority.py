"""Render nonmodal gather counts from the whole-bundle priority experiment."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "svg.hashsalt": "context-priority",
        }
    )
    records = {r["arm"]: r for r in rows("priority_scores") if r["support"] == "all"}
    methods = ["typed", "joint", "priority", "rotated", "position"]
    labels = ["Typed", "All at once", "Family first", "Shifted image¹", "Position"]
    fig = plt.figure(figsize=(11.7, 4.7), facecolor="white")
    fig.text(
        0.04,
        0.89,
        "Most recovered gather labels still miss the required amount",
        size=16,
        weight="bold",
    )
    fig.text(
        0.04,
        0.82,
        "1,149 matched gathers with a target ratio other than 1.1. Each successive check includes the preceding checks.",
        color=SLATE,
    )
    for i, label in enumerate(labels):
        r = records[methods[i]]
        if not (
            int(r["other_match"])
            == 1149
            >= int(r["other_family"])
            >= int(r["other_side"])
            >= int(r["other_hits"])
        ):
            raise ValueError("Invalid count")
        fig.text(
            0.04,
            0.615 - 0.097 * i,
            label,
            weight="bold" if i in (1, 2) else "normal",
            va="center",
        )
    for j, (key, title) in enumerate(
        [
            ("other_family", "Gather"),
            ("other_side", "Correct donor"),
            ("other_hits", "Within 3 mm"),
        ]
    ):
        left = 0.199 + 0.266 * j
        fig.text(left, 0.712, title, weight="bold", size=11)
        ax = fig.add_axes([left, 0.1785, 0.235, 0.485])
        for i, arm in enumerate(methods):
            x = int(records[arm][key])
            color = TEAL if i == 2 else RUST if i == 1 else SLATE
            ax.barh(i, 1149, height=0.4, color=LIGHT)
            ax.barh(i, x, height=0.4, color=color)
            ax.text(1180, i, str(x), va="center", color=color, weight="bold")
        ax.set(xlim=(0, 1370), ylim=(4.5, -0.5))
        ax.axis("off")
    fig.text(
        0.04,
        0.107,
        "¹ Family first with another design’s image and the original predicted plan. Position uses Typed labels and per-position frequencies.",
        color=SLATE,
        size=9,
    )
    fig.text(
        0.04,
        0.05,
        "All at once and Family first use the same candidate vectors, features and kernel weights. Bar lengths use a common denominator.",
        color=SLATE,
        size=9,
    )
    return fig


if __name__ == "__main__":
    f = figure()
    dest = ROOT / "paper/context_priority.svg"
    f.savefig(dest, metadata={"Date": None})
    dest.write_bytes(
        (
            "\n".join(x.rstrip() for x in dest.read_text(encoding="utf8").splitlines())
            + "\n"
        ).encode("utf8")
    )
    plt.close(f)
