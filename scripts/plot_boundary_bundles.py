"""Plot the two development comparisons directly from the public count tables."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def counts(file, methods, metrics):
    data = {
        r["method"]: r
        for r in rows("bundles_" + file + "_scores")
        if r["support"] == "all"
    }
    if any(int(data[m]["n"]) != 388 for m in methods):
        raise ValueError("Expected 388 images")
    return [[int(data[m][k]) for k in metrics] for m in methods]


def figure():
    plt.rcParams.update(
        {
            "svg.hashsalt": "bundle-fyp",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
        }
    )
    fig = plt.figure(figsize=(11.7, 4.85), facecolor="white")
    fig.text(
        0.035, 0.925, "Which decisions survive the next check?", size=18, weight="bold"
    )
    fig.text(
        0.035,
        0.856,
        "388 paired development images    /    Each count is a whole design    /    Higher is better",
        color=SLATE,
    )
    fig.text(0.035, 0.735, "A    Structural recovery", size=13, weight="bold")
    fig.text(
        0.536,
        0.735,
        "B    Instructions on the same Joint drawings",
        size=13,
        weight="bold",
    )
    fig.text(
        0.035,
        0.665,
        "Panel graph → cyclic order and gaps → exact subdivision",
        size=9.3,
        color=SLATE,
    )
    fig.text(
        0.536,
        0.665,
        "All roles and donor sides → also correct amounts",
        size=9.3,
        color=SLATE,
    )
    ax = fig.add_axes([0.172, 0.218, 0.29, 0.384])
    bx = fig.add_axes([0.671, 0.218, 0.293, 0.384])
    left = counts(
        "structure",
        ["fixed", "aligned_program", "joint"],
        ["incidence", "collapsed", "exact"],
    )
    right = counts(
        "claims",
        ["lookup", "anonymous", "bundle", "predicted"],
        ["full_side", "full_rule"],
    )
    for a, values, labels, colors, limit, step in (
        (ax, left, ["Fixed", "Aligned program", "Joint"], [SLATE, RUST, TEAL], 270, 60),
        (
            bx,
            right,
            ["Gather-only", "Anonymous", "Bundle", "Predicted"],
            [SLATE, TEAL],
            120,
            25,
        ),
    ):
        a.set_xlim(0, limit)
        a.set_ylim(-0.53, len(labels) - 0.47)
        a.set_xticks(range(0, limit, step))
        a.set_yticks(range(len(labels)), labels[::-1])
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=6, colors=SLATE, labelsize=9)
        a.grid(axis="x", color=LIGHT, lw=0.8)
        for i, seq in enumerate(reversed(values)):
            a.plot([seq[-1], seq[0]], [i, i], color=LIGHT, lw=4, zorder=2)
            for j, (x, color) in enumerate(zip(seq, colors, strict=True)):
                a.scatter(
                    [x], [i], s=48, color=color, zorder=3, edgecolors="white", lw=0.65
                )
                a.annotate(
                    str(x),
                    (x, i),
                    xytext=(0, -15 if j == 1 and len(seq) == 3 else 8),
                    textcoords="offset points",
                    ha="center",
                    color=color,
                    size=9,
                    weight="bold",
                )
    fig.text(
        0.035,
        0.054,
        "Joint recovers 28 more exact topologies than Fixed.\nThe aligned control has a different architecture.",
        size=9.2,
        color=SLATE,
    )
    fig.text(
        0.536,
        0.054,
        "Predicted gains 15 designs over Anonymous on roles and sides.\nAdding the 3 mm amount check leaves a difference of −1.",
        size=9.2,
        color=SLATE,
    )
    return fig


if __name__ == "__main__":
    f = figure()
    dest = ROOT / "paper/boundary_bundles.svg"
    f.savefig(dest, metadata={"Date": None})
    data = dest.read_text(encoding="utf8")
    dest.write_bytes(
        ("\n".join(x.rstrip() for x in data.splitlines()) + "\n").encode("utf8")
    )
    plt.close(f)
