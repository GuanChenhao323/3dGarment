"""Draw the seven-way ceiling and a synthetic seam-direction schematic from aggregate tables."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    plt.rcParams.update(
        {
            "svg.hashsalt": "contour_menu",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
        }
    )
    r = next(x for x in rows("contour_funnel") if x["support"] == "all")
    v = next(
        x
        for x in rows("contour_menu")
        if x["support"] == "all" and x["menu"] == "seven"
    )
    checks = next(
        x
        for x in rows("sewn_map_audit")
        if x["support"] == "all" and x["menu"] == "seven" and x["metric"] == "together"
    )
    mesh = rows("seam_mesh_change")[0]
    if (
        checks["eligible"] != v["together"]
        or checks["flip"] != mesh["n"]
        or mesh["n"] != mesh["valid"]
    ):
        raise ValueError("Different assembly subset")
    fig = plt.figure(figsize=(12, 5.3), facecolor="white")
    fig.text(
        0.035, 0.905, "How far can a change of outline go?", size=18, weight="bold"
    )
    fig.text(
        0.035,
        0.838,
        "500 development images   /   One generated sewing plan per image   /   Seven constructions before final projection",
        color=SLATE,
    )
    fig.text(0.035, 0.727, "A    Best attainable counts", weight="bold", size=12)
    labels = [
        "Input designs",
        "Correct panel graph",
        "Complete assignment",
        "Also passes cutting",
        "Also meets seam lengths",
        "Also recovers and meets rules",
    ]
    nums = [
        int(r["n"]),
        int(r["incidence"]),
        *[int(v[k]) for k in ("complete", "safe", "clean", "together")],
    ]
    ax = fig.add_axes([0.237, 0.222, 0.235, 0.453])
    ax.set_xlim(0, 590)
    ax.set_ylim(-0.5, 5.5)
    ax.axis("off")
    for i, (name, n) in enumerate(zip(labels, nums, strict=True)):
        y = 5 - i
        ax.text(-18, y, name, va="center", ha="right", size=9.5)
        ax.barh(y, n, height=0.49, color=TEAL if i == 5 else INK)
        ax.text(
            n + 13, y, str(n), weight="bold", va="center", color=TEAL if i == 5 else INK
        )
    fig.text(
        0.035,
        0.104,
        "Each row permits an oracle to select one drawing per image.",
        color=SLATE,
        size=9,
    )
    fig.text(
        0.035,
        0.061,
        "All checks on that row must hold on the same drawing.",
        color=SLATE,
        size=9,
    )
    fig.text(
        0.523,
        0.727,
        "B    Equal lengths can hide opposite pairings",
        weight="bold",
        size=12,
    )
    for x, f, title in [(0.53, False, "Same order"), (0.76, True, "Reversed order")]:
        a = fig.add_axes([x, 0.395, 0.195, 0.255])
        a.axis("off")
        a.set(xlim=(-0.65, 4.65), ylim=(-0.37, 1.45))
        a.text(2, 1.35, title, ha="center", color=SLATE, va="center", weight="bold")
        for i in range(5):
            j = 4 - i if f else i
            a.plot(
                [i, j], [0.92, 0.08], lw=1.5, color=RUST if i != j else SLATE, zorder=1
            )
        for y, prefix, col in [(0.92, "A", INK), (0.08, "B", TEAL)]:
            a.plot([0, 4], [y, y], color=col, lw=2.5)
            a.scatter(range(5), [y] * 5, s=29, color=col, zorder=3)
            a.text(-0.36, y, prefix, weight="bold", ha="center", va="center", color=col)
    fig.text(
        0.53,
        0.362,
        "Schematic with five samples on each edge. The midpoint stays paired.",
        size=9,
        color=SLATE,
    )
    fig.add_artist(
        plt.Line2D(
            [0.53, 0.955], [0.317, 0.317], transform=fig.transFigure, color=LIGHT
        )
    )
    fig.text(
        0.53,
        0.233,
        f"{mesh['changed']} of {mesh['nodes']} node pairs changed",
        size=14,
        weight="bold",
        color=RUST,
    )
    fig.text(
        0.53,
        0.156,
        f"Switching {mesh['seams']} reversal flags to the archived values changed all {mesh['ends']} endpoint",
        size=9.3,
    )
    fig.text(
        0.53,
        0.104,
        f"pairs on {mesh['n']} designs. The vertices and faces stayed identical.",
        size=9.3,
    )
    fig.text(
        0.53,
        0.052,
        "This comparison measures rest mesh constraints before draping.",
        size=9,
        color=SLATE,
    )
    return fig


if __name__ == "__main__":
    f = figure()
    dest = ROOT / "paper/contour_menu.svg"
    if dest.exists() and "How far can a change of outline go?" not in dest.read_text(
        encoding="utf8"
    ):
        raise ValueError("Unexpected existing figure")
    f.savefig(dest, metadata={"Date": None})
    txt = dest.read_text(encoding="utf8")
    dest.write_bytes(
        ("\n".join(line.rstrip() for line in txt.splitlines()) + "\n").encode("utf8")
    )
    plt.close(f)
