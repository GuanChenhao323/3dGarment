"""Display fixed-contour limitations at two different units of analysis."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    def unseen(t):
        return [
            r for r in rows(t) if r["support"] == "unseen" and r["method"] == "separate"
        ]

    stages = unseen("edge_capacity")
    local = next(r for r in unseen("edge_availability") if r["kind"] == "all")
    count = {r["stage"]: int(r["n"]) for r in stages}
    changes = [r for r in stages if r["stage"].startswith("change_")]
    assert sum(int(r["within"]) for r in changes) == 0
    designs = [
        ("Generation failed", count["rejected"], SLATE),
        ("Too few panels", count["short_panels"], RUST),
        ("Too few edges", count["short_edges"], RUST),
        ("Panel mapping", count["panel_assignment"], SLATE),
        ("Edge mapping", count["edge_assignment"], SLATE),
        ("Rewire, over 10 mm", sum(int(r["n"]) for r in changes), RUST),
        ("Already paired", count["complete"], TEAL),
    ]
    seams = [
        (t, int(local[k]), c)
        for t, k, c in [
            ("No panel match", "panel", SLATE),
            ("No edge match", "edge", SLATE),
            ("Unused endpoint", "inactive", SLATE),
            ("Wrong partner", "partner", RUST),
            ("Correct pair", "matched", TEAL),
        ]
    ]
    plt.rcParams.update(
        {
            "svg.hashsalt": "edge-capacity",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.65))
    fig.subplots_adjust(left=0.174, right=0.947, top=0.68, bottom=0.208, wspace=0.76)
    fig.text(
        0.025,
        0.905,
        "Where does a change of seam partners help?",
        size=17,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.026,
        0.84,
        "Unseen targets with Separate closure. The first obstacle per design and the state of each reference seam use different denominators.",
        color=SLATE,
        size=10.6,
    )
    for ax, items, title, n, lim in zip(
        axes,
        [designs, seams],
        ["111 designs", "4,173 seams in 100 drawings"],
        [111, 4173],
        [45, 2450],
        strict=True,
    ):
        assert sum(x for _, x, _ in items) == n
        ax.set_title(title, loc="left", weight="bold", size=12, color=INK, pad=11)
        ax.set_xlim(0, lim)
        ax.set_ylim(len(items) - 0.5, -0.5)
        ax.axis("off")
        for i, (label, x, color) in enumerate(items):
            ax.barh(i, lim, color=LIGHT, height=0.49)
            ax.barh(i, x, color=color, height=0.49)
            ax.text(
                -lim * 0.035, i, label, ha="right", va="center", size=10.5, color=INK
            )
            ax.text(
                lim * 1.026,
                i,
                f"{x:,}",
                ha="left",
                va="center",
                size=10.5,
                weight="bold",
                color=color,
            )
    fig.text(
        0.026,
        0.092,
        "Both endpoints were in use for 1,008 mispaired seams. Seven more designs could cover all seams on their original mapping.",
        color=INK,
        size=10.5,
    )
    fig.text(
        0.026,
        0.044,
        "All seven exceeded the 10 mm vertex budget with reference connections and rules under the fixed-contour solver.",
        color=SLATE,
        size=10.5,
    )
    return fig


if __name__ == "__main__":
    fig = figure()
    f = ROOT / "paper/edge_capacity.svg"
    fig.savefig(f, metadata={"Date": None})
    f.write_bytes(
        (
            "\n".join(s.rstrip() for s in f.read_text("utf8").splitlines()) + "\n"
        ).encode()
    )
    plt.close(fig)
