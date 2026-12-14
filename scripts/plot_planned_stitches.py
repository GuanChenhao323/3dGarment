"""Paired development changes and the action-history split, using aggregate tables."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    a, b = "program_predicted", "geometry_equal"
    totals = {(v["support"], v["method"]): v for v in rows("planned_stitch_outcomes")}
    effects = {
        (v["support"], v["metric"]): v
        for v in rows("planned_stitch_outcomes_pairs")
        if v["method"] == a and v["control"] == b
    }
    stages = [
        ("all", "t2", "T2"),
        ("all", "strict", "T2 with complete match"),
        ("all", "verified", "Verified"),
        ("all", "joint", "Verified + rule + execution"),
        ("same", "verified", "Same actions"),
        ("different", "verified", "Different actions"),
    ]
    plt.rcParams.update(
        {
            "svg.hashsalt": "planned-stitches",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    fig = plt.figure(figsize=(12, 5.6), facecolor="white")

    def label(x, y, s, c=INK, size=10, bold=False, ha="left"):
        fig.text(
            x,
            y,
            s,
            color=c,
            fontsize=size,
            fontweight="bold" if bold else "normal",
            ha=ha,
            va="center",
        )

    label(0.035, 0.925, "Where does verification improve?", size=17, bold=True)
    label(
        0.035,
        0.856,
        "388 development images   /   Program with predicted rules compared with geometry plus equality",
        SLATE,
        11,
    )
    ax = fig.add_axes([0.637, 0.245, 0.23, 0.457])
    ax.set_xlim(-4, 12)
    ax.set_ylim(-0.5, 5.5)
    ax.set_xticks([-4, 0, 4, 8, 12])
    ax.set_yticks([])
    ax.tick_params(axis="x", colors=SLATE, length=0, pad=6, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for x in (-4, 0, 4, 8, 12):
        ax.axvline(
            x, color=SLATE if x == 0 else LIGHT, lw=1.15 if x == 0 else 0.7, zorder=0
        )
    for x, s in (
        (0.035, "Outcome"),
        (0.305, "Inputs"),
        (0.394, "Passes"),
        (0.512, "Gains / losses"),
        (0.637, "Change in rate (pp)"),
        (0.885, "Estimate"),
    ):
        label(x, 0.763, s, SLATE, 10, True)
    for j, (tag, k, title) in enumerate(stages):
        v = effects[tag, k]
        t = totals[tag, b]
        u = totals[tag, a]
        color = TEAL if j in (2, 4) else INK
        y = 0.245 + (0.457 / 6) * (5.5 - j)
        label(0.035, y, title, color, 10, j == 2)
        label(0.342, y, t["n"], color, 10, False, "center")
        label(0.429, y, f"{t[k]} → {u[k]}", color, 10, True, "center")
        label(0.565, y, f"{v['higher']} / {v['lower']}", color, 10, False, "center")
        lo, mean, hi = [int(v[key]) / 10000 for key in ("lo_ppm", "ppm", "hi_ppm")]
        ax.plot([lo, hi], [5 - j] * 2, color=color, lw=2.1, solid_capstyle="round")
        ax.scatter(
            [mean], [5 - j], s=44, edgecolor="white", color=color, zorder=3, lw=0.8
        )
        label(0.89, y, f"{mean:+.2f}" if mean else "0.00", color, 10, True)
    fig.add_artist(
        plt.Line2D([0.035, 0.955], [0.245 + 2 * 0.457 / 6] * 2, color=LIGHT, lw=1)
    )
    label(
        0.035,
        0.138,
        "The last two rows partition verified outcomes by whether the two arms generated the same actions.",
        SLATE,
        9.8,
    )
    v = totals["other", a]
    t = totals["other", b]
    label(
        0.035,
        0.077,
        f"On {v['n']} designs requiring a gather other than 1.1, verified counts were {t['verified']} and {v['verified']}.",
        RUST,
        9.8,
        True,
    )
    label(0.952, 0.077, "95% paired bootstrap intervals", SLATE, 9.2, False, "right")
    return fig


if __name__ == "__main__":
    fig = figure()
    target = ROOT / "paper/planned_stitches.svg"
    fig.savefig(target, metadata={"Date": None})
    target.write_bytes(
        (
            "\n".join(s.rstrip() for s in target.read_text("utf8").splitlines()) + "\n"
        ).encode()
    )
    plt.close(fig)
