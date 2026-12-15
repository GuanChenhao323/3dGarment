"""Render the development comparison from aggregate tables only."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    plt.rcParams.update(
        {
            "svg.hashsalt": "paired8",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
        }
    )
    g = {
        r["method"]: r
        for r in rows("paired8_generation_scores")
        if r["support"] == "all"
    }
    proc = next(
        r for r in rows("paired8_lookup_scores") if r["method"] == "geometry_procedure"
    )
    controls = [g["geometry_raw"], g["geometry_equal"], proc]
    methods = controls + [g["program_predicted"]]
    labels = [
        "Geometry only",
        "Geometry + equality",
        "Geometry + lookup",
        "Program + solve",
    ]
    fig = plt.figure(figsize=(11, 4.45), facecolor="white")
    fig.text(
        0.036,
        0.914,
        "Do generated instructions improve whole designs?",
        weight="bold",
        size=17,
    )
    fig.text(
        0.036,
        0.845,
        "500 paired development images   /   8B models   /   Failed generations stay in the denominator",
        color=SLATE,
        size=10,
    )
    fig.text(0.036, 0.735, "A    Designs passing each check", weight="bold", size=12)
    fig.text(
        0.532, 0.735, "B    Program minus each geometry control", weight="bold", size=12
    )
    for x, k in zip((0.285, 0.361, 0.453), ("T2", "Strict", "Verified"), strict=True):
        fig.text(x, 0.626, k, ha="right", color=SLATE, weight="bold")
    for j, (r, label) in enumerate(zip(methods, labels, strict=True)):
        y = 0.522 - 0.109 * j
        tone = INK if j < 3 else TEAL
        fig.text(0.036, y, label, color=tone, weight="normal" if j < 3 else "bold")
        for x, k in zip(
            (0.285, 0.361, 0.453), ("t2", "strict", "verified"), strict=True
        ):
            fig.text(x, y, r[k], ha="right", color=tone, weight="bold", size=12)
    ax = fig.add_axes([0.664, 0.246, 0.306, 0.349])
    ax.axvline(0, c=SLATE, lw=1)
    ax.set_xlim(-3.7, 9)
    ax.set_xticks([-3, 0, 3, 6, 9])
    ax.set_ylim(-0.5, 2.5)
    ax.set_yticks([2, 1, 0], ["Only", "Equality", "Lookup"])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=SLATE)
    ax.grid(axis="x", c=LIGHT, lw=0.8)
    a = rows("paired8_generation_contrasts") + rows("paired8_lookup_pairs")
    for j, c in enumerate(controls):
        for k, col, d in (("t2", RUST, 0.125), ("verified", TEAL, -0.125)):
            r = next(
                r
                for r in a
                if r["support"] == "all"
                and r["method"] in ("program_predicted", "program_emitted")
                and r["control"] == c["method"]
                and r["metric"] == k
            )
            v, lo, hi = [int(r[f]) / 10000 for f in ("ppm", "lo_ppm", "hi_ppm")]
            ax.errorbar(
                v,
                2 - j + d,
                xerr=[[v - lo], [hi - v]],
                fmt="o",
                color=col,
                capsize=3,
                lw=1.6,
                ms=6,
                label=("T2" if k == "t2" else "Verified") if j == 0 else None,
            )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.45, 1.025),
        ncol=2,
        frameon=False,
        borderaxespad=0,
    )
    fig.text(
        0.036,
        0.065,
        "Strict requires complete pairing. Verification also checks cuts,\ndirected seam errors and correspondence after solving.",
        size=9,
        color=SLATE,
    )
    fig.text(
        0.532,
        0.065,
        "Percentage points with 95% paired bootstrap intervals.\nLookup uses drafting declarations from training only.",
        size=9,
        color=SLATE,
    )
    return fig


if __name__ == "__main__":
    f = figure()
    dest = ROOT / "paper/paired8_development.svg"
    f.savefig(dest, metadata={"Date": None})
    data = dest.read_text(encoding="utf8")
    dest.write_bytes(
        ("\n".join(x.rstrip() for x in data.splitlines()) + "\n").encode("utf8")
    )
    plt.close(f)
