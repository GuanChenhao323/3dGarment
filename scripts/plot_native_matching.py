"""Separate structural failures per fit from optimistic recovery across the same designs."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    plt.rcParams.update(
        {
            "svg.hashsalt": "native-matching",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    f = plt.figure(figsize=(12, 5.45))
    f.text(
        0.035,
        0.91,
        "Where do the 111 unfamiliar contours fail?",
        weight="bold",
        size=17,
        color=INK,
    )
    f.text(
        0.035,
        0.84,
        "Three Typed models generated their own panel boundaries and sewing connections from the same images.",
        size=10,
        color=SLATE,
    )
    left = f.add_axes([0.08, 0.315, 0.397, 0.36])
    right = f.add_axes([0.598, 0.265, 0.347, 0.448])
    for ax in (left, right):
        ax.set_xlim(0, 111)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    f.text(
        0.035,
        0.726,
        "A    First mismatch by initialization",
        size=11,
        weight="bold",
        color=INK,
    )
    f.text(
        0.557,
        0.726,
        "B    Could a different assignment help?",
        size=11,
        weight="bold",
        color=INK,
    )
    left.set_ylim(2.55, -0.55)
    data = [
        r
        for r in rows("nativemap_first")
        if r["support"] == "unseen" and r["arm"] == "typed"
    ]
    names = ["Panel count", "Stitch count", "Partners", "Geometric match", "Complete"]
    colors = [INK, SLATE, RUST, "#d6b284", TEAL]
    for y, r in enumerate(data):
        vals = [int(r[k]) for k in ("panels", "stitches", "graph")]
        vals += [
            sum(int(r[k]) for k in ("panel", "edge", "tied", "limited")),
            int(r["complete"]),
        ]
        assert sum(vals) == 111
        pos = 0
        left.text(-2.1, y, r["seed"], ha="right", va="center", size=10, color=SLATE)
        for j, n in enumerate(vals):
            left.barh(
                y, n, left=pos, height=0.65, color=colors[j], edgecolor="white", lw=0.8
            )
            left.text(
                pos + n / 2,
                y,
                str(n),
                va="center",
                ha="center",
                size=9,
                color=INK if j == 3 else "white",
                weight="bold",
            )
            pos += n
    for j, (x, y) in enumerate(
        ((0.035, 0.247), (0.185, 0.247), (0.33, 0.247), (0.035, 0.184), (0.233, 0.184))
    ):
        f.text(x, y, "■", size=11, color=colors[j])
        f.text(x + 0.018, y + 0.001, names[j], size=9, color=INK)
    right.set_ylim(3.48, -0.65)
    (r,) = [
        v
        for v in rows("nativemap_unique")
        if v["support"] == "unseen" and v["method"] == "original_pair"
    ]
    labels = [
        "Incomplete in at least one fit",
        "Any compatible sewing graph",
        "Lengths possible with true instructions",
        "Also compatible with predicted instructions",
    ]
    for j, k in enumerate(("missing", "mapped", "rotating", "rotating_joint")):
        n = int(r[k])
        right.text(0, j - 0.12, labels[j], color=INK, va="bottom", size=9.6)
        right.barh(j + 0.16, 111, color=LIGHT, height=0.26)
        right.barh(j + 0.16, n, color=TEAL if j == 3 else SLATE, height=0.26)
        right.text(
            114, j + 0.16, str(n), weight="bold", size=10, va="center", color=INK
        )
    f.text(
        0.558,
        0.18,
        "Distinct designs across all three fits and both readers.",
        color=SLATE,
        size=9,
    )
    f.text(
        0.035,
        0.076,
        "B allows arbitrary relabeling and independent 10 mm endpoint motion. Surviving these checks does not establish that a drawing can be sewn.",
        size=9,
        color=SLATE,
    )
    return f


if __name__ == "__main__":
    f = figure()
    out = ROOT / "paper/native_matching.svg"
    f.savefig(out, metadata={"Date": None})
    out.write_bytes(
        (
            "\n".join(s.rstrip() for s in out.read_text("utf8").splitlines()) + "\n"
        ).encode()
    )
    plt.close(f)
