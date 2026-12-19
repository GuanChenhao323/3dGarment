"""Compare raw incidence recovery and geometric correspondence across the three fits."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    plt.rcParams.update(
        {
            "svg.hashsalt": "typedgap",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    records = [v for v in rows("typedgap_scores") if v["stratum"] == "all"]
    f = plt.figure(figsize=(12, 3.6))
    ax = f.add_axes([0.164, 0.22, 0.52, 0.58])
    x = f.add_axes([0.756, 0.22, 0.209, 0.58])
    f.text(
        0.018,
        0.889,
        "A    Where does the drawing first lose correspondence?",
        weight="bold",
        color=INK,
        size=12,
    )
    f.text(
        0.708, 0.889, "B    Can an exchange help?", weight="bold", color=INK, size=12
    )
    colors = (RUST, "#DA9452", SLATE, TEAL)
    for i, (tag, name) in enumerate(
        zip(
            ("all", "unseen", "novel"),
            ("All 500", "Unseen contour (111)", "New graph (42)"),
            strict=True,
        )
    ):
        g = [v for v in records if v["support"] == tag]

        def count(key, g=g):
            return sum(int(v[key]) for v in g)

        n = count("n")
        missing = count("incidence") - count("complete")
        ax.text(-0.025, i, name, va="center", ha="right", size=10, color=INK)
        left = 0
        for j, v in enumerate(
            (
                n - count("both"),
                count("both") - count("incidence"),
                missing,
                count("complete"),
            )
        ):
            ax.barh(i, v / n, left=left, height=0.58, color=colors[j])
            if v / n > 0.084:
                ax.text(
                    left + 0.5 * v / n,
                    i,
                    f"{100 * v / n:.1f}%",
                    va="center",
                    ha="center",
                    color="white",
                    weight="bold",
                    size=10,
                )
            left += v / n
        x.barh(i, 1, height=0.58, color=LIGHT)
        x.barh(i, count("exchange") / missing, height=0.58, color=INK)
        x.text(
            0.97,
            i,
            f"{count('exchange')} / {missing}",
            ha="right",
            va="center",
            size=10,
            color=INK,
            weight="bold",
        )
    for a in (ax, x):
        a.set(xlim=(0, 1), ylim=(2.5, -0.5))
        a.axis("off")
    for c, t, p in zip(
        colors,
        ("Wrong totals", "Wrong links", "Geometric mismatch", "Complete"),
        (0.018, 0.161, 0.299, 0.497),
        strict=True,
    ):
        f.text(p, 0.098, "■", color=c, size=12)
        f.text(p + 0.019, 0.10, t, size=9, color=INK)
    f.text(0.707, 0.10, "Upper bound among geometric mismatches", color=SLATE, size=9)
    return f


if __name__ == "__main__":
    f = figure()
    path = ROOT / "paper/typed_gap.svg"
    f.savefig(path, metadata={"Date": None})
    path.write_bytes(
        (
            "\n".join(s.rstrip() for s in path.read_text("utf8").splitlines()) + "\n"
        ).encode()
    )
    plt.close(f)
