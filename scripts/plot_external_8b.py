"""Plot transfer failure stages and two-panel prevalence using released counts only."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    data = {(r["support"], r["method"]): r for r in rows("external_8b_panel_scores")}
    plt.rcParams.update(
        {
            "svg.hashsalt": "external8",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
            "text.color": INK,
        }
    )
    f = plt.figure(figsize=(11, 4.9), facecolor="white")
    f.text(0.035, 0.898, "Where do the external drawings fail?", size=18, weight="bold")
    f.text(
        0.035,
        0.825,
        "112 front views across seven garment families   /   16 images per family   /   Both models use the same inputs",
        size=10,
        color=SLATE,
    )
    f.text(0.035, 0.708, "A    Outcomes on all 112 images", size=12, weight="bold")
    f.text(0.567, 0.708, "B    Two-panel drawings", size=12, weight="bold")
    f.text(
        0.567, 0.648, "Share of accepted outputs within each set", size=9.5, color=SLATE
    )
    for x, c, t in (
        (0.035, SLATE, "Rejected"),
        (0.153, RUST, "Too few panels"),
        (0.314, TEAL, "Correct count"),
    ):
        f.add_artist(
            plt.Rectangle((x, 0.632), 0.011, 0.024, fc=c, transform=f.transFigure)
        )
        f.text(x + 0.017, 0.633, t, size=9.5)
    for j, (arm, label) in enumerate(
        (("geometry", "Geometry"), ("program", "Program"))
    ):
        r = data["all", arm]
        assert (
            int(r["too_many"]) == 0
            and sum(int(r[k]) for k in ("rejected", "too_few", "same_count")) == 112
        )
        y = 0.43 - 0.223 * j
        f.text(0.035, y + 0.106, label, size=10, weight="bold")
        x = 0.035
        for field, c in (("rejected", SLATE), ("too_few", RUST), ("same_count", TEAL)):
            n = int(r[field])
            w = 0.455 * n / 112
            f.add_artist(plt.Rectangle((x, y), w, 0.082, fc=c, transform=f.transFigure))
            if n >= 8:
                f.text(
                    x + w / 2,
                    y + 0.041,
                    str(n),
                    color="white",
                    weight="bold",
                    ha="center",
                    va="center",
                    size=10,
                )
            else:
                f.text(
                    x + w + 0.007,
                    y + 0.041,
                    str(n),
                    color=c,
                    weight="bold",
                    va="center",
                    size=10,
                )
            x += w
        for i, (source, title) in enumerate(
            (("development", "Development"), ("all", "External"))
        ):
            row = data[source, arm]
            count, n = int(row["two"]), int(row["valid"])
            ratio = count / n
            yy = y + 0.073 - i * 0.083
            if not i:
                f.text(0.567, yy + 0.044, label, size=10, weight="bold")
            f.text(0.567, yy - 0.023, title, size=9, color=SLATE)
            for a, c in ((1, LIGHT), (ratio, INK if not i else RUST)):
                f.add_artist(
                    plt.Rectangle(
                        (0.68, yy - 0.029),
                        a * 0.16,
                        0.034,
                        fc=c,
                        transform=f.transFigure,
                    )
                )
            f.text(0.962, yy - 0.023, f"{count}/{n}  ({ratio:.1%})", ha="right", size=9)
    f.text(
        0.035,
        0.079,
        "Neither model recovered a complete stitch pairing. Every output with the correct panel count was a waistband skirt.",
        size=10,
        color=INK,
    )
    return f


if __name__ == "__main__":
    f = figure()
    dest = ROOT / "paper/external_8b.svg"
    f.savefig(dest, metadata={"Date": None})
    s = dest.read_text(encoding="utf8")
    dest.write_bytes(("\n".join(x.rstrip() for x in s.splitlines()) + "\n").encode())
    plt.close(f)
