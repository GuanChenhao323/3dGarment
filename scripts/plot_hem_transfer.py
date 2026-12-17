"""Compare the four selected assisted assemblies from sealed aggregate tables."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    source = rows("hem_transfer")
    methods = ["reference", "post", "separate", "edit"]
    end = {r["method"]: r for r in source if int(r["frame"]) == 239}
    controls = rows("shared_waist")
    other = {r["method"]: r for r in controls if r["arm"] == "shared"}
    if (
        len(source) != 12
        or set(end) != set(methods)
        or len(controls) != 8
        or set(other) != set(methods)
        or any(int(r["inside"]) or int(r["closed"]) != 2 for r in controls)
        or any(int(r["inside"]) for r in end.values())
    ):
        raise ValueError("Check labels against the measurements")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.hashsalt": "hem-transfer",
            "font.size": 10,
            "text.color": INK,
            "xtick.color": SLATE,
        }
    )
    fig = plt.figure(figsize=(11, 4.45), facecolor="white")
    fig.text(
        0.04,
        0.89,
        "Sharing support heights closes gaps while crossings persist",
        size=17,
        weight="bold",
    )
    fig.text(
        0.04,
        0.81,
        "One trouser design at frame 239    /    Mean avatar    /    Same reference in both rows",
        color=SLATE,
    )
    for i, k in enumerate(methods):
        r = end[k]
        if int(r["closed"]) != 2:
            raise ValueError("Leg released")
        fig.text(
            0.04,
            0.61 - 0.13 * i,
            k.capitalize(),
            va="center",
            weight="bold" if not i else "normal",
        )
    for column, (label, metric, scale) in enumerate(
        [
            ("Max. gap (mm)", "gap_um", 1000),
            ("Cloth self-crossings", "remote", 1),
            ("Cloth–body pairs", "contact", 1),
        ]
    ):
        x = 0.177 + 0.273 * column
        fig.text(x, 0.713, label, size=11, weight="bold")
        ax = fig.add_axes([x, 0.155, 0.232, 0.52])
        values = [
            int(data[k][metric]) / scale for k in methods for data in (end, other)
        ]
        for i, v in enumerate(values):
            color = RUST if i % 2 == 0 else TEAL
            y = i // 2 + (-0.19 if i % 2 == 0 else 0.19)
            ax.barh(y, max(values), color=LIGHT, height=0.30)
            ax.barh(y, v, color=color, height=0.30)
            ax.text(
                max(values) * 1.04,
                y,
                f"{v:.3f}" if not column else str(int(v)),
                va="center",
                color=color,
                size=9,
                weight="bold",
            )
        if not column:
            ax.axvline(3, color=INK, ls="--", lw=1)
        ax.set(xlim=(0, max(values) * 1.3), ylim=(3.5, -0.5))
        ax.axis("off")
    fig.text(0.04, 0.08, "Individual heights", color=RUST, weight="bold", size=9)
    fig.text(0.20, 0.08, "Shared at sewn nodes", color=TEAL, weight="bold", size=9)
    fig.text(
        0.399,
        0.08,
        "Dashed line at 3 mm. Crossings count intersecting triangle pairs.",
        size=9,
        color=SLATE,
    )
    return fig


if __name__ == "__main__":
    f = figure()
    dest = ROOT / "paper/hem_transfer.svg"
    f.savefig(dest, metadata={"Date": None})
    dest.write_bytes(
        (
            "\n".join(x.rstrip() for x in dest.read_text(encoding="utf8").splitlines())
            + "\n"
        ).encode("utf8")
    )
    plt.close(f)
