"""Reproduce coverage losses and same-plan image comparisons from aggregate results."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "svg.hashsalt": "box-programs",
        }
    )
    data = next(r for r in rows("boxprog_support") if r["group"] == "all")
    amounts = {
        r["measure"]: r for r in rows("boxprog_amount") if r["subset"] == "common"
    }
    available = int(data["complete"]) - int(data["fallback"])
    y = [available] + [
        int(data[k])
        for k in (
            "all_independent",
            "all_union",
            "retained_union",
            "selected_union",
            "selected_common",
            "hit",
        )
    ]
    if sorted(y, reverse=True) != y or y[-1] + int(data["fallback_hit"]) != int(
        data["sum_hit"]
    ):
        raise ValueError("Invalid support")
    f = plt.figure(figsize=(12, 4.55), facecolor="white")
    f.text(
        0.03,
        0.895,
        "A   Where whole programs become unavailable",
        size=14,
        weight="bold",
    )
    f.text(0.535, 0.895, "B   What does the input image add?", size=14, weight="bold")
    f.text(
        0.03, 0.822, f"{available} complete matches with training support", color=SLATE
    )
    f.text(
        0.535,
        0.822,
        f"{amounts['amount']['n']} designs across {amounts['amount']['plans']} generated plans",
        color=SLATE,
    )
    labels = [
        "Supported designs",
        "Any record per seam",
        "One common record",
        "After top 64 cutoff",
        "Any winning record",
        "Winning intersection",
        "Final prediction",
    ]
    for i, (v, label) in enumerate(zip(y, labels, strict=True)):
        h = 0.724 - 0.088 * i
        f.text(0.03, h, label, va="center")
        f.add_artist(
            plt.Rectangle(
                (0.193, h - 0.018),
                0.218,
                0.036,
                transform=f.transFigure,
                facecolor=LIGHT,
            )
        )
        f.add_artist(
            plt.Rectangle(
                (0.193, h - 0.018),
                0.218 * v / y[0],
                0.036,
                transform=f.transFigure,
                facecolor=TEAL if i == 6 else SLATE,
            )
        )
        f.text(0.442, h, str(v), va="center", ha="right", weight="bold")
        if i:
            f.text(0.485, h, f"−{y[i - 1] - v}", va="center", ha="right", color=RUST)
    ax = f.add_axes([0.723, 0.232, 0.239, 0.54])
    ax.set(xlim=(-7, 11), ylim=(-0.55, 3.55), xticks=[-6, -3, 0, 3, 6, 9], yticks=[])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(axis="x", length=0, labelcolor=SLATE)
    ax.axvline(0, color=SLATE, lw=1)
    for j, (k, label) in enumerate(
        [
            ("roles", "Type and donor"),
            ("full", "Full instructions"),
            ("amount", "Amount given role"),
            ("other", "Other roles as negatives"),
        ]
    ):
        a = amounts[k]
        low, x, high = [float(a[p + "_ppm"]) / 10000 for p in ("low", "delta", "high")]
        ax.plot([low, high], [3 - j] * 2, lw=2, color=TEAL)
        ax.scatter([x], [3 - j], s=48, color=TEAL, edgecolor="white", zorder=4)
        ax.text(-7.8, 3 - j, label, va="center", ha="right")
        ax.text(x, 3 - j + 0.19, f"{x:+.2f}", ha="center", color=TEAL, weight="bold")
    f.text(
        0.03,
        0.059,
        "Grey bars give reference-assisted limits. Red counts show losses.",
        color=SLATE,
        size=9,
    )
    f.text(
        0.535,
        0.059,
        "AUC change in points vs. peer images, with 95% cluster intervals.",
        color=SLATE,
        size=9,
    )
    return f


if __name__ == "__main__":
    f = figure()
    dest = ROOT / "paper/program_boxes.svg"
    f.savefig(dest, metadata={"Date": None})
    dest.write_bytes(
        (
            "\n".join(x.rstrip() for x in dest.read_text(encoding="utf8").splitlines())
            + "\n"
        ).encode("utf8")
    )
    plt.close(f)
