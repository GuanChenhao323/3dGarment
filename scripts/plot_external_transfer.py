"""Compare panel counts and two overlap denominators with actual seam recovery."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    data = {
        (r["input"], r["support"]): r
        for r in rows("external_transfer")
        if r["method"] == "separate"
    }
    names = [
        ("jacket_sleeveless", "Sleeveless jacket"),
        ("skirt_waistband", "Waistband skirt"),
        ("jacket_hood_sleeveless", "Hooded sleeveless jacket"),
        ("dress", "Dress"),
        ("tee_hood", "Hooded T-shirt"),
        ("wb_jumpsuit_sleeveless", "Sleeveless jumpsuit"),
        ("jumpsuit", "Jumpsuit"),
        ("all", "All 112 designs"),
    ]
    plt.rcParams.update(
        {
            "svg.hashsalt": "external-fronts",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(12.7, 5.25), gridspec_kw={"width_ratios": [1.2, 1, 0.55]}
    )
    fig.subplots_adjust(left=0.204, right=0.965, top=0.712, bottom=0.145, wspace=0.19)
    fig.text(
        0.024,
        0.907,
        "Panel overlap falls when extra panels count",
        weight="bold",
        size=17,
        color=INK,
    )
    fig.text(
        0.025,
        0.842,
        "Separate closure on external front views. Each family contains 16 designs. Only the first chart includes both input conditions.",
        size=10.6,
        color=SLATE,
    )
    for ax, title, lim in zip(
        axes,
        ("Mean panels per design", "Panel IoU after filtering", "Seam F1"),
        (25, 80, 1),
        strict=True,
    ):
        ax.set_title(title, loc="left", pad=25, size=12, weight="bold", color=INK)
        ax.set_xlim(0, lim)
        ax.set_ylim(7.6, -0.55)
        ax.axis("off")
        ax.axhline(6.5, color=SLATE, lw=0.8)
    a, b, c = axes
    for ax, x, s, color in (
        (a, 0, "Target", INK),
        (a, 0.23, "Original", RUST),
        (a, 0.53, "Filtered", TEAL),
        (b, 0, "Target count", RUST),
        (b, 0.49, "Larger count", TEAL),
        (c, 0, "After filtering", TEAL),
    ):
        ax.text(x, 1.021, s, transform=ax.transAxes, color=color, weight="bold", size=9)
    for i, (k, title) in enumerate(names):
        x, y = [data[p, k] for p in ("original", "foreground")]
        n = int(y["n"])
        a.text(
            -0.9,
            i,
            title,
            ha="right",
            va="center",
            size=10.1,
            weight="bold" if k == "all" else "normal",
            color=INK,
        )
        for ax in axes[:2]:
            ax.axhline(i, color=LIGHT, lw=1, zorder=0)
        for val, color, offset in (
            (int(y["target_panels"]) / n, INK, 0),
            (int(x["output_panels"]) / n, RUST, -0.115),
            (int(y["output_panels"]) / n, TEAL, 0.115),
        ):
            a.scatter(val, i + offset, color=color, s=33)
            a.text(
                val + 0.65,
                i + offset,
                f"{val:g}" if not offset and k != "all" else f"{val:.1f}",
                size=9,
                va="center",
                color=color,
            )
        for key, color in (("iou_ppm", RUST), ("balanced_ppm", TEAL)):
            v = int(y[key]) / 10000
            b.scatter(v, i, color=color, s=33)
            b.text(v + 1.6, i, f"{v:.1f}%", size=9, va="center", color=color)
        c.text(
            0.01,
            i,
            f"{int(y['f1_ppm']) / 10000:.2f}%",
            va="center",
            size=10.2,
            color=INK,
        )
        c.text(0.50, i, f"{y['links']} hits", va="center", size=9.5, color=SLATE)
    fig.text(
        0.025,
        0.049,
        "Filtering removes a fitted image background. Both IoUs use the same panel matches. The larger count includes surplus output panels.",
        size=10,
        color=SLATE,
    )
    return fig


if __name__ == "__main__":
    fig = figure()
    f = ROOT / "paper/external_transfer.svg"
    fig.savefig(f, metadata={"Date": None})
    f.write_bytes(
        (
            "\n".join(s.rstrip() for s in f.read_text("utf8").splitlines()) + "\n"
        ).encode()
    )
    plt.close(fig)
