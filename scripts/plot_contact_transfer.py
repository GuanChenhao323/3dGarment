"""A local transfer control and an independent garment-level check."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    shifted = {
        r["support"]: r
        for r in rows("contact_continuation_shifts")
        if r["method"] == "image" and r["rotation"] == "all"
    }
    proposal = {
        r["input"]: r
        for r in rows("contact_proposals")
        if r["method"] == "image" and r["support"] == "all" and int(r["budget"]) == 8
    }
    result = {
        (r["method"], r["rule"]): int(r["verified"]) for r in rows("contact_geometry")
    }
    plt.rcParams.update(
        {
            "svg.hashsalt": "contact-transfer",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 4.85))
    fig.subplots_adjust(left=0.14, right=0.97, wspace=0.65, bottom=0.22, top=0.645)
    fig.text(
        0.025,
        0.89,
        "What transfers from a predicted contact?",
        size=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.025,
        0.818,
        "The left panel tests sensitivity to the input image. The right panel checks the finished 2D drawings against reference rules.",
        size=10.6,
        color=SLATE,
    )
    for ax, title, lim in (
        (a, "Contact types recovered (%)", 56),
        (b, "Verified internal designs out of 112", 29),
    ):
        ax.axis("off")
        ax.set_title(title, loc="left", size=12, weight="bold", color=INK, pad=25)
        ax.set_ylim(2.55, -0.5)
        ax.set_xlim(0, lim)
    for ax, x, s, c in (
        (a, 0, "Paired", TEAL),
        (a, 0.35, "Range over 111 shifts", RUST),
        (b, 0, "Equality", SLATE),
        (b, 0.44, "Predicted rules", TEAL),
    ):
        ax.text(x, 1.02, s, color=c, size=9.65, weight="bold", transform=ax.transAxes)
    for i, (k, s) in enumerate(
        (
            ("internal", "Internal"),
            ("original", "External"),
            ("foreground", "External, filtered"),
        )
    ):
        v = shifted[k]
        total = int(proposal[k]["types"])
        low, high, point = [100 * int(v[t]) / total for t in ("lo", "hi", "actual")]
        a.text(-1.7, i, s, va="center", ha="right", color=INK, size=10)
        a.barh(i - 0.15, 50, height=0.215, color=LIGHT)
        a.barh(i - 0.15, point, height=0.215, color=TEAL)
        a.text(
            point + 1,
            i - 0.15,
            f"{point:.1f}%",
            va="center",
            color=TEAL,
            size=9.6,
            weight="bold",
        )
        a.plot([low, high], [i + 0.17, i + 0.17], color=RUST, lw=3, marker="|", ms=9)
        a.text(
            high + 1.1,
            i + 0.17,
            f"{low:.1f}–{high:.1f}%" if low != high else f"{low:.1f}%",
            color=RUST,
            va="center",
            size=9.5,
        )
    for i, (k, s) in enumerate(
        (
            ("beam", "Global beam"),
            ("nearest", "Nearest starts"),
            ("image", "Image starts"),
        )
    ):
        b.text(-0.95, i, s, va="center", ha="right", color=INK, size=10)
        for j, (tag, col) in enumerate((("post", SLATE), ("fixed", TEAL))):
            y = i - 0.15 + j * 0.30
            count = result[k, tag]
            b.barh(y, 25, color=LIGHT, height=0.22)
            b.barh(y, count, color=col, height=0.22)
            b.text(
                count + 0.5,
                y,
                str(count),
                va="center",
                color=col,
                weight="bold",
                size=10,
            )
    fig.text(
        0.025,
        0.123,
        "Top eight types per design. Denominators are 1,271 internal and 768 external design–type occurrences. The two external rows use the same designs.",
        size=9.7,
        color=SLATE,
    )
    fig.text(
        0.025,
        0.067,
        "Each projection comparison starts from identical coordinates. Across the three search strategies, only five distinct designs gain verification.",
        size=9.7,
        color=SLATE,
    )
    return fig


if __name__ == "__main__":
    fig = figure()
    target = ROOT / "paper/contact_transfer.svg"
    fig.savefig(target, metadata={"Date": None})
    target.write_bytes(
        (
            "\n".join(s.rstrip() for s in target.read_text("utf8").splitlines()) + "\n"
        ).encode()
    )
    plt.close(fig)
