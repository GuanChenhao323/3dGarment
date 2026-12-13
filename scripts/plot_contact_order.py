"""How far can the search follow a correct structural prefix?"""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    data = {
        (r["input"], r["method"]): r
        for r in rows("contact_order_scores")
        if r["support"] == "all"
    }
    labels = [
        ("edges1", "All edges of panel 1"),
        ("panel1", "With first separator"),
        ("edges2", "All edges of panel 2"),
        ("panel2", "With second separator"),
        ("complete2", "In a completed candidate"),
        ("beam_exact", "Exact full graph"),
    ]
    plt.rcParams.update(
        {
            "svg.hashsalt": "contact-order",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.1, 4.96))
    fig.subplots_adjust(left=0.208, right=0.98, top=0.69, bottom=0.15, wspace=0.18)
    fig.text(
        0.024,
        0.895,
        "How far does the correct panel structure survive?",
        size=17,
        weight="bold",
        color=INK,
    )
    fig.text(0.025, 0.808, "Native order", size=10.5, color=TEAL, weight="bold")
    fig.text(
        0.146, 0.808, "Alternating contact first", size=10.5, color=RUST, weight="bold"
    )
    fig.text(
        0.353,
        0.808,
        "Counts out of 112 images in each column. Both models use eight search slots.",
        size=10.5,
        color=SLATE,
    )
    for ax, (arm, title) in zip(
        axes,
        (
            ("internal", "Internal"),
            ("original", "External"),
            ("foreground", "External, filtered"),
        ),
        strict=True,
    ):
        ax.set_xlim(0, 133)
        ax.set_ylim(len(labels) - 0.5, -0.55)
        ax.axis("off")
        ax.set_title(title, loc="left", weight="bold", size=12, color=INK, pad=9)
        for j, (key, label) in enumerate(labels):
            if ax == axes[0]:
                ax.text(-6, j, label, ha="right", va="center", color=INK, size=10.1)
            for i, (method, color) in enumerate((("native", TEAL), ("contact", RUST))):
                z = data[arm, method]
                assert int(z["n"]) == 112
                n = int(z[key])
                y = j + (i - 0.5) * 0.34
                ax.barh(y, 112, color=LIGHT, height=0.27)
                ax.barh(y, n, color=color, height=0.27)
                ax.text(
                    n + 2.3,
                    y,
                    str(n),
                    size=9.35,
                    color=color,
                    va="center",
                    weight="bold",
                )
    fig.text(
        0.025,
        0.052,
        "Each row requires the preceding matches. Panel order and cyclic start are free. The final row tests seam partners without flip labels.",
        color=SLATE,
        size=10,
    )
    return fig


if __name__ == "__main__":
    fig = figure()
    out = ROOT / "paper/contact_order.svg"
    fig.savefig(out, metadata={"Date": None})
    out.write_bytes(
        (
            "\n".join(s.rstrip() for s in out.read_text("utf8").splitlines()) + "\n"
        ).encode()
    )
    plt.close(fig)
