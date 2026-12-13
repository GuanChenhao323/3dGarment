"""Compare matched label controls with fixed geometry from public tables."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows

ARMS = (
    ("measured", "Measured", RUST),
    ("count", "All counts", SLATE),
    ("ease", "Ease count", "#5f4c9e"),
    ("interval", "Program", TEAL),
)


def figure():
    tab = {v["method"]: v for v in rows("interval_prevalence") if v["support"] == "all"}
    tab["ease"] = next(
        v
        for v in rows("interval_ease_count")
        if v["support"] == "all" and v["method"] == "count"
    )
    source = next(
        r
        for r in rows("closure_cross_closure")
        if r["support"] == "all" and r["method"] == "es"
    )
    plain = int(source["matched"]) - sum(
        int(tab["interval"][k])
        for k in ("n_matched_modal", "n_matched_other", "n_matched_ease")
    )
    assert plain == 7348
    for r in tab.values():
        r["plain_errors"] = plain - int(r["plain_three"])
    assert all(int(r["n"]) == 500 for r in tab.values())
    plt.rcParams.update(
        {
            "svg.hashsalt": "interval-control",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.5))
    fig.subplots_adjust(left=0.161, right=0.981, bottom=0.231, top=0.683, wspace=0.255)

    fig.text(
        0.024,
        0.91,
        "How much do the training label counts explain?",
        size=17,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.025,
        0.848,
        "Same interval loss on 500 development images. All four fits share 485 fixed drawings and 15 rejections.",
        size=11,
        color=SLATE,
    )
    for j, (key, title, cap, tick) in enumerate(
        (
            ("joint", "Joint passes / 500", 110, 25),
            ("plain_errors", "Plain errors / 7,348", 825, 200),
            ("modal_three", "1.1× hits / 119", 150, 40),
        )
    ):
        ax = axes[j]
        ax.set_ylim(-0.6, 3.6)
        ax.set_xlim(0, cap)
        ax.set_xticks(list(range(0, cap, tick)))
        ax.set_yticks([])
        ax.tick_params(length=0, labelsize=9, colors=SLATE)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LIGHT, lw=0.7)
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc="left", size=12, color=INK, weight="bold", pad=11)
        for y, (arm, label, c) in enumerate(reversed(ARMS)):
            v = int(tab[arm][key])
            ax.barh(y, v, color=c, height=0.56)
            ax.text(
                v + cap * 0.025,
                y,
                str(v),
                ha="left",
                va="center",
                weight="bold",
                color=c,
                size=10,
            )
            if j == 0:
                ax.text(
                    -cap * 0.05,
                    y,
                    label,
                    ha="right",
                    va="center",
                    color=c,
                    weight="bold",
                    size=10,
                )
    fig.text(
        0.025,
        0.107,
        "All counts uses three training totals. Ease count keeps every measured gather. Both assign labels by measured length ratio.",
        color=SLATE,
        size=9.2,
    )
    fig.text(
        0.025,
        0.052,
        "Joint requires all instructions and verified geometry. Plain errors count incorrect roles. A 1.1× hit requires the right donor and amount.",
        color=SLATE,
        size=9.2,
    )
    return fig


if __name__ == "__main__":
    fig = figure()
    f = ROOT / "paper/interval_control.svg"
    fig.savefig(f, metadata={"Date": None})
    f.write_bytes(
        (
            "\n".join(s.rstrip() for s in f.read_text("utf8").splitlines()) + "\n"
        ).encode()
    )
    plt.close(fig)
