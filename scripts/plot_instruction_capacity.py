"""A synthetic overlap example and verified, aggregate whole-design limits."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    table = {r["method"]: r for r in rows("whole_instruction_capacity")}
    n = int(table["address"]["n"])
    steps = [
        ("address", "Local address"),
        ("topology", "Full topology"),
        ("roles", "+ roles and sides"),
        ("give_ease", "+ ease limits"),
        ("give_gather", "+ gather ratios"),
    ]
    plt.rcParams.update(
        {
            "svg.hashsalt": "whole-instructions",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    fig = plt.figure(figsize=(13, 5.6), facecolor="white")

    def label(x, y, s, c=INK, size=10, bold=False, ha="left"):
        fig.text(
            x,
            y,
            s,
            color=c,
            fontsize=size,
            fontweight="bold" if bold else "normal",
            ha=ha,
            va="center",
        )

    label(
        0.03,
        0.92,
        "When does a shared stitch specification lose information?",
        size=17,
        bold=True,
    )
    label(0.03, 0.835, "A    One address, three designs", size=12, bold=True)
    label(
        0.495,
        0.835,
        "B    Best attainable recovery of every instruction",
        size=12,
        bold=True,
    )
    label(0.03, 0.769, "Illustration    /    150 mm receiver, 3 mm tolerance", SLATE)
    label(0.495, 0.769, f"{n} reference patterns    /    One answer per key", SLATE)
    ax = fig.add_axes([0.113, 0.318, 0.322, 0.362])
    ax.set_xlim(1.21, 1.37)
    ax.set_ylim(-0.5, 2.5)
    ax.set_yticks([])
    ax.set_xticks([1.22, 1.26, 1.30, 1.34])
    ax.set_xlabel("Predicted gather ratio", color=SLATE, labelpad=6)
    ax.tick_params(axis="x", colors=SLATE, labelsize=9)
    ax.spines[:].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(LIGHT)
    ax.grid(axis="x", color=LIGHT, lw=0.8)
    for j, (name, t) in enumerate(zip("ABC", [1.25, 1.29, 1.33], strict=True)):
        y = 2 - j
        x = t * 3 / 150
        c = TEAL if j < 2 else RUST
        ax.plot([t - x, t + x], [y, y], lw=6, solid_capstyle="butt", color=c)
        ax.plot([t], [y], "o", color="white", markeredgecolor=c, ms=5)
        ax.text(
            1.206, y, f"{name}    {t}", ha="right", va="center", color=INK, fontsize=10
        )
    ax.axvline(1.27, color=INK, lw=1.2, ls="--")
    label(
        0.03, 0.12, "1.27 fits A and B. No ratio fits both A and C.", size=10, bold=True
    )
    label(
        0.03, 0.066, "Lines show allowed ratios. Circles mark target ratios.", SLATE, 9
    )
    ax = fig.add_axes([0.67, 0.231, 0.19, 0.43])
    ax.set_xlim(0, n)
    ax.set_ylim(-0.5, 4.5)
    ax.axis("off")
    label(0.495, 0.706, "Information", SLATE, 9, True)
    label(0.893, 0.706, "Correct", TEAL, 9, True, "center")
    label(0.958, 0.706, "Missed", RUST, 9, True, "center")
    for i, (k, title) in enumerate(steps):
        count = int(table[k]["maximum"])
        loss = int(table[k]["unavoidable"])
        assert count + loss == n
        ax.barh(4 - i, n, color=LIGHT, height=0.53)
        ax.barh(4 - i, count, color=TEAL, height=0.53)
        ax.barh(4 - i, loss, left=count, color=RUST, height=0.53)
        y = 0.231 + (4.5 - i) * 0.43 / 5
        label(0.495, y, title)
        label(0.893, y, str(count), TEAL, 10, True, "center")
        label(0.958, y, str(loss), RUST, 10, True, "center")
    label(
        0.495,
        0.148,
        "The last two rows each start from known roles and sides.",
        size=10,
        bold=True,
    )
    label(
        0.495,
        0.089,
        "These limits use all reference answers and exclude image and length cues.",
        SLATE,
        9,
    )
    return fig


if __name__ == "__main__":
    fig = figure()
    out = ROOT / "paper/instruction_capacity.svg"
    fig.savefig(out, metadata={"Date": None})
    out.write_bytes(
        (
            "\n".join(s.rstrip() for s in out.read_text("utf8").splitlines()) + "\n"
        ).encode()
    )
    plt.close(fig)
