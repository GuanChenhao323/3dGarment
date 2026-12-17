"""Plot the registered construction screen from aggregate development results."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    plt.rcParams.update(
        {
            "svg.hashsalt": "contour_covariance",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
        }
    )
    methods = {
        "no_ease": "NoEase",
        "isotropic": "Isotropic",
        "diagonal": "Diagonal",
        "prior": "Prior",
        "equal": "Equal",
        "full": "Full",
    }
    scores = {r["arm"]: r for r in rows("covariance_scores") if r["support"] == "all"}
    effects = {
        (r["vs"], r["metric"]): r
        for r in rows("covariance_effects")
        if r["support"] == "all"
    }
    fig = plt.figure(figsize=(11.7, 4.85), facecolor="white")
    fig.text(
        0.034,
        0.90,
        "How does panel deformation affect complete designs?",
        weight="bold",
        size=17,
    )
    fig.text(
        0.034,
        0.831,
        "500 development images   /   Generated stitch pairs held fixed   /   Initial drawings before final execution",
        color=SLATE,
    )
    fig.text(
        0.034, 0.73, "A    Designs passing successive checks", weight="bold", size=12
    )
    fig.text(0.533, 0.73, "B    Full minus each control", weight="bold", size=12)
    cols = [
        (0.258, "complete", "Matched"),
        (0.351, "safe", "Cut-safe"),
        (0.442, "clean", "Clean"),
    ]
    for x, _, label in cols:
        fig.text(x, 0.631, label, color=SLATE, ha="right", weight="bold")
    for i, (k, label) in enumerate(methods.items()):
        y = 0.555 - 0.074 * i
        style = {
            "color": TEAL if k == "full" else INK,
            "weight": "bold" if k == "full" else "normal",
        }
        fig.text(0.034, y, label, **style)
        for x, m, _ in cols:
            fig.text(x, y, scores[k][m], ha="right", size=11, **style)
    ax = fig.add_axes([0.625, 0.249, 0.337, 0.37])
    ax.axvline(0, color=SLATE, lw=1)
    ax.set_ylim(-0.5, 4.5)
    ax.set_yticks([4, 3, 2, 1, 0], list(methods.values())[:-1])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=SLATE)
    ax.grid(axis="x", c=LIGHT, lw=0.8)
    for i, k in enumerate(list(methods)[:-1]):
        for key, hue, offset, shape in [
            ("safe", RUST, 0.14, "o"),
            ("clean", TEAL, -0.14, "s"),
        ]:
            t = effects[k, key]
            lo, p, hi = [
                int(t[z]) / 10000 for z in ("group_lo_ppm", "delta_ppm", "group_hi_ppm")
            ]
            y = 4 - i + offset
            ax.hlines(y, lo, hi, color=hue, lw=1.6)
            ax.plot(p, y, shape, color=hue, ms=5)
    ax.margins(x=0.10)
    ax.locator_params(axis="x", nbins=6)
    fig.text(0.625, 0.645, "●  Cut-safe", color=RUST, weight="bold")
    fig.text(0.77, 0.645, "■  Clean", color=TEAL, weight="bold")
    fig.text(
        0.034,
        0.051,
        "Matched requires every stitch on both drawings. Cut-safe adds\ncut checks. Clean also requires all reference seams within 3 mm.",
        size=9,
        color=SLATE,
    )
    fig.text(
        0.533,
        0.051,
        "Differences in percentage points with 95% intervals from\n10,000 paired resamples of 325 signed contour groups.",
        size=9,
        color=SLATE,
    )
    return fig


if __name__ == "__main__":
    f = figure()
    dest = ROOT / "paper/contour_covariance.svg"
    f.savefig(dest, metadata={"Date": None})
    data = dest.read_text(encoding="utf8")
    dest.write_bytes(
        ("\n".join(x.rstrip() for x in data.splitlines()) + "\n").encode("utf8")
    )
    plt.close(f)
