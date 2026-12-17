"""Plot fixed seam measurements and fully rematched outcomes from aggregate tables."""

from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows

NAMES = {
    "uniform": "Uniform",
    "role": "Role",
    "frequency": "Frequency",
    "early": "Early",
    "no_ease": "NoEase",
    "supported": "Supported",
}
OFFSETS = {
    "early": (8, -4),
    "no_ease": (-54, 10),
    "frequency": (8, 0),
    "uniform": (8, 1),
    "role": (-33, 4),
    "supported": (-62, 9),
}


def figure():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.hashsalt": "allocation",
            "font.size": 10,
            "text.color": INK,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
        }
    )
    scores = {r["method"]: r for r in rows("supported_scores") if r["support"] == "all"}
    comp = {
        (r["control"], r["metric"]): r
        for r in rows("independent_allocation/allocation_pairs")
    }
    assert set(scores) == set(NAMES) and all(
        int(r["n"]) == 500 for r in scores.values()
    )
    fig = plt.figure(figsize=(12, 5.4), facecolor="white")
    fig.text(
        0.04,
        0.915,
        "Where should a drawing retain extra seam length?",
        weight="bold",
        size=17,
    )
    fig.text(
        0.04,
        0.855,
        "500 development images     /     Identical predicted instructions at final projection     /     Six initial allocations",
        color=SLATE,
    )
    fig.text(0.04, 0.765, "A    Fixed seam correspondences", weight="bold", size=12)
    fig.text(
        0.54, 0.765, "B    Independent matching and cutting", weight="bold", size=12
    )
    ax = fig.add_axes((0.097, 0.255, 0.356, 0.435))
    bx = fig.add_axes((0.63, 0.255, 0.325, 0.435))
    for a in (ax, bx):
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=6)
        a.set_axisbelow(True)
    ax.grid(color=LIGHT, lw=0.85)
    x = {k: int(r["excess_nm"]) / 5e8 for k, r in scores.items()}
    y = {k: int(r["bad"]) for k, r in scores.items()}
    ax.set(
        xlim=(163.7, 168.15),
        ylim=(1297, 1366),
        xticks=range(164, 169),
        yticks=range(1300, 1361, 15),
    )
    ax.set_ylabel("Seams over tolerance", color=INK, labelpad=10)
    ax.set_xlabel("Mean summed excess error per design (mm)", color=INK, labelpad=9)
    ax.plot(
        [x["supported"], x["uniform"]],
        [y["supported"], y["uniform"]],
        color=TEAL,
        lw=1.4,
        ls=":",
    )
    for k, name in NAMES.items():
        color = {"supported": TEAL, "uniform": RUST}.get(k, SLATE)
        ax.scatter(
            x[k], y[k], color=color, s=57, edgecolors="white", linewidth=1, zorder=4
        )
        ax.annotate(
            name,
            (x[k], y[k]),
            xytext=OFFSETS[k],
            textcoords="offset points",
            color=color,
            size=9,
            weight="bold" if k in ("uniform", "supported") else "normal",
        )
    controls = list(NAMES)[:-1]
    bx.axvline(0, lw=1.2, color=SLATE)
    bx.set_yticks(range(len(controls)), [NAMES[k] for k in controls])
    bx.set_ylim(4.55, -0.55)
    bx.grid(axis="x", color=LIGHT, lw=0.85)
    for j, (metric, color, mark, label) in enumerate(
        (("verified", TEAL, "o", "Verified"), ("joint", RUST, "s", "Joint success"))
    ):
        for i, k in enumerate(controls):
            r = comp[k, metric]
            mu, lo, hi = [int(r[v + "_ppm"]) / 1e4 for v in ("delta", "lo", "hi")]
            t = i + (-0.145 if not j else 0.145)
            bx.plot([lo, hi], [t, t], color=color, lw=2, solid_capstyle="round")
            bx.plot(
                mu,
                t,
                marker=mark,
                ms=6,
                markeredgecolor="white",
                markeredgewidth=0.5,
                color=color,
                label=label if i == 0 else None,
            )
    bx.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.005),
        ncol=2,
        frameon=False,
        fontsize=9,
        borderaxespad=0,
        handlelength=1,
    )
    bx.set_xlabel(
        "Supported minus each control (percentage points)", color=INK, labelpad=9
    )
    fig.text(
        0.04,
        0.065,
        "Lower is better on both axes. Uniform and Supported share\nthe same total target excess on each design.",
        size=9,
        color=SLATE,
    )
    fig.text(
        0.54,
        0.065,
        "Positive values favor Supported. Lines show 95% paired\nbootstrap intervals from 10,000 draws of designs.",
        size=9,
        color=SLATE,
    )
    return fig


if __name__ == "__main__":
    f = figure()
    dest = ROOT / "paper/allocation.svg"
    f.savefig(dest, metadata={"Date": None})
    data = dest.read_text(encoding="utf8")
    dest.write_bytes(
        ("\n".join(x.rstrip() for x in data.splitlines()) + "\n").encode("utf8")
    )
    plt.close(f)
