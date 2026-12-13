"""Count verified drawings and plot paired differences by role and amount policy."""

from plot_structural_results import INK, LIGHT, ROOT, SLATE, TEAL, plt, rows


def figure():
    score = {
        v["method"]: v for v in rows("role_amount_scores") if v["support"] == "all"
    }
    intervals = {
        (v["method"], v["control"]): v
        for v in rows("role_amount_intervals")
        if v["metric"] == "verified" and v["support"] == "all"
    }
    labels = {
        "equal": "Equality",
        "table": "Lookup",
        "learned": "Learned",
        "hybrid": "Learned role",
        "reverse": "Lookup role",
    }
    n = int(score["equal"]["n"])
    plt.rcParams.update(
        {
            "svg.hashsalt": "role-amount",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    fig = plt.figure(figsize=(12.6, 5.35))
    a = fig.add_axes((0.15, 0.27, 0.27, 0.45))
    b = fig.add_axes((0.65, 0.27, 0.245, 0.45))
    fig.text(
        0.028,
        0.901,
        "Which part of a gather instruction matters?",
        size=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.028,
        0.84,
        f"{n} development images   /   Fixed candidate selection and initial edge vectors   /   Rules applied before closure",
        size=10.3,
        color=SLATE,
    )
    for ax, title in (
        (a, "Verified garments"),
        (b, "Change in verification rate (pp)"),
    ):
        ax.set_title(title, loc="left", pad=12, weight="bold", color=INK, size=11.5)
        ax.axis("off")
        ax.set_ylim(4.5, -0.5)
    maximum = max(int(score[k]["verified"]) for k in labels) + 1
    a.set_xlim(0, maximum * 1.2)
    for i, (k, label) in enumerate(labels.items()):
        count = int(score[k]["verified"])
        color = TEAL if k == "hybrid" else SLATE if k in ("equal", "reverse") else INK
        a.barh(i, maximum, height=0.45, color=LIGHT)
        a.barh(i, count, height=0.45, color=color)
        a.text(
            -maximum * 0.045, i, label, ha="right", va="center", color=INK, size=10.5
        )
        a.text(
            maximum * 1.04,
            i,
            str(count),
            va="center",
            color=color,
            weight="bold",
            size=10.5,
        )
    pairs = [
        ("hybrid", "learned"),
        ("hybrid", "table"),
        ("reverse", "table"),
        ("learned", "table"),
        ("learned", "equal"),
    ]

    def point(k):
        return tuple(int(intervals[k][v]) / 10000 for v in ("lo_ppm", "ppm", "hi_ppm"))

    coords = list(map(point, pairs))
    left = min(0, min(x[0] for x in coords)) - 0.5
    right = max(0, max(x[2] for x in coords)) + 0.5
    b.set_xlim(left, right)
    b.axvline(0, linewidth=1.15, color=SLATE, ls=":")
    for i, ((m, k), (lo, val, hi)) in enumerate(zip(pairs, coords, strict=True)):
        color = TEAL if m == "hybrid" else SLATE
        b.text(
            left - 0.035 * (right - left),
            i,
            labels[m] + " − " + labels[k],
            ha="right",
            va="center",
            size=10,
            color=INK,
        )
        b.plot([lo, hi], [i, i], lw=2.5, color=color, marker="|", ms=8)
        b.plot([val], [i], marker="o", ms=7, color=color)
        b.text(
            right + 0.02 * (right - left),
            i,
            f"{val:+.2f}",
            va="center",
            weight="bold",
            color=color,
            size=10,
        )
    for tick in (-1, 0, 1, 2, 3, 4, 5, 6):
        if left <= tick <= right:
            b.text(tick, 4.7, str(tick), ha="center", va="top", color=SLATE, size=9)
            b.plot([tick, tick], [4.42, 4.5], color=SLATE, lw=0.9)
    fig.text(
        0.028,
        0.145,
        "Learned role and Lookup role exchange the gather ratio only where both policies choose the same donor edge.",
        size=10,
        color=INK,
    )
    fig.text(
        0.028,
        0.084,
        "Intervals show the 2.5th to 97.5th percentiles of 10,000 paired design resamples. Each failed generation counts as a failure.",
        size=9.8,
        color=SLATE,
    )
    return fig


if __name__ == "__main__":
    fig = figure()
    target = ROOT / "paper/role_amount.svg"
    fig.savefig(target, metadata={"Date": None})
    target.write_bytes(
        (
            "\n".join(s.rstrip() for s in target.read_text("utf8").splitlines()) + "\n"
        ).encode()
    )
    plt.close(fig)
