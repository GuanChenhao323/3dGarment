"""Plot design coverage and attainable request gains using only public counts."""

from matplotlib.patches import Rectangle
from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    data = {
        (r["support"], r["method"]): {
            k: int(v) for k, v in r.items() if k not in ("support", "method")
        }
        for r in rows("paired8_request_order_scores")
    }
    a = data["all", "original"]
    plt.rcParams.update(
        {
            "svg.hashsalt": "request-order",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
        }
    )
    fig = plt.figure(figsize=(11, 5.05), facecolor="white")

    def text(x, y, label, **kw):
        fig.text(x, y, label, va="center", **kw)

    def bar(x, y, w, h, c):
        fig.add_artist(
            Rectangle((x, y), w, h, transform=fig.transFigure, color=c, linewidth=0)
        )

    text(
        0.035,
        0.93,
        "Can a different instruction order recover the missing designs?",
        weight="bold",
        size=16,
    )
    text(
        0.035,
        0.862,
        "8B Program    /    500 development images    /    Initial stitch correspondence held fixed",
        color=SLATE,
    )
    counts = [
        a["full"],
        a["complete"] - a["full"],
        a["n"] - a["rejected"] - a["complete"],
        a["rejected"],
    ]
    x = 0.035
    for n, c, t in zip(
        counts,
        (TEAL, RUST, LIGHT, SLATE),
        ("white", "white", INK, "white"),
        strict=True,
    ):
        w = 0.93 * n / a["n"]
        bar(x, 0.735, w - 0.002, 0.073, c)
        text(x + w / 2, 0.771, str(n), ha="center", weight="bold", size=12, color=t)
        x += w
    for x, c, s in zip(
        (0.035, 0.266, 0.53, 0.804),
        (TEAL, RUST, SLATE, SLATE),
        (
            "All requests correct",
            "Paired, request errors",
            "Incomplete pairing",
            "Rejected",
        ),
        strict=True,
    ):
        text(x, 0.68, s, color=c, weight="bold", size=9.5)
    bar(0.035, 0.617, 0.93, 0.002, LIGHT)
    text(
        0.035,
        0.556,
        "Additional correct requests among matched stitches",
        size=12,
        weight="bold",
    )
    text(0.963, 0.556, "Shared scale   0–170 stitches", ha="right", color=SLATE, size=9)
    for x, tag, label in (
        (0.325, "complete", "Complete pairing"),
        (0.674, "incomplete", "Incomplete pairing"),
    ):
        base = data[tag, "original"]
        errors = base["matched"] - base["correct"]
        text(x, 0.477, label, weight="bold")
        text(
            x,
            0.423,
            f"{errors:,} original errors on {base['matched']:,} matches",
            color=SLATE,
            size=9,
        )
        for i, (m, title) in enumerate(
            (
                ("align", "Lookup-guided move"),
                ("best_move", "Best single move*"),
                ("any_order", "Best permutation*"),
            )
        ):
            y = 0.346 - 0.083 * i
            if tag == "complete":
                text(0.035, y, title, size=10)
            delta = data[tag, m]["correct"] - base["correct"]
            bar(x, y - 0.014, 0.223, 0.028, LIGHT)
            bar(x, y - 0.014, 0.223 * delta / 170, 0.028, TEAL if i == 0 else INK)
            text(
                x + 0.269,
                y,
                f"+{delta}",
                ha="right",
                weight="bold",
                color=TEAL if i == 0 else INK,
                size=11,
            )
    text(
        0.035,
        0.073,
        "* Uses reference answers. All four orders recover every request on the same 67 designs.",
        size=10,
        color=SLATE,
    )
    return fig


if __name__ == "__main__":
    f = figure()
    dest = ROOT / "paper/paired8_request_order.svg"
    f.savefig(dest, metadata={"Date": None})
    data = dest.read_text(encoding="utf8")
    dest.write_bytes(
        ("\n".join(x.rstrip() for x in data.splitlines()) + "\n").encode("utf8")
    )
    plt.close(f)
