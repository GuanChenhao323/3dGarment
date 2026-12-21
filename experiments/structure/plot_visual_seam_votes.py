"""Visualize S42 on identical starting drawings with paired uncertainty."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    scores = {r["method"]: r for r in read("visual_votes") if r["support"] == "all"}
    pairs = {
        r["control"]: r
        for r in read("visual_vote_pairs")
        if r["support"] == "all" and r["metric"] == "joint"
    }
    rows = [
        ("mode", "Mode", SLATE),
        ("program", "Program", BLUE),
        ("frequency", "Frequency", SLATE),
        ("shift", "Shift", SLATE),
        ("exact", "Exact", SLATE),
        ("pooled", "Pooled", TEAL),
    ]
    delta = int(pairs["program"]["delta_ppm"]) / 1e4
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="964" height="616" viewBox="0 0 964 616" role="img" aria-labelledby="title desc">',
        '<title id="title">Selecting and executing seam commands on 500 development images</title>',
        f'<desc id="desc">Joint verification requires independent geometry, command recovery, and satisfaction of the emitted list. Pooled passed {scores["pooled"]["joint"]} designs and Program passed {scores["program"]["joint"]}, a difference of {delta:+.1f} percentage points.</desc>',
        '<rect width="964" height="616" fill="#fff"/>',
    ]

    def label(x, y, t, size=16, c=INK, w=400):
        out.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{c}" font-weight="{w}">{escape(str(t))}</text>'
        )

    def bar(x, y, n, color):
        for h, col in ((1, "#e9eef1"), (int(n) / 180, color)):
            out.append(
                f'<rect x="{x}" y="{y - 12}" width="{h * 129:.2f}" height="13" fill="{col}"/>'
            )
        label(x + 137, y, n, 16, color, 700)

    label(23, 39, "Choosing and executing seam instructions", 25, INK, 700)
    label(
        23,
        73,
        "A    Designs passing each check on the same 500 generated drawings",
        18,
        INK,
        700,
    )
    labels = [
        (159, "T2", "t2"),
        (355, "Verified geometry", "verified"),
        (550, "Correct commands", "full_rule"),
        (748, "Joint success", "joint"),
    ]
    for x, t, _ in labels:
        label(x, 114, t, 16, INK, 700)
    for i, (m, t, c) in enumerate(rows):
        y = 146 + i * 30
        label(23, y, t, 16, c, 700)
        for x, _, k in labels:
            bar(x, y, scores[m][k], c)
    label(
        23,
        329,
        "Each full bar represents 180 designs. Joint success also requires satisfying the commands on the solved drawing.",
        15,
        SLATE,
    )
    out.append('<path d="M23 353H941" stroke="#b8c8d2"/>')
    label(
        23,
        387,
        "B    Change in joint success for Pooled versus each control",
        18,
        INK,
        700,
    )
    label(
        23,
        416,
        "Percentage points with 95% paired intervals from resampling contour groups",
        15,
        SLATE,
    )
    extent = max(
        1,
        max(
            abs(int(pairs[k][q])) / 1e4
            for k, _, _ in rows[:-1]
            for q in ("lo_ppm", "hi_ppm")
        ),
    )

    def axis(v):
        return 434 + round(245 * v / extent, 1)

    out.append('<path d="M434 432V592" stroke="#bdc7d4" stroke-dasharray="4 3"/>')
    for i, (k, t, _) in enumerate(rows[:-1]):
        r = pairs[k]
        y = 452 + i * 33
        a, d, b = [int(r[f]) / 1e4 for f in ("lo_ppm", "delta_ppm", "hi_ppm")]
        c = RUST if b < 0 else TEAL if a > 0 else SLATE
        label(23, y, t, 16, INK, 700)
        out.append(
            f'<path d="M{axis(a)} {y - 6}H{axis(b)}" stroke="{c}" stroke-width="3"/><circle cx="{axis(d)}" cy="{y - 6}" r="5.5" fill="{c}"/>'
        )
        label(708, y, f"{d:+.2f}   [{a:+.2f}, {b:+.2f}]", 16, c, 700)
    return "\n".join(out + ["</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "visual_seam_votes.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
