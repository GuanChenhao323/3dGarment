"""Show what is gained and lost by opening up the output dictionary."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    scores = {(r["support"], r["method"]): r for r in read("atomic_counts")}
    moves = {(r["support"], r["method"]): r for r in read("atomic_changes")}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1030" height="431" viewBox="0 0 1030 431" role="img" aria-labelledby="title desc">',
        '<title id="title">Effect of generating individual stitches and edges</title>',
        '<desc id="desc">Three feasible sets share the same image predictions. All bars show counts of matching designs relative to their group size. The bottom rows show incorrect panel totals for novel graphs.</desc>',
        '<rect width="1030" height="431" fill="white"/>',
    ]

    def label(x, y, v, size=16, color=INK, w=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{color}" font-weight="{w}">{escape(str(v))}</text>'
        )

    def bar(x, y, v, n, c):
        for length, fill in ((130, "#e6edef"), (130 * int(v) / int(n), c)):
            svg.append(
                f'<rect x="{x}" y="{y}" width="{length:.2f}" height="16" fill="{fill}"/>'
            )
        label(x + 138, y + 14, v, 16, c, 700)

    label(20, 34, "One model, three sets of possible sewing plans", 24, INK, 700)
    label(
        20,
        61,
        "Counts show complete matches per design. Every method receives the same image and uses the same weights.",
        16,
        SLATE,
    )
    label(252, 99, "All 500 images", 17, INK, 700)
    label(632, 99, "42 images with unfamiliar graphs", 17, INK, 700)
    svg.append('<path d="M252 108H608 M632 108H988" stroke="#bccbd0" fill="none"/>')
    label(20, 133, "Training restrictions", 15, SLATE, 700)
    cols = [
        ("all", "incidence", "Graph"),
        ("all", "full", "Full program"),
        ("novel", "incidence", "Graph"),
        ("novel", "oriented", "Signed order"),
    ]
    for j, (_, _, title) in enumerate(cols):
        label(252 + j * 190, 133, title, 16, SLATE, 700)
    rows = [
        ("Masks and bundles", "bundles", SLATE),
        ("Masks only", "masks", BLUE),
        ("Individual edges", "free", TEAL),
    ]
    for i, (title, m, color) in enumerate(rows):
        y = 148 + 34 * i
        label(20, y + 14, title)
        for j, (tag, k, _) in enumerate(cols):
            r = scores[tag, m]
            bar(252 + j * 190, y, r[k], r["n"], color)
    label(20, 275, "Count errors on the 42 unfamiliar graphs", 18, INK, 700)
    for j, title in enumerate(
        ("Too few panels", "Too many panels", "Too few seams", "Too many seams")
    ):
        label(252 + j * 190, 304, title, 15, SLATE, 700)
    for i, (title, m, color) in enumerate(rows):
        y = 319 + 34 * i
        label(20, y + 14, title)
        r = moves["novel", m]
        for j, k in enumerate(("too_few", "too_many", "under", "over")):
            bar(252 + 190 * j, y, r[k], 42, RUST if j % 2 else BLUE)
    return "\n".join(svg + ["</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "atomic_edges.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
