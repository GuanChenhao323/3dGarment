"""Render conditional coverage and ranking counts, without case data."""

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    s = {r["stratum"]: r for r in read("vecpool_support") if r["subset"] == "all"}
    v = {r["method"]: r for r in read("vecrank_summary")}
    p = {r["method"]: r for r in read("vecrank_pairs")}
    n = int(s["failures"]["n"])
    a = int(s["covered"]["n"])
    joint = int(s["covered"]["joint"])
    misses = int(s["covered"]["none"])
    assert (
        n == a + int(s["uncovered"]["n"])
        and s["uncovered"]["none"] == s["uncovered"]["n"]
    )
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="346" viewBox="0 0 980 346" role="img" aria-labelledby="title">',
        '<title id="title">Coverage and top-ten neighbor retrieval on 45 failed gather programs</title>',
        '<rect width="980" height="346" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, t, size=15, color=INK, bold=False):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{t}</text>'
        )

    def bar(x, y, w, h, col):
        out.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" fill="{col}"/>')

    label(20, 28, f"{n} programs failed only on gather amounts", 18, INK, True)
    label(20, 53, "Each cell represents one design.", 14, SLATE)
    for j in range(n):
        c = (
            TEAL
            if j < joint
            else BLUE
            if j < a - misses
            else "#99B6C9"
            if j < a
            else "#DFE6E9"
        )
        bar(20 + 26 * (j % 15), 74 + 26 * (j // 15), 23, 23, c)
    for j, (c, num, t) in enumerate(
        (
            (TEAL, joint, "Recovered by Joint"),
            (BLUE, a - misses - joint, "Recovered only by other methods"),
            ("#99B6C9", misses, "Compatible neighbor, no recovery"),
            ("#DFE6E9", n - a, "No compatible training garment"),
        )
    ):
        y = 183 + 30 * j
        bar(20, y - 13, 15, 15, c)
        label(47, y, num, 16, INK, True)
        label(82, y, t)
    bar(445, 13, 1, 284, "#D8E2E7")
    label(470, 28, "How often was a compatible garment in the top ten?", 18, INK, True)
    label(470, 53, "Same 45 designs and candidate sets throughout", 14, SLATE)
    for j, (k, t, c) in enumerate(
        (
            ("length", "Generated arcs", BLUE),
            ("joint", "Image + arcs", BLUE),
            ("wrong", "Wrong image, mean", SLATE),
            ("visual", "Correct image", TEAL),
            ("reference_worst", "Reference arcs, worst", RUST),
            ("reference_best", "Reference arcs, best", RUST),
        )
    ):
        y = 88 + 37 * j
        num = float(p["visual"]["base"]) if k == "wrong" else int(v[k]["top10"])
        label(470, y, t)
        bar(659, y - 13, 255, 15, "#F1F4F6")
        bar(659, y - 13, 8.5 * num, 15, c)
        label(927, y, f"{num:.1f}" if k == "wrong" else str(num), 15, c, True)
    label(
        20,
        329,
        "Reference arcs use target information. Ranking a compatible garment in the top ten does not guarantee recovery.",
        15,
        SLATE,
    )
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/gather_vectors.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
