"""Show the gap between supported degree histograms and those ranked by image evidence."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
INK = "#153446"
MUTED = "#476371"
TEAL = "#006b63"
RUST = "#a34418"


def figure():
    with (HERE.parent / "reports/band_profile_scores.csv").open(encoding="ascii") as f:
        rows = {r["method"]: r for r in csv.DictReader(f) if r["group"] == "novel"}
    xml = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="480" viewBox="0 0 1100 480" role="img" aria-labelledby="title desc">',
        '<title id="title">Coverage of sewing degree histograms on unfamiliar panel graphs</title>',
        '<desc id="desc">Of 42 targets the two height bands can express 34 histograms. Eleven are among the first four proposals and four rank first. Independent panel slots cover all 42 but only five make the top four.</desc>',
        '<rect width="1100" height="480" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def text(x, y, value, c=INK, b=False, size=17, align="start"):
        xml.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{700 if b else 400}" text-anchor="{align}">{value}</text>'
        )

    def bar(x, y, w, c, h=18):
        xml.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    text(20, 34, "Which endpoint counts can the image model recover?", INK, True, 26)
    text(
        20,
        63,
        "42 unfamiliar panel multigraphs. Each target counts the sewn endpoints per panel, ignoring panel names.",
        MUTED,
    )
    for x, c, title in [
        (20, "#cbdce5", "Possible"),
        (169, TEAL, "In top four"),
        (343, RUST, "Ranked first"),
    ]:
        bar(x, 86, 16, c, 16)
        text(x + 25, 100, title, b=True, size=16)
    for x, title in zip(
        (825, 931, 1046), ("Possible", "Top four", "First"), strict=True
    ):
        text(x, 102, title, MUTED, True, 16, "middle")
    bar(20, 117, 1060, "#d4e1e6", 1)
    for i, (k, name) in enumerate(
        (
            ("intact", "Training profiles"),
            ("permuted", "Two random groups"),
            ("split", "Two height bands"),
            ("random4", "Four random groups"),
            ("four", "Four height bands"),
            ("slot", "Independent slots"),
        )
    ):
        y = 150 + i * 46
        r = rows[k]
        a, b, c = [int(r[m]) for m in ("possible", "four_hist", "one_hist")]
        if not 0 <= c <= b <= a <= 42:
            raise ValueError("Not nested")
        text(20, y + 6, name, b=k == "split")
        for n, col in ((a, "#cbdce5"), (b, TEAL), (c, RUST)):
            if n:
                bar(218, y - 10, n * 13, col, 20)
        for x, n, col in zip(
            (825, 931, 1046), (a, b, c), (INK, TEAL, RUST), strict=True
        ):
            text(x, y + 6, n, col, True, 18, "middle")
    bar(20, 411, 1060, "#d4e1e6", 1)
    text(
        20,
        440,
        "Possible counts a target if some allowed combination matches. The two ranked columns use only the image scores.",
        MUTED,
        size=16,
    )
    text(
        20,
        464,
        "Each bar is cumulative. Correct endpoint counts alone do not determine which panels are sewn together.",
        MUTED,
        size=16,
    )
    return "\n".join(xml + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    (HERE / "band_degree_profiles.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
