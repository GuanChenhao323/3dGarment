"""Render the signed matched-stitch differences directly from the audit table."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "paper" / "crossed_gains.svg"
INK = "#162e42"
NOTE = "#465d70"
POS = "#006c68"
NEG = "#99440a"
PART = "#516984"


def plot():
    with (ROOT / "reports/cross_opportunity_counts.csv").open(encoding="ascii") as f:
        z = {
            (r["layout"], r["map"], r["kind"]): int(r["gain"]) - int(r["loss"])
            for r in csv.DictReader(f)
            if r["group"] == "all"
        }
    arms = ("height", "marginal")
    kinds = ("seam_equal", "ease", "floor", "variable")
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 390" width="1000" height="390" role="img" aria-labelledby="title desc">',
        '<title id="title">Where does the image reader improve on lookup?</title>',
        '<desc id="desc">Most net gains occur on designs with partial matches. Among complete matches, both layouts gain on ease and lose on equal-length requests.</desc>',
        '<rect width="1000" height="390" fill="white"/><g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, text, color=INK, size=16, bold=False, align="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{align}" font-weight="{700 if bold else 400}" font-size="{size}">{text}</text>'
        )

    def bar(x, y, w, h, color):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    label(20, 31, "Where does the image reader improve on lookup?", size=24, bold=True)
    label(
        20,
        58,
        "Net change in correct stitch instructions across the same 500 images, under the initial geometric assignment.",
        NOTE,
    )
    bar(20, 78, 960, 1, "#cbd6dc")
    label(20, 110, "A    By completeness of the match", size=19, bold=True)
    label(540, 110, "B    Within complete matches", size=19, bold=True)
    bar(515, 98, 1, 235, "#cbd6dc")
    for j, (title, color) in enumerate((("Partial", PART), ("Complete", POS))):
        x = 130 + 119 * j
        bar(x, 136, 14, 14, color)
        label(x + 21, 149, title, NOTE, 15)
    for j, arm in enumerate(arms):
        y = 192 + 78 * j
        label(20, y + 6, arm.title(), bold=True)
        x = 130
        total = 0
        for tag, color in (("partial", PART), ("complete", POS)):
            v = sum(z[arm, tag, k] for k in kinds)
            width = v * 1.55
            bar(x, y - 17, width, 34, color)
            label(x + width / 2, y + 6, f"{v:+d}", "white", 16, True, "middle")
            x += width
            total += v
        label(x + 10, y + 6, f"{total:+d}", bold=True)
        center = 744 + j * 156
        label(center + 12, 149, arm.title(), NOTE, 15, True, "middle")
        bar(center, 160, 1, 152, "#b1c1cc")
        for i, (k, name) in enumerate(
            zip(
                kinds,
                ("Equal length", "Ease", "Gather 1.10", "Gather > 1.10"),
                strict=True,
            )
        ):
            yy = 180 + 38 * i
            if not j:
                label(540, yy + 5, name, size=15)
            v = z[arm, "complete", k]
            color = POS if v > 0 else NEG if v < 0 else NOTE
            dx = v * 1.28
            bar(min(center, center + dx), yy - 8, abs(dx), 16, color)
            label(
                center + dx + (6 if v >= 0 else -6),
                yy + 5,
                f"{v:+d}" if v else "0",
                color,
                15,
                True,
                "start" if v >= 0 else "end",
            )
    bar(20, 340, 960, 1, "#cbd6dc")
    label(
        20,
        369,
        "A complete match pairs every generated stitch with one reference stitch and covers every reference stitch.",
        NOTE,
        15,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    TARGET.write_text(plot(), encoding="utf8", newline="\n")
