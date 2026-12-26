"""Show numerical decision bias and the measured trade on matched addresses."""

import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INK = "#162e42"
GRAY = "#495d6c"
TEAL = "#006c68"
RUST = "#a04113"


def plot():
    with (ROOT / "reports/bundle_choice_types.csv").open(encoding="ascii") as f:
        d = {
            (r["reference"], r["arm"]): r
            for r in csv.DictReader(f)
            if r["group"] == "all"
        }
    labels = {
        "seam_equal": "Equal length",
        "ease": "Ease",
        "minimum": "Gather at 1.1",
        "larger": "Gather above 1.1",
    }

    def diff(k, m):
        return int(d[k, "joint"][m]) - int(d[k, "height"][m])

    assert sum(diff(k, "kind") for k in labels) == -152
    assert sum(diff(k, "three") for k in labels) == 66
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="398" viewBox="0 0 1000 398" role="img" aria-labelledby="title desc">',
        '<title id="title">A numerical tolerance can favor the wrong sewing operation</title>',
        '<desc id="desc">Illustration at left. Equality has probability 0.4. Two disjoint gather intervals each have probability 0.3. At right, observed differences in correct counts on 10,159 matched stitches. The 66 additional hits all come from equal-length seams in net terms.</desc>',
        '<rect width="1000" height="398" fill="white"/><g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, s, size=15, col=INK, bold=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}">{escape(s)}</text>'
        )

    def box(x, y, w, h, c):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(20, 32, "A tight numerical test can favor equality", 24, INK, 700)
    box(20, 49, 960, 1, "#cad5dc")
    box(451, 66, 1, 302, "#cad5dc")
    label(20, 84, "A   One uncertain seam", 19, INK, 700)
    label(20, 109, "Illustration with a 180 mm receiver", 15, GRAY)
    label(20, 148, "Request", 14, GRAY, 600)
    label(172, 148, "Probability", 14, GRAY, 600)
    for i, (s, v, c) in enumerate(
        (
            ("Equal length", 0.4, TEAL),
            ("Gather ×1.20", 0.3, RUST),
            ("Gather ×1.40", 0.3, RUST),
        )
    ):
        y = 180 + 42 * i
        label(20, y, s, 16)
        box(172, y - 14, int(v * 470), 16, c)
        label(183 + int(v * 470), y, f"{v:.0%}", 16, c, 700)
    label(20, 310, "Gather is more likely overall (60%).", 16, INK, 600)
    label(20, 336, "One ratio can satisfy only one of its two targets.", 15, GRAY)
    label(20, 360, "Equality wins the 3 mm decision, 40% to 30%.", 15, GRAY)
    label(475, 84, "B   Changes on 10,159 matched stitches", 19, INK, 700)
    label(475, 109, "Observed counts, Joint minus Height on 500 images", 15, GRAY)
    for x, c, s in (
        (477, RUST, "Correct operation"),
        (710, TEAL, "Correct within 3 mm"),
    ):
        box(x, 137, 14, 11, c)
        label(x + 22, 148, s, 14, GRAY, 600)
    origin = 862
    box(origin, 159, 1, 190, "#99a9b3")
    for i, (k, s) in enumerate(labels.items()):
        y = 181 + 47 * i
        label(475, y + 5, s, 15)
        for m, b, c in (("kind", -9, RUST), ("three", 9, TEAL)):
            n = diff(k, m)
            assert -225 <= n <= 70
            if n:
                box(origin + min(n, 0) * 0.81, y + b - 6, abs(n) * 0.81, 12, c)
            txt = f"{n:+d}".replace("-", "−") if n else "0"
            label(
                round(origin + 0.81 * n) + (6 if n >= 0 else -6),
                y + b + 5,
                txt,
                14,
                c,
                600,
                "start" if n >= 0 else "end",
            )
    label(475, 378, "Net change", 15, INK, 600)
    label(620, 378, "−152 correct operations", 15, RUST, 600)
    label(818, 378, "+66 within 3 mm", 15, TEAL, 600)
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (ROOT / "paper/bundle_choice.svg").write_text(
        plot(), encoding="utf-8", newline="\n"
    )
