"""Plot the difference between reference-assisted options and image selection."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
INK = "#17344B"
GRAY = "#465F70"
TEAL = "#007669"
RUST = "#AC4419"


def read(name):
    with (HERE.parent / "reports" / (name + ".csv")).open(encoding="ascii") as f:
        return [r for r in csv.DictReader(f) if r["group"] == "all"]


def draw():
    t = {v["policy"]: v for v in read("rank_selector")}
    caps = {v["policy"]: v for v in read("rank_donors")}
    changes = {
        v["metric"]: v
        for v in read("rank_selector_pairs")
        if v["policy"] == "common" and v["control"] == "source"
    }
    n = int(t["source"]["named"])
    bound = int(caps["all16"]["named"]) - n
    gain = int(changes["named"]["higher"])
    xml = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="434" viewBox="0 0 1080 434" role="img" aria-labelledby="title desc">',
        '<title id="title">Which boundary changes help a complete program?</title>',
        f'<desc id="desc">Of {bound} possible new numerical passes from one retrieved garment, the image score found {gain}. Fewer designs passed the full contour check.</desc>',
        '<rect width="1080" height="434" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, s, size=17, c=INK, b=False, anchor="start"):
        xml.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if b else 400}" text-anchor="{anchor}" fill="{c}">{s}</text>'
        )

    def rect(x, y, w, h, c):
        xml.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(
        20, 33, "How many available corrections did the image score find?", 24, b=True
    )
    label(
        20,
        65,
        f"Choosing a single retrieved garment with the answer could add {bound} numerical passes. Blind selection found {gain}.",
        18,
        GRAY,
    )
    for i in range(bound):
        rect(
            20 + 1040 * i / bound,
            83,
            1040 / bound - 4,
            26,
            TEAL if i < gain else "#D9E3E9",
        )
    label(
        20, 150, "What changed relative to keeping the original positions?", 21, b=True
    )
    for x, s in (
        (320, "Original"),
        (532, "Lost"),
        (740, "Gained"),
        (910, "Net"),
        (1010, "Final"),
    ):
        label(x, 188, s, 17, GRAY, True, "middle")
    rect(652, 198, 1, 167, "#94A9B2")
    for j, (metric, name) in enumerate(
        (
            ("named", "Numerical programs"),
            ("roles", "Types and donors"),
            ("complete", "All stitch pairs"),
            ("exact", "Exact contours"),
        )
    ):
        y = 221 + 43 * j
        a, b = map(int, (changes[metric]["lower"], changes[metric]["higher"]))
        x = 652 - 6 * a
        rect(x, y - 15, 6 * a, 17, RUST)
        rect(653, y - 15, 6 * b, 17, TEAL)
        label(20, y, name, 18, b=True)
        label(320, y, t["source"][metric], 18, INK, False, "middle")
        label(x - 9, y, str(a), 17, RUST, True, "end")
        label(662 + 6 * b, y, str(b), 17, TEAL, True)
        label(910, y, f"{b - a:+d}", 18, INK, True, "middle")
        label(1010, y, t["common"][metric], 18, INK, True, "middle")
    rect(20, 376, 1040, 1, "#BBCFD8")
    label(
        20,
        409,
        "500 development images. Exact contours allow panel renaming and compare every free position. Other rows use fixed names.",
        16,
        GRAY,
    )
    return "\n".join([*xml, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (HERE / "rank_selector.svg").write_text(draw(), encoding="utf8", newline="\n")
