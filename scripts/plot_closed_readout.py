"""Show how closure changes the meaning of an edge-length baseline."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(suffix):
    with (ROOT / "reports" / f"paired_amount_{suffix}.csv").open(
        encoding="utf8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def figure():
    groups = {(r["support"], r["method"]): r for r in rows("groups")}
    groups.update(
        {
            (r["support"], "free_constant"): r
            for r in rows("constant")
            if r["method"] == "constant"
        }
    )
    read = {v["stage"]: v for v in rows("readback")}
    ink = "#133047"
    grey = "#455e6d"
    light = "#e0eaee"
    teal = "#007769"
    red = "#ac431b"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="366" viewBox="0 0 1080 366" role="img" aria-labelledby="title desc">',
        '<title id="title">Reading generated gathers from geometry</title>',
        '<desc id="desc">The left side compares measurements before and after rule-conditioned closure. The right side compares four instruction policies on the same free outlines by reference gather type.</desc>',
        '<g font-family="Arial,sans-serif">',
    ]

    def text(x, y, s, size=15, w=400, c=ink):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{c}">{s}</text>'
        )

    def box(x, y, width, height, color):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{color}"/>'
        )

    box(0, 0, 1080, 366, "white")
    box(518, 17, 1, 333, light)
    text(18, 34, "A   Can lengths recover the model’s request?", 19, 700)
    text(18, 63, "Match the predicted donor and ratio within 3 mm", 15, 400, grey)
    for j, (k, label, c) in enumerate(
        (
            ("free", "Before using the predicted rules", red),
            ("closed", "After using the predicted rules", teal),
        )
    ):
        y = 110 + 98 * j
        n = int(read[k]["learned_gathers"])
        count = int(read[k]["read_hit"])
        text(18, y, label, 16, 700)
        box(18, y + 13, 360, 19, light)
        box(18, y + 13, round(360 * count / n, 2), 19, c)
        text(391, y + 29, f"{100 * count / n:.1f}%", 16, 700, c)
        text(18, y + 54, f"{count:,} of {n:,} predicted gathers", 15, 400, grey)
    text(18, 319, "A full bar represents 100%. The model’s own request", 14, 400, grey)
    text(18, 339, "can differ from the reference instruction.", 14, 400, grey)
    text(539, 34, "B   Which designs pass verification?", 19, 700)
    text(
        539, 63, "Shared free outlines, before rule-conditioned closure", 15, 400, grey
    )
    for i, (x, s) in enumerate(
        (
            (539, "Reference group"),
            (736, "Equal"),
            (799, "Remeasure"),
            (909, "1.1×"),
            (985, "Predicted"),
        )
    ):
        text(x, 109, s, 14, 700, grey)
    for j, (k, title) in enumerate(
        (
            ("none", "No gathers"),
            ("modal", "Only 1.1×"),
            ("other", "Other ratios"),
            ("all", "All designs"),
        )
    ):
        y = 148 + 42 * j
        n = groups[k, "free_original"]["n"]
        if k == "all":
            box(536, y - 26, 522, 38, "#e8f4f3")
        text(539, y, f"{title}  (n = {n})", 15, 700 if k == "all" else 400)
        for x, m in (
            (747, "equal"),
            (830, "typed"),
            (916, "constant"),
            (1010, "original"),
        ):
            text(
                x,
                y,
                groups[k, "free_" + m]["verified"],
                16,
                700,
                teal if m == "original" else ink,
            )
    text(
        539,
        319,
        "Remeasure and 1.1× retain predicted types and donor sides.",
        14,
        400,
        grey,
    )
    text(
        539,
        339,
        "Counts include generation failures in the denominator.",
        14,
        400,
        grey,
    )
    return "\n".join([*parts, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/closed_readout.svg").write_bytes(figure().encode())
