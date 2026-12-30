"""Display a necessary-condition bound from the published vote audit."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def counts(name, arm):
    with (HERE.parent / "reports" / f"{name}.csv").open(encoding="ascii") as f:
        (r,) = [
            r for r in csv.DictReader(f) if r["arm"] == arm and r["group"] == "novel"
        ]
    return {k: int(v) for k, v in r.items() if k not in ("group", "arm")}


def draw():
    v = counts("contact_vote_paths", "triple")
    oracle = counts("distinct_contacts", "tk")
    base = counts("contact_votes_scores", "joint")
    final = counts("contact_votes_scores", "triple")
    n = v["n"]
    a = base["incidence"]
    b = a + v["outvoted"]
    if not (
        n == 42
        and a == v["initial_correct"] == final["incidence"]
        and v["mode"] == 0
        and b + v["outside"] + v["distant"] == n
        and oracle["incidence"] > b
    ):
        raise ValueError("The proposed bound requires a fresh audit")
    ink = "#16394b"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1010" height="325" viewBox="0 0 1010 325">',
        "<title>Graph recovery when borrowing complete count triples</title>",
        '<rect width="1010" height="325" fill="white"/>',
    ]

    def label(x, y, t, size=16, bold=False, color=ink):
        out.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-weight="{700 if bold else 400}" font-size="{size}" fill="{color}">{t}</text>'
        )

    def bar(x, y, w, h, c):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(23, 34, "How many unfamiliar graphs could the neighbors recover?", 25, True)
    label(
        23,
        61,
        "A correct graph requires the panel count, stitch count and number of distinct contacting panel pairs.",
    )
    colors = ("#116c66", "#e0a439", "#c5d6df", "#809bad")
    groups = (
        (a, "Already correct"),
        (b - a, "Lost the vote"),
        (v["distant"], "Outside the 16 neighbors"),
        (v["outside"], "Absent from training"),
    )
    j = 0
    for x, (number, t), c in zip((23, 242, 431, 739), groups, colors, strict=True):
        for i in range(j, j + number):
            bar(23 + 23 * i, 85, 20, 31, c)
        j += number
        bar(x, 133, 12, 12, c)
        label(x + 19, 145, f"{number}  {t}", 16, True)
    for y, t, num, c in (
        (177, "Original and final graph matches", a, colors[0]),
        (216, "Best possible with any neighbor", b, "#b1721d"),
        (255, "Correct counts supplied", oracle["incidence"], ink),
    ):
        label(23, y + 16, t, 17, True)
        bar(336, y, 14 * n, 20, "#eaf0f3")
        bar(336, y, 14 * num, 20, c)
        label(935, y + 16, f"{num}/{n}", 17, True)
    label(
        23,
        307,
        "The middle bar is an upper bound. The last row gives the solver the correct triple for every design.",
        16,
    )
    return "\n".join(out + ["</svg>", ""])


if __name__ == "__main__":
    (HERE / "contact_vote_bound.svg").write_text(draw(), encoding="utf8", newline="\n")
