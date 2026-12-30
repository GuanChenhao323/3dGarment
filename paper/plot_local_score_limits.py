"""Show why beating the first layout is only a necessary condition."""

import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


def records(name):
    with (HERE.parent / "reports" / (name + ".csv")).open(encoding="ascii") as f:
        return [
            {k: int(v) if v.isdigit() else v for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def draw():
    (base,) = [
        r
        for r in records("neighbor_closure")
        if r["group"] == "novel" and r["stage"] == "incidence" and r["arm"] == "near"
    ]
    scores = {
        r["arm"]: r["incidence"]
        for r in records("option_lift_scores")
        if r["group"] == "novel"
    }
    rows = [
        r
        for r in records("all_layout_rivals")
        if r["group"] == "miss" and r["stage"] == "incidence"
    ]
    if not (
        base["joint"] == scores["joint"] == 8
        and base["found"] == 21
        and base["n"] == 42
        and [r["units"] for r in rows] == [1, 2, 4]
    ):
        raise ValueError("Unexpected population")
    ink = "#183746"
    colors = ["#08776c", "#c67823", "#c6d5df"]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1090 381" width="1090" height="381">',
        "<title>Competition among locally assembled sewing graphs</title>",
        '<rect width="1090" height="381" fill="white"/>',
    ]

    def text(x, y, msg, size=17, bold=False, color=ink, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{anchor}">{escape(str(msg))}</text>'
        )

    def box(x, y, w, h, fill):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')

    text(22, 34, "Can a correct assembly outrank every legal alternative?", 26, True)
    text(
        22,
        63,
        "Of 42 unfamiliar graphs, Joint recovered 8. Local combinations admitted another 13. The remaining 21 were absent.",
    )
    for x, label, c in zip(
        (22, 340, 758),
        (
            "Can win against all rivals",
            "Passes first check, blocked by another rival",
            "Cannot beat Joint",
        ),
        colors,
        strict=True,
    ):
        box(x, 87, 16, 16, c)
        text(x + 23, 101, label, 16)
    for x, v in [
        (22, "Limit per option"),
        (228, "13 recoverable misses"),
        (784, "Can win"),
        (881, "Blocked later"),
        (1040, "Ceiling"),
    ]:
        text(x, 146, v, 16, True, anchor="start" if x < 700 else "middle")
    for j, r in enumerate(rows):
        y = 159 + j * 48
        if (
            r["unknown"]
            or r["n"] != 13
            or sum(r[k] for k in ("strict", "first", "later")) != 13
        ):
            raise ValueError("Cannot draw unresolved certificates")
        box(22, y, 1045, 1, "#bfced6")
        text(22, y + 30, ["ln 2  (tested)", "2 ln 2", "4 ln 2"][j], 18, j == 0)
        n = 0
        for k, c in zip(("strict", "later", "first"), colors, strict=True):
            for _ in range(r[k]):
                box(228 + 38 * n, y + 10, 34, 27, c)
                n += 1
        for x, v, c in [
            (784, r["strict"], colors[0]),
            (881, r["later"], "#985716"),
            (1040, str(base["joint"] + r["strict"]) + "/42", ink),
        ]:
            text(x, y + 30, v, 18, True, c, "middle")
    text(
        22,
        331,
        "Each row groups the same 13 designs by outcome. The ceiling keeps all original hits and grants ideal scores per design.",
        16,
    )
    text(
        22,
        359,
        f"The autonomous local scorer actually recovered {scores['local']}/42 graphs at the tested limit.",
        17,
        True,
    )
    return "\n".join(out + ["</svg>", ""])


if __name__ == "__main__":
    (HERE / "local_score_limits.svg").write_text(draw(), encoding="utf8", newline="\n")
