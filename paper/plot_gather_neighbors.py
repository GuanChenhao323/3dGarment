"""Show how few predicted gather failures have a matching reference gather."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
INK = "#19364A"
GRAY = "#485F6D"
TEAL = "#00776A"
RUST = "#AE471B"


def rows(stem):
    with (HERE.parent / "reports" / (stem + ".csv")).open(encoding="ascii") as handle:
        return [
            r
            for r in csv.DictReader(handle)
            if r["group"] == "all" and r["policy"] == "program_emitted"
        ]


def draw():
    data = {r["arm"]: r for r in rows("gather_neighbors")}
    refs = {
        r["kind"]: int(r["support"])
        for r in rows("gather_neighbor_requests")
        if r["arm"] == "protected" and r["pool"] == "target"
    }
    n = int(data["base"]["targets"])
    missing = n - refs["all"]
    assert refs["all"] == sum(refs[k] for k in ("gather", "seam_equal", "ease"))
    xml = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 395" width="1100" height="395" role="img" aria-labelledby="title desc">',
        '<title id="title">Which failed gather requests match a reference gather?</title>',
        '<desc id="desc">The majority of targets have no independent match. Limiting adjacent edge changes to half a millimeter removes large length shifts but does not reduce newly broken reference seams.</desc>',
        '<rect width="1100" height="395" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, t, size=17, color=INK, bold=False, anchor="start"):
        xml.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}" fill="{color}">{t}</text>'
        )

    def bar(x, y, w, h, color):
        xml.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    label(
        20,
        32,
        f"Of {n:,} failed gather requests, how many match the intended operation?",
        23,
        bold=True,
    )
    label(
        20,
        61,
        "Program drawings with their emitted instructions, before the extra step",
        17,
        GRAY,
    )
    x = 20
    for name, v, c in (
        ("No match", missing, GRAY),
        ("Gather", refs["gather"], TEAL),
        ("Equal", refs["seam_equal"], RUST),
        ("Ease", refs["ease"], "#8B6231"),
    ):
        w = round(1060 * v / n)
        bar(x, 80, w - 2, 44, c)
        label(
            x + w / 2,
            109,
            f"{name}    {v:,}" if w > 165 else f"{v}",
            18,
            "white",
            True,
            "middle",
        )
        if w <= 165:
            label(x + w / 2, 147, name, 16, c, True, "middle")
        x += w
    label(
        20,
        166,
        "Even a matching type can have a different donor or multiplier.",
        16,
        GRAY,
    )
    bar(20, 184, 1060, 1, "#B8CACF")
    label(20, 216, "What changed after the extra step?", 21, bold=True)
    for x, t in (
        (298, "Edge shifts > 0.5 mm"),
        (553, "Issued gathers fixed"),
        (780, "Reference gains"),
        (996, "Reference losses"),
    ):
        label(x, 254, t, 17, GRAY, True, "middle")
    for j, a in enumerate(("open", "protected")):
        r = data[a]
        y = 289 + 36 * j
        label(20, y, a.title(), 18, bold=True)
        for x, k, c in (
            (298, "drift", INK),
            (553, "command_gains", INK),
            (780, "fixed", TEAL),
            (996, "broken", RUST),
        ):
            label(x, y, r[k], 20, c, True, "middle")
    bar(20, 344, 1060, 1, "#B8CACF")
    label(
        20,
        374,
        "Edge shifts count changes in length outside the targeted pairs. Reference gains and losses include all matched seams.",
        16,
        GRAY,
    )
    return "\n".join([*xml, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (HERE / "gather_neighbors.svg").write_text(draw(), encoding="utf8", newline="\n")
