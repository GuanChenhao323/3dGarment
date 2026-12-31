"""Partition incompletely matched 8B drawings by attainable command and length agreement."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
INK = "#142f42"
MUTED = "#415b6c"
TEAL = "#00695c"
BLUE = "#205d97"
SLATE = "#e0e6eb"


def read(name):
    with (HERE.parent / "reports" / (name + ".csv")).open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def figure():
    s = {
        r["arm"]: r for r in read("paired8_signed_residual") if r["subset"] == "missing"
    }
    f = {
        r["arm"]: r
        for r in read("paired8_free_scores")
        if r["subset"] == "missing" and r["method"] == "sewn"
    }
    v = {
        r["method"]: r
        for r in read("sewn_verification")
        if r["subset"] == "all" and r["metric"] == "joint"
    }
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="388" viewBox="0 0 1080 388" role="img" aria-labelledby="title desc">',
        '<title id="title">How many incomplete matches can a change of correspondence explain?</title>',
        '<desc id="desc">Each bar counts drawings with the right signed sewing order but an incomplete initial match. The two left groups can satisfy every instruction and projected length under a common map.</desc>',
        '<rect width="1080" height="388" fill="#fafbf9"/>',
    ]

    def label(x, y, s, size=17, c=INK, weight=400, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{c}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, fill):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')

    label(
        32,
        43,
        "Can a different correspondence explain the missed drawings?",
        28,
        INK,
        700,
    )
    label(
        32,
        77,
        "Both generators saw 500 images. We isolate incomplete matches with the correct signed sewing order.",
        18,
        MUTED,
    )
    for x, color, name in [
        (32, TEAL, "Pass with fixed panel map"),
        (333, BLUE, "Pass only after reassigning panels"),
        (725, SLATE, "Fail under every signed map"),
    ]:
        rect(x, 108, 20, 20, color)
        label(x + 29, 124, name, 17, INK, 600)
    for i, (k, name) in enumerate(
        [
            ("geometry_procedure", "Geometry + Procedure"),
            ("program_emitted", "Program + Emitted"),
        ]
    ):
        y = 157 + i * 75
        n, t, p = (int(s[k][a]) for a in ("n", "together", "panel_together"))
        assert (
            p == int(f[k]["joint_proxy"]) == int(v[k]["gain"])
            and int(v[k]["loss"]) == 0
        )
        label(32, y + 32, name, 18, INK, 600)
        x = 266
        for count, color in ((p, TEAL), (t - p, BLUE), (n - t, SLATE)):
            w = count * 13
            rect(x, y, w - 2, 52, color)
            label(
                x + (w - 2) / 2,
                y + 33,
                count,
                21,
                INK if color == SLATE else "#ffffff",
                700,
                "middle",
            )
            x += w
        label(x + 12, y + 32, n, 18, MUTED, 600)

    rect(32, 307, 1016, 1, "#bdcbd0")
    label(
        32,
        338,
        "A pass requires one map that satisfies every command and every projected length. The drawings stay fixed.",
        17,
        INK,
    )
    label(
        32,
        366,
        "Matching sewn edges alone reaches the fixed-panel limit. Reassigning panels uses reference answers.",
        17,
        MUTED,
    )
    return "\n".join([*parts, "</svg>", ""])


if __name__ == "__main__":
    (HERE / "paired8_exclusive.svg").write_text(figure(), encoding="utf8", newline="\n")
