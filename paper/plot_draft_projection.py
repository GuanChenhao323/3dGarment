"""Compare directed assignments with feasible and emitted numerical programs."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
INK = "#12374b"
MUTED = "#405f70"
TEAL = "#006c64"
RUST = "#a7431a"


def read(name):
    with (HERE.parent / "reports" / ("draft_" + name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [r for r in csv.DictReader(f) if r["group"] == "all"]


def figure():
    roles = {r["arm"]: r for r in read("roles_scores")}
    projection = {r["arm"]: r for r in read("projection_scores")}
    changes = read("projection_transitions")
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="572" viewBox="0 0 1060 572" role="img" aria-labelledby="title desc">',
        '<title id="title">From matching seam types and directions to passing the independent drawing test</title>',
        '<desc id="desc">Each row uses the same five hundred images. The middle column of the upper panel uses reference access. The lower panel scores actual projections under geometric correspondence.</desc>',
        '<rect width="1060" height="572" fill="#fcfcfa"/>',
    ]

    def label(x, y, s, size=17, c=INK, weight=400):
        parts.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{c}">{escape(str(s))}</text>'
        )

    label(32, 40, "How many generated designs pass each test?", 27, INK, 700)
    label(
        32,
        70,
        "500 development images, identical raw drawings and stitch lists. All bars span 0 to 250 designs.",
        17,
        MUTED,
    )
    label(32, 113, "A    Common signed sewing order", 20, INK, 700)
    label(
        32,
        338,
        "B    Independent geometric correspondence after projection",
        20,
        INK,
        700,
    )
    for i, txt in enumerate(
        (
            "Type and donor",
            "Amounts feasible (1)",
            "Amounts predicted",
            "Verified drawing",
            "All commands correct",
            "Joint success (2)",
        )
    ):
        label(
            244 + 265 * (i % 3),
            145 + 225 * (i // 3),
            txt,
            17,
            RUST if i == 1 else TEAL,
            700,
        )
    for j, (arm, txt) in enumerate(
        (
            ("height", "Height"),
            ("fused_graph", "+ Graph"),
            ("fused_pair", "+ Pair"),
            ("fused_proxy", "+ Proxy"),
        )
    ):
        r = roles[arm]
        a = projection["predicted" if j == 0 else arm]
        n = sum(
            int(z["signed" if j else "old_signed"])
            for z in changes
            if z["arm"] == (arm if j else "fused_graph")
        )
        for y in (179, 404):
            label(32, y + 32 * j, txt, 18, INK, 700 if j == 1 else 400)
        for i, v in enumerate(
            (r["donor"], n, r["program"], a["verified"], a["full_rule"], a["joint"])
        ):
            y = 179 + 32 * j + 225 * (i // 3)
            x = 244 + 265 * (i % 3)
            color = RUST if i == 1 else TEAL
            parts.append(
                f'<path d="M{x} {y - 6}h187" stroke="#e2e9eb" stroke-width="14"/><path d="M{x} {y - 6}h{int(v) * 187 / 250:.1f}" stroke="{color}" stroke-width="14"/>'
            )
            label(x + 198, y, v, 18, color, 700)
    parts.append('<path d="M32 301H1028" stroke="#c3cfd3"/>')
    label(
        32,
        533,
        "1   A reference selects amounts from the training menu while keeping all predicted labels fixed.",
        16,
        MUTED,
    )
    label(
        32,
        556,
        "2   A drawing must pass verification, all command checks and its own declared requirements.",
        16,
        MUTED,
    )
    return "\n".join([*parts, "</svg>", ""])


if __name__ == "__main__":
    (HERE / "draft_projection.svg").write_text(figure(), encoding="utf8")
