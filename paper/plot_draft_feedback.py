"""Show the effect of agreeing on which command set to draw and execute."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
INK = "#173449"
MUTED = "#456579"
ACCENT = "#006c62"
RUST = "#a13f22"


def records(name):
    with (HERE.parent / "reports" / f"draft_feedback_{name}.csv").open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


def figure():
    scores = {
        r["arm"]: r
        for r in records("scores")
        if (r["reader"], r["stage"], r["group"]) == ("graph", "final", "all")
    }
    events = {
        r["path"]: int(r["n"])
        for r in records("crossing")
        if (r["reader"], r["stage"], r["metric"]) == ("graph", "final", "self_pass")
    }
    restored = sum(n for k, n in events.items() if k[1:3] == "10" and k[4] == "1")
    trace = [
        r
        for r in records("trace")
        if r["reader"] == "graph" and r["self_event"] == "gain"
    ]
    split = [
        sum(int(r[k]) for r in trace) for k in ("incomplete", "incorrect", "joint")
    ]
    total = sum(split)
    assert (
        total == int(scores["ff"]["self_pass"]) - int(scores["hf"]["self_pass"]) == 96
    )
    p = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="534" viewBox="0 0 1110 534" role="img" aria-labelledby="title desc">',
        '<title id="title">Drawing and execution on 500 images</title>',
        f'<desc id="desc">Using feedback at both stages added {total} self passes compared with feedback at execution alone. Only {split[-1]} passed Joint.</desc>',
    ]

    def rect(x, y, w, h, c):
        p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def label(x, y, s, size=17, c=INK, weight=400, anchor="start"):
        p.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{c}">{escape(str(s))}</text>'
        )

    rect(0, 0, 1110, 534, "#fafbf9")
    label(
        32,
        44,
        "What changes when the same program guides drawing and execution?",
        27,
        INK,
        700,
    )
    label(
        32,
        80,
        "500 images with the same predicted sewing plans. The feedback reader uses program supervision.",
        18,
        MUTED,
    )
    for i, (k, title) in enumerate(
        [("self_pass", "Meets own requests"), ("joint", "Passes Joint")]
    ):
        left = 32 + i * 548
        label(left, 131, title, 21, INK, 700)
        label(left, 175, "Draw with", 17, MUTED)
        for j, (a, name) in enumerate([("h", "Height"), ("f", "Feedback")]):
            x = left + 139 + 183 * j
            label(x + 89, 175, "Execute " + name, 16, MUTED, 600, "middle")
            label(left, 225 + 70 * j, name, 17, INK, 600)
            for m, b in enumerate("hf"):
                y = 190 + 70 * m
                n = int(scores[b + a][k])
                color = ("#c9e8e0" if n > 440 else "#f5e1d5") if not i else "#e0ebf1"
                rect(x, y, 178, 65, color)
                label(x + 89, y + 42, n, 27, INK, 700, "middle")
    rect(32, 354, 1046, 1, "#b6c8cb")
    label(
        32,
        391,
        f"Among the {total} new self passes when drawing also used feedback",
        21,
        INK,
        700,
    )
    for x, n, name, c in zip(
        (32, 424, 828),
        split,
        ("Incomplete match", "Incorrect instructions", "Passed Joint"),
        (MUTED, RUST, ACCENT),
        strict=True,
    ):
        label(x, 443, n, 32, c, 700)
        label(x + 55, 440, name, 18, INK, 600)
    label(
        32,
        496,
        f"With Height at both stages, {restored} of those {total} already met their own requests. Each drawing had its own 10 mm projection budget.",
        17,
        MUTED,
    )
    return "\n".join([*p, "</svg>", ""])


if __name__ == "__main__":
    (HERE / "draft_feedback.svg").write_text(figure(), encoding="utf8", newline="\n")
