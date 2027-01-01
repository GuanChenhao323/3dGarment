"""Track the exact change in named pair counts through the proposal pipeline."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
INK = "#163649"
MUTED = "#476478"
GOOD = "#007265"
BAD = "#a5461f"


def read(k):
    with (HERE.parent / "reports" / k).with_suffix(".csv").open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def figure():
    rows = {(r["group"], r["method"]): r for r in read("count_transition_scores")}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="600" viewBox="0 0 1080 600" role="img" aria-labelledby="title desc">',
        '<title id="title">Availability of changes observed in training</title>',
        '<desc id="desc">For designs with correct panel sets and at least one count error, show how many exact changes survive each step.</desc>',
    ]

    def rect(x, y, w, h, c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def text(x, y, s, size=17, c=INK, weight=400, a="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{a}" fill="{c}">{escape(str(s))}</text>'
        )

    rect(0, 0, 1080, 600, "#fbfcfa")
    text(
        34,
        45,
        "Can the generator propose the entire change in stitch counts?",
        27,
        INK,
        700,
    )
    text(
        34,
        83,
        "Each design here has the right panel names and at least one wrong count. A change must correct all counts.",
        17,
        MUTED,
    )
    for group, y, title in [
        ("all", 128, "All development designs"),
        ("novel", 352, "Unfamiliar sewing graphs"),
    ]:
        sample = rows[group, "single"]
        n = int(sample["needed"])
        text(
            34,
            y,
            f"{title}     ·     {n} of {sample['n']} inputs meet both conditions",
            20,
            INK,
            700,
        )
        for j, (key, head, c) in enumerate(
            [
                ("in_bank", "Available", INK),
                ("shortlist", "In top three", "#427394"),
                ("realized", "Compiled", GOOD),
            ]
        ):
            x = 205 + j * 290
            text(x, y + 37, head, 17, c, 700)
            for i, (arm, label) in enumerate(
                [("single", "Single"), ("connected", "Connected"), ("whole", "Whole")]
            ):
                dy = y + 78 + 38 * i
                if j == 0:
                    text(34, dy, label, 18)
                v = int(rows[group, arm][key])
                rect(x, dy - 15, 188, 16, "#dfe9eb")
                if v:
                    rect(x, dy - 15, 188 * v / n, 16, c)
                text(x + 204, dy, v, 18, c, 600)
    rect(34, 315, 1007, 1, "#c7d7dd")
    text(
        34,
        554,
        "A compiled change satisfies discrete boundary coverage. The test keeps panel identities fixed.",
        17,
        MUTED,
    )
    text(
        34,
        580,
        "Each row counts designs, including designs with no applicable change. The two populations overlap.",
        16,
        MUTED,
    )
    return "\n".join([*parts, "</svg>", ""])


if __name__ == "__main__":
    (HERE / "count_transitions.svg").write_text(figure(), encoding="utf8", newline="\n")
