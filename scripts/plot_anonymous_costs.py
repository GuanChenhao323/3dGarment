"""Generate the supplement's anonymous-graph figure from public aggregate tables."""

import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "paper/anonymous_graph_costs.svg"
INK = "#18394A"
MUTED = "#465F70"
TEAL = "#00685F"
BROWN = "#934716"
SKY = "#4D7595"


def read(name):
    with (ROOT / "reports" / (name + ".csv")).open(encoding="utf8") as f:
        return [
            {k: int(v) if v.isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def render():
    data = {r["group"]: r for r in read("anonymous_gaps")}
    old = {(r["group"], r["arm"]): r for r in read("proposal_vote_scores")}
    menu = {(r["group"], r["arm"]): r for r in read("full_menu_scores")}
    (gate,) = read("full_menu_gate")
    assert gate["any_new"] == 0
    pieces = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="646" viewBox="0 0 1440 646" role="img" aria-labelledby="title desc">',
        '<title id="title">Graph selection and the cost of correct counts</title>',
        '<desc id="desc">Five readers missed 116 graphs together. On 103 of these the required counts alone scored below the selected plan. The populations overlap.</desc>',
        '<rect width="1440" height="646" fill="white"/>',
        '<g font-family="Arial, DejaVu Sans, sans-serif">',
    ]

    def text(x, y, s, size=20, c=INK, w=400, anchor="start"):
        pieces.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-weight="{w}" font-size="{size}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def bar(x, y, width, height, color):
        pieces.append(
            f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{height}" fill="{color}"/>'
        )

    text(34, 56, "Why the correct panel graph loses", 38, INK, 700)
    text(
        34,
        97,
        "Each reader predicts a complete plan from the same single image. The target permits panel renaming.",
        23,
        MUTED,
    )
    bar(34, 123, 1372, 2, "#D8E2E6")
    text(34, 174, "A   Correct graphs out of 500", 25, INK, 700)
    text(750, 174, "B   First restriction that rules out a correct graph", 24, INK, 700)
    text(34, 214, "One selected plan per image", 20, MUTED)
    text(750, 214, "Only designs missed by all five readers", 20, MUTED)
    for i, (name, n) in enumerate(
        [
            ("Joint", menu["all", "joint"]["incidence"]),
            ("Vote", old["all", "vote"]["incidence"]),
            ("Restricted", menu["all", "restricted"]["incidence"]),
            ("Count", menu["all", "count"]["incidence"]),
        ]
    ):
        y = 263 + 53 * i
        text(34, y, name, 21)
        bar(194, y - 20, 420, 22, "#E6EDF0")
        bar(194, y - 20, 420 * n / 500, 22, TEAL)
        text(685, y, n, 22, TEAL, 700, "end")
    text(34, 492, "With reference access", 20, MUTED)
    a = old["all", "any"]["incidence"]
    text(34, 536, "Any of five", 21)
    bar(194, 516, 420, 22, "#E6EDF0")
    bar(194, 516, 420 * a / 500, 22, SKY)
    text(685, 536, a, 22, SKY, 700, "end")
    for i, (name, c) in enumerate(
        [("Counts", BROWN), ("Partners", SKY), ("Port cover", TEAL)]
    ):
        x = 750 + i * 210
        bar(x, 246, 19, 19, c)
        text(x + 30, 263, name)
    for i, (group, title) in enumerate(
        [
            ("all", "All misses"),
            ("unseen", "Unfamiliar contours"),
            ("novel", "Unfamiliar graphs"),
        ]
    ):
        r = data[group]
        assert r["n"] + old[group, "any"]["incidence"] == old[group, "any"]["n"]
        assert r["n"] == sum(r[k] for k in ("counts", "partners", "ports"))
        y = 309 + i * 90
        text(750, y, f"{title}  (n = {r['n']})", 20)
        text(
            1404,
            y,
            f"{r['counts']}  /  {r['partners']}  /  {r['ports']}",
            21,
            INK,
            700,
            "end",
        )
        x = 750
        for k, c in (("counts", BROWN), ("partners", SKY), ("ports", TEAL)):
            w = 654 * r[k] / r["n"]
            bar(x, y + 14, w, 24, c)
            x += w
    bar(34, 568, 1372, 2, "#D8E2E6")
    text(
        34,
        613,
        "All 116 graphs were feasible with target guidance. No full-menu decoder recovered one unaided. The three rows in B overlap.",
        20,
        MUTED,
    )
    pieces.append("</g></svg>")
    return "\n".join(pieces) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    value = render()
    if parser.parse_args().check:
        if OUTPUT.read_text(encoding="utf8") != value:
            raise SystemExit("Stale figure")
    else:
        OUTPUT.write_text(value, encoding="utf8", newline="\n")
