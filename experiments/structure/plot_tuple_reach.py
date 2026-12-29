"""Regenerate the development coverage figure from the two aggregate audits."""

import itertools
from csv import DictReader
from html import escape
from pathlib import Path

from experiments.structure.plot_incident import BLUE, INK, NOTE, RUST, TEAL

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "paper/tuple_reach.svg"


def union(study):
    with (ROOT / "reports" / f"tuple_{study}.csv").open(encoding="ascii") as f:
        (row,) = [
            r for r in DictReader(f) if r["group"] == "novel" and r["arm"] == "union"
        ]
    return {k: int(v) for k, v in row.items() if k not in ("group", "arm")}


def render():
    r = union("reach")
    s = union("signed")
    n = r["n"]
    assert s["n"] == n and r["oriented"] == s["signed"]
    obs = [
        ("All image prompts", n, INK),
        ("Stitch count", n - r["fail_count"], BLUE),
        ("Panel multigraph", r["incidence"], BLUE),
        ("Signed sewing order", s["signed"], BLUE),
        ("Type and donor", s["role"], TEAL),
        ("Full command", s["full"], TEAL),
    ]
    assert all(a[1] >= b[1] for a, b in itertools.pairwise(obs))
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 510" width="1060" height="510" role="img" aria-labelledby="title desc">',
        '<title id="title">Coverage on unfamiliar panel multigraphs</title>',
        '<desc id="desc">The left panel counts designs with a matching plan. The right counts seams that cannot meet a supplied command even if each edge moves independently.</desc>',
        '<rect width="1060" height="510" fill="#fff"/>',
        '<g font-family="Arial,Helvetica,sans-serif">',
    ]

    def text(x, y, t, size=16, color=INK, bold=False, anchor="start"):
        weight = 700 if bold else 400
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(t))}</text>'
        )

    def rect(x, y, w, h, col):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" fill="{col}"/>'
        )

    text(26, 37, "What can four generated plans cover?", 26, INK, True)
    text(
        26,
        65,
        "The evaluator may choose one intact plan per design for each test. These are upper bounds on coverage.",
        17,
        NOTE,
    )
    rect(26, 84, 1008, 1, "#b8cbd5")
    rect(558, 107, 1, 302, "#c3d4dd")
    text(26, 125, "A   Designs with a matching plan", 20, INK, True)
    text(26, 152, f"Out of {n} images with unfamiliar panel multigraphs", 16, NOTE)
    for i, (label, v, col) in enumerate(obs):
        y = 190 + 40 * i
        text(26, y, label)
        rect(218, y - 15, 262, 16, "#edf2f5")
        rect(218, y - 15, 262 * v / n, 16, col)
        text(522, y, v, 18, col, True, "end")
    text(586, 125, "B   Seams outside the length budget", 20, INK, True)
    text(
        586,
        152,
        f"Minimum across {s['seams']} seams on {s['signed']} signed matches",
        16,
        NOTE,
    )
    for tick in range(0, 81, 20):
        x = 683 + 276 * tick // 80
        rect(x, 175, 1, 146, "#e5dcd5")
        text(x, 339, tick, 13, NOTE, False, "middle")
    for i, k in enumerate((10, 20, 40)):
        y = 199 + 61 * i
        v = s[f"edits_r{k}"]
        text(586, y, f"{k} mm")
        rect(683, y - 18, 276 * v / 80, 20, RUST)
        text(1007, y, v, 18, RUST, True, "end")
    text(586, 367, "The solver receives the correct commands.", 16, NOTE)
    text(586, 391, "Only 10 mm is used in the actual projection.", 16, NOTE)
    rect(26, 427, 1008, 1, "#b8cbd5")
    text(
        26,
        460,
        "A signed match preserves cyclic order, partner and flip. The full command must also meet the 3 mm receiver test.",
        16,
        NOTE,
    )
    text(
        26,
        485,
        "The interval check relaxes endpoint sharing and cutting. Escaping exclusion does not establish feasibility.",
        16,
        NOTE,
    )
    return "\n".join([*parts, "</g>", "</svg>", ""])


if __name__ == "__main__":
    TARGET.write_text(render(), encoding="utf8", newline="\n")
