"""Make the development error chart entirely from public aggregate tables."""

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "paper/amount_recovery.svg"


def records(name):
    with (ROOT / "reports" / (name + ".csv")).open(encoding="utf8") as f:
        return [
            {k: int(x) if x.isdigit() else x for k, x in v.items()}
            for v in csv.DictReader(f)
            if v["group"] == "all"
        ]


def render():
    stages = records("early_program_stages")
    commands = {r["arm"]: r for r in records("shared_interval_scores")}

    def total(k):
        return sum(r[k] for r in stages)

    structurally_missing = sum(
        r["incomplete"] for r in stages if r["category"] in ("under", "over", "graph")
    )
    blocks = [
        ("Stitch count or graph", structurally_missing),
        ("Other incomplete transfer", total("incomplete") - structurally_missing),
        ("Type totals or placement", total("totals") + total("positions")),
        ("Wrong donor", total("side")),
        ("Wrong amount only", total("value")),
        ("Full program", total("correct")),
    ]
    assert total("n") == sum(n for _, n in blocks) == 500
    assert total("correct") == commands["median"]["full"]
    ink = "#142f40"
    teal = "#00675e"
    gold = "#984314"
    muted = "#486578"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="660" viewBox="0 0 1440 660" role="img" aria-labelledby="title desc">',
        '<title id="title">Individual gather accuracy and full programs</title>',
        '<desc id="desc">Only 54 of 500 designs missed solely on their numbers. Visual estimates gained individual gather hits but lost complete programs relative to training medians.</desc>',
        '<rect width="1440" height="660" fill="white"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif">',
    ]

    def label(x, y, s, size=20, color=ink, weight=400, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'
        )

    def box(x, y, w, h, c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(
        30,
        50,
        "A better gather estimate can still leave the garment incomplete",
        34,
        ink,
        700,
    )
    label(
        30,
        91,
        "500 development images  /  Same generated drawings and initial correspondence throughout",
        22,
        muted,
    )
    box(30, 119, 1380, 2, "#d4dfe3")
    box(677, 146, 2, 372, "#d4dfe3")
    label(30, 165, "A    First failure or success", 24, ink, 700)
    label(712, 165, "B    Changing only variable gather amounts", 24, ink, 700)
    label(30, 207, "Stage", 18, muted)
    label(637, 207, "Designs", 18, muted, 400, "end")
    for i, (s, n) in enumerate(blocks):
        y = 250 + i * 49
        c = teal if i == 5 else gold if i == 4 else muted
        label(30, y, s, 20, c, 700 if i >= 4 else 400)
        box(323, y - 18, round(n * 1.47), 21, c)
        label(636, y, n, 21, c, 700, "end")
    label(712, 207, "Estimate", 18, muted)
    label(1120, 207, "Gather hits", 18, muted, 400, "end")
    label(1400, 207, "Full programs", 18, muted, 400, "end")
    for i, (key, name) in enumerate(
        (
            ("median", "Median"),
            ("prior", "Interval vote"),
            ("zero", "Zero input"),
            ("shift", "Shifted image"),
            ("visual", "Visual"),
        )
    ):
        r = commands[key]
        y = 253 + i * 59
        c = teal if i == 0 else gold if i == 4 else muted
        label(712, y, name, 20, c, 700 if i in (0, 4) else 400)
        for x, end, k, scale in [
            (892, 1120, "gather_hits", 0.55),
            (1170, 1400, "full", 1.73),
        ]:
            box(x, y - 18, round(r[k] * scale), 21, c)
            label(end, y, r[k], 21, c, 700, "end")
    box(30, 533, 1380, 2, "#d4dfe3")
    v = commands["visual"]
    diff = v["gather_hits"] - commands["median"]["gather_hits"]
    label(
        30,
        580,
        f"Visual prediction gained {diff} gather hits over Median. It recovered {v['recovered']} full program and lost {v['lost']}.",
        24,
        ink,
        700,
    )
    label(
        30,
        621,
        "Each full program requires all stitches, correct types and donors, and every amount within the 3 mm tolerance.",
        20,
        muted,
    )
    return "\n".join([*parts, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        if OUTPUT.read_text(encoding="utf8") != render():
            raise ValueError("Stale figure")
    else:
        OUTPUT.write_text(render(), encoding="utf8", newline="\n")
