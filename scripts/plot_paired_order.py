"""Render the three order interventions on paired 8B T2 differences from aggregates."""

import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "paired_order.svg"
LABELS = {
    "geometry_raw": "Geometry, raw",
    "geometry_equal": "Geometry, equality",
    "geometry_procedure": "Geometry, lookup",
    "program_equal": "Program, equality",
    "program_procedure": "Program, lookup",
}


def rows(name):
    with (ROOT / "reports" / (name + ".csv")).open(encoding="utf8") as f:
        return {
            r["control"]: {
                k: int(v) for k, v in r.items() if k not in ("control", "metric")
            }
            for r in csv.DictReader(f)
            if r["metric"] == "t2"
        }


def figure():
    order = rows("paired_order_differences")
    ties = rows("paired_margin_contrasts")
    assert order.keys() == ties.keys() == LABELS.keys()
    ink = "#173444"
    teal = "#006a67"
    muted = "#496575"
    gold = "#964208"
    buf = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1340" height="612" viewBox="0 0 1340 612" role="img" aria-labelledby="title desc">',
        '<title id="title">Paired T2 differences on 500 development images</title>',
        '<desc id="desc">Emitted instructions beat raw Geometry under all three order interventions. The comparison against Geometry lookup changes sign on reversal.</desc>',
        '<rect width="1340" height="612" fill="white"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif">',
    ]

    def label(x, y, s, size=19, color=ink, anchor="start", weight=400):
        buf.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{escape(s)}</text>'
        )

    def line(x, y, u, v, color, width=1):
        buf.append(
            f'<path d="M{x:.2f} {y} L{u:.2f} {v}" fill="none" stroke="{color}" stroke-width="{width}"/>'
        )

    def xpos(p):
        if not -6 <= p <= 10:
            raise ValueError("Rescale horizontal axis")
        return 490 + 34 * p

    def signed(x):
        return f"{x:+.2f}".replace("-", "−") if x else "0.00"

    label(30, 48, "Does the advantage survive a change in panel order?", 32, weight=700)
    label(
        30,
        86,
        "Program with emitted instructions minus each control, in percentage points of T2 passes",
        22,
        muted,
    )
    label(30, 143, "Control", 19, weight=700)
    for x, s in [(922, "Stored"), (1046, "Reversed"), (1210, "Mean [95% CI]")]:
        label(x, 143, s, 18, ink, "middle", 700)
    buf.append('<rect x="18" y="289" width="1304" height="60" fill="#fff3e6"/>')
    for tick in range(-6, 11, 2):
        x = xpos(tick)
        line(x, 162, x, 480, ink if not tick else "#d6e2e6", 2 if not tick else 1)
        label(x, 143, str(tick).replace("-", "−"), 17, muted, "middle")
    for i, (key, name) in enumerate(LABELS.items()):
        a, b = order[key], ties[key]
        assert (
            a["n"] == b["n"] == 500 and b["orig_net"] == a["orig_gain"] - a["orig_loss"]
        )
        stored = b["orig_net"] / 5
        reverse = (a["rev_gain"] - a["rev_loss"]) / 5
        lo, point, hi = [b[z] / 10000 for z in ("lo_ppm", "diff_ppm", "hi_ppm")]
        y = 191 + 64 * i
        label(30, y + 7, name, 19, ink, weight=700 if i == 2 else 400)
        line(xpos(lo), y, xpos(hi), y, teal, 4)
        for end in (lo, hi):
            line(xpos(end), y - 7, xpos(end), y + 7, teal, 2)
        buf.append(f'<circle cx="{xpos(point):.2f}" cy="{y}" r="7" fill="{teal}"/>')
        for x, val in [(922, stored), (1046, reverse)]:
            label(
                x,
                y + 7,
                signed(val),
                20,
                gold if i == 2 else ink,
                "middle",
                700 if i == 2 else 400,
            )
        label(
            1210,
            y + 7,
            f"{signed(point)} [{signed(lo)}, {signed(hi)}]",
            17,
            teal,
            "middle",
        )
    line(24, 480, 1316, 480, muted)
    label(
        30,
        518,
        "The plot averages over permutations of identical sampled reference outlines within each design.",
        19,
    )
    label(
        30,
        551,
        "Intervals use 10,000 paired image resamples. Stored and reversed refer to the full list of target panels.",
        19,
    )
    label(
        30,
        584,
        "Positive values favor emitted instructions. All conditions retain rejected generations in the denominator.",
        19,
        muted,
    )
    return "\n".join([*buf, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    if p.parse_args().check:
        if OUT.read_text(encoding="utf8") != figure():
            raise ValueError("Stale figure")
    else:
        OUT.write_text(figure(), encoding="utf8", newline="\n")
