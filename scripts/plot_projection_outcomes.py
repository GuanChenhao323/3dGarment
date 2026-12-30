"""Generate the supplement's projection figure from public aggregate tables."""

import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "paper/projection_outcomes.svg"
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
    p = next(
        r
        for r in read("simultaneous_transfer_scores")
        if (r["scope"], r["group"], r["arm"]) == ("sewn", "all", "aligned")
    )
    tie = next(r for r in read("optimal_transfer_ties") if r["arm"] == "aligned")
    (gate,) = read("nonlinear_command_gate")
    b = next(
        r
        for r in read("nonlinear_command_reach")
        if r["group"] == "all" and r["commands"] == "both"
    )
    arm = {
        r["method"]: r
        for r in read("control_motion_scores")
        if r["group"] == "all" and r["arm"] == "aligned"
    }
    assert (
        p["program"] == p["joint"] + tie["n"] + p["own_fail"] + p["cut_fail"]
        and p["transfer_fail"] == p["joint_only"] == 0
    )
    assert gate["incomplete"] + gate["blocked"] + b["n"] == p["own_fail"]
    assert (
        b["n"]
        == b["before"] + b["isolated"] + b["coupled"] + b["new"] + b["unresolved"]
    )
    assert arm["archive"]["joint"] == p["joint"]
    pieces = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1460" height="806" viewBox="0 0 1460 806" role="img" aria-labelledby="title desc">',
        '<title id="title">Which stitch programs survive projection?</title>',
        '<desc id="desc">The left panel compares signed witnesses to original checks. The right explains motion failures and separates selected diagnostics from blind intervention.</desc>',
        '<rect width="1460" height="806" fill="white"/><g font-family="Arial, DejaVu Sans, sans-serif">',
    ]

    def text(x, y, s, size=20, c=INK, w=400, anchor="start"):
        pieces.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-weight="{w}" font-size="{size}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def bar(x, y, width, height, color):
        pieces.append(
            f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{height}" fill="{color}"/>'
        )

    text(38, 54, "Which stitch programs survive projection?", 39, INK, 700)
    text(
        38,
        94,
        "500 development images   /   Joint layout   /   Image-conditioned operation counts   /   10 mm motion and 3 mm seam tolerance",
        21,
        MUTED,
    )
    text(38, 161, "A    From signed program to joint pass", 27, INK, 700)
    text(
        784,
        161,
        "B    Inside the " + str(p["own_fail"]) + " execution failures",
        27,
        INK,
        700,
    )
    bar(743, 131, 1, 452, "#C7D4DA")
    rows = (
        ("program", "Correct commands on one signed map"),
        ("own", "Also obeys the issued commands"),
        ("physical", "Also fits the reference on that map"),
        ("cut", "Also passes the cutting check"),
        ("joint", "Passes the original joint evaluation"),
    )
    for i, (m, label) in enumerate(rows):
        y = 210 + i * 78
        text(38, y, label, 21)
        bar(38, y + 13, 550, 17, "#E9EEF0")
        bar(38, y + 13, 550 * p[m] / p["program"], 17, TEAL if m == "joint" else SKY)
        text(675, y + 21, p[m], 32, INK, 700, "end")
    text(
        38,
        592,
        f"{tie['n']} cut passes lacked complete geometric correspondence.",
        20,
        MUTED,
    )
    text(784, 209, "Before the nonlinear feasibility test", 21, MUTED, 600)
    lines = [
        ("Incomplete geometric correspondence", gate["incomplete"], MUTED),
        ("Isolated seam excluded", gate["blocked"], MUTED),
        ("Eligible for further analysis", b["n"], INK),
    ]
    for i, (k, n, c) in enumerate(lines):
        y = 253 + i * 41
        text(784, y, k, 22, c)
        text(1415, y, n, 26, c, 700, "end")
    bar(784, 364, 631, 1, "#C7D4DA")
    text(784, 406, f"Outcomes among the {b['n']} eligible designs", 21, MUTED, 600)
    lines = [
        ("Recovered by both blind solvers", b["before"], TEAL),
        ("Ruled out by stronger motion bounds", b["isolated"] + b["coupled"], BROWN),
        ("Additional success in the selected test", b["new"], SKY),
        ("Unresolved", b["unresolved"], MUTED),
    ]
    for i, (k, n, c) in enumerate(lines):
        y = 452 + i * 45
        bar(784, y - 17, 15, 15, c)
        text(813, y, k, 21)
        text(1415, y, n, 26, c, 700, "end")
    bar(38, 630, 1377, 2, "#C7D4DA")
    text(38, 683, "Blind joint passes out of 500", 25, INK, 700)
    for x, k in ((511, "archive"), (834, "similarity"), (1170, "flexible")):
        text(x, 682, k.title(), 22)
        text(x + 155, 685, arm[k]["joint"], 34, TEAL, 700)
    text(
        38,
        740,
        "The signed search uses reference information. The original check uses geometric matching before and after projection.",
        20,
        MUTED,
    )
    text(
        38,
        775,
        "The selected nonlinear test cannot add to the blind score. Equal joint outcomes give no evidence for independent control motion.",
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
