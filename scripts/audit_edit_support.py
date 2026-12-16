"""Count independently varying parent graphs and test signs of paired error changes."""

import argparse
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest


def compare(rows, control):
    graphs = defaultdict(Fraction)
    gains = Counter()
    improved = worse = added = lost = changed = 0
    for row in rows:
        edits = row["edits"]
        if not edits:
            continue
        delta = 0
        for e in edits:
            x = e["approvals"]["interval_main"]
            y = e["approvals"][control]
            changed += int(x != y)
            gain = int(x == e["allowed"]) - int(y == e["allowed"])
            delta += gain
            added += int(gain > 0)
            lost += int(gain < 0)
            if gain > 0:
                gains[row["graph"]] += 1
        improved += int(delta > 0)
        worse += int(delta < 0)
        graphs[row["graph"]] += Fraction(delta, len(edits))
    a = sum(x > 0 for x in graphs.values())
    b = sum(x < 0 for x in graphs.values())
    n = a + b
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / (2**n))
    if added + lost != changed:
        raise ValueError("Invalid decisions")
    return {
        "control": control,
        "gained": added,
        "lost": lost,
        "better_parents": improved,
        "worse_parents": worse,
        "groups": len(graphs),
        "positive": a,
        "negative": b,
        "max_gains": max(gains.values(), default=0),
        "sign_p_ppm": round(1e6 * p),
    }


def run(root, published):
    private(root)
    out = root / "edit_support"
    m, files = inputs(out, "all", "grade_edit_support")
    if any(digest(root / k / "all/done.json") != v for k, v in m["sources"].items()):
        raise ValueError("Changed source")
    rows = [checked(out, files, i) for i in range(1, 501)]
    data = render(
        [
            compare(rows, k)
            for k in (
                "separate",
                "ease_count_main",
                "measured_main",
                "categorical_main",
                "interval_side",
                "interval",
                "interval_loose",
            )
        ]
    )
    if published and Path("reports/edit_support_signs.csv").read_bytes() != data:
        raise ValueError("Changed signs")
    sys.stdout.buffer.write(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
