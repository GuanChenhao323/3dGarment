"""Paired sensitivity of edit approval to empirical support. Emit only aggregate counts."""

import argparse
import csv
import sys
from pathlib import Path

from action_lookup import addresses
from compare_vertex_transfer import inputs
from draw_live_address import selected
from draw_port_stream import checked
from predict_stitch_program import digest

GRID = (50, 60, 70, 80, 85, 90, 95, 100)
SIZES = (1, 5, 10, 20)


def accepted(row, label, n, pct):
    v = row["votes"]
    return bool(
        row["accept"]["original"] or (v["n"] >= n and 100 * v[label] >= pct * v["n"])
    )


def gather(root, pred):
    meta, h = inputs(root, "all", "replay_alterations")
    _, ph = inputs(pred, "all", "predict_completed_pairs")
    if meta["pred"] != digest(pred / "all/done.json"):
        raise ValueError("Changed predictions")
    data = []
    for i in range(1, 501):
        if f"case_{i:03d}.json" not in h:
            continue
        key, _, _ = addresses(selected(checked(pred, ph, i)["plain"]))
        for r in checked(root, h, i)["requests"]:
            if r["status"] != "ok":
                continue
            if any(
                accepted(r, m, 5, 90) != r["accept"]["support_" + m]
                for m in ("program", "geometry")
            ):
                raise ValueError("Different approval")
            data.append((i, key, r))
    if len(data) != 2250:
        raise ValueError("Different requests")
    return data


def compare(data, n, pct, positive):
    seq = [(i, key, r) for i, key, r in data if r["feasible"] == positive]

    def get(f):
        return {j for j, (_, _, r) in enumerate(seq) if f(r)}

    def designs(s):
        return {seq[j][0] for j in s}

    def graphs(s):
        return {seq[j][1] for j in s}

    a, b = [get(lambda r, m=m: accepted(r, m, n, pct)) for m in ("program", "geometry")]
    old = get(lambda r: r["accept"]["original"])
    mode = get(lambda r: r["accept"]["program"])
    added = a - old
    return {
        "support": "feasible" if positive else "unsafe",
        "minimum": n,
        "percent": pct,
        "requests": len(seq),
        "original": len(old),
        "program": len(a),
        "geometry": len(b),
        "both": len(a & b),
        "program_only": len(a - b),
        "geometry_only": len(b - a),
        "program_only_designs": len(designs(a - b)),
        "geometry_only_designs": len(designs(b - a)),
        "program_only_streams": len(graphs(a - b)),
        "geometry_only_streams": len(graphs(b - a)),
        "added": len(added),
        "added_designs": len(designs(added)),
        "added_streams": len(graphs(added)),
        "added_local": sum(seq[j][2]["context"] == "local" for j in added),
        "outside_mode": len(added - mode),
        "additional_designs": len(designs(a) - designs(old)),
    }


def main(root, pred):
    seq = gather(root, pred)
    rows = [
        compare(seq, n, pct, positive)
        for n in SIZES
        for pct in GRID
        for positive in (1, 0)
    ]
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("pred", type=Path)
    main(**vars(ap.parse_args()))
