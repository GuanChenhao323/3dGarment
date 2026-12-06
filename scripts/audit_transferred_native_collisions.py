"""Check which certified incompatible histories collide under a transferred source record."""

import argparse
import csv
import itertools
from collections import Counter, defaultdict
from pathlib import Path

from test_branch_native_budget import codec, encode, layouts
from test_target_calibrated_native_budget import grid_layout
from test_published_single_gather_edits import atomic_table


def run(table, output, target_calibration):
    groups = defaultdict(list)
    with table.open(newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["group"], int(row["rank"])].append(row)
    if set(groups) != {("initial", 1), ("followup", 2), ("followup", 5)}:
        raise ValueError("Unexpected native grids")
    donor = groups["followup", 5]
    records = []
    for (group, rank), rows in groups.items():
        grid = sorted({float(row["length"]) for row in rows})
        keys = {
            (int(row["source_edition"]), row["side"], int(row["index"])) for row in rows
        }
        if (
            len(grid) != 17
            or len(rows) != 68
            or keys != set(itertools.product((0, 1), ("left", "right"), range(17)))
        ):
            raise ValueError("Incomplete target grid")
        witness = [row for row in rows if row["clique_member"] == "1"]
        if len(witness) != int(rows[0]["lower_symbols"]):
            raise ValueError("Incomplete incompatibility witness")
        methods = (
            ("shaped6", "joint6")
            if target_calibration
            else ("uniform6", "shaped6", "joint6", "uniform8")
        )
        for method in methods:
            codes = []
            for ed in (0, 1):
                source, start = layouts(donor, ed)
                fraction = (start - source[0]) / (source[-1] - source[0])
                split = (
                    start
                    if rows is donor
                    else grid[0] + fraction * (grid[-1] - grid[0])
                )
                if target_calibration:
                    _, split = grid_layout(rows, ed)
                if method != "uniform8":
                    library = codec(method, grid, split)
                for r in witness:
                    if int(r["source_edition"]) != ed:
                        continue
                    code = (
                        int(r["packed_value"])
                        if method == "uniform8"
                        else encode(
                            method, library, r["side"], ed, float(r["length"]), split
                        )[0]
                    )
                    codes.append((r, code))
            hits = Counter(code for _, code in codes)
            forced = len(witness) - len(hits)
            for row, code in codes:
                records.append(
                    {
                        "group": group,
                        "rank": rank,
                        "method": method,
                        "edition": row["source_edition"],
                        "side": row["side"],
                        "index": row["index"],
                        "wire": code,
                        "histories_on_wire": hits[code],
                        "witness_size": len(witness),
                        "forced_failures": forced,
                        "max_grid_passes": len(rows) - forced,
                    }
                )
    atomic_table(output, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("grid", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--target-calibration", action="store_true")
    a = p.parse_args()
    run(a.grid, a.output, a.target_calibration)
