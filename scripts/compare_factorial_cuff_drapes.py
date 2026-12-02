"""Score the same cut/pose substitutions against two new and two earlier target starts."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

from replicate_cuff_edit_placement import ORACLE_PARTS
from score_released_routed_seams import curve_distance
from trace_mirror_drape_changes import curves


def records(directory, arm):
    with (directory.parent / "summary.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["rank"] == directory.name and r["arm"] == arm
        ]
    if not rows:
        raise ValueError("Unfinished design or missing arm")
    if any(r["failure"] for r in rows):
        return None
    (status,) = {(r["static"], r["body_contacts"], r["self_contacts"]) for r in rows}
    lines = {k: v[1] for k, v in curves(directory, arm).items()}
    if len(lines) != 4:
        raise ValueError("Incomplete upper seams")
    return lines, status


def compare(root, previous, ranks):
    protocols = [
        json.loads((p / "protocol.json").read_bytes()) for p in (root, previous)
    ]
    for k in ("source", "multiplier", "candidate_repeats"):
        if protocols[0][k] != protocols[1][k]:
            raise ValueError("Different edit registration")
    for rank in ranks:
        controls = {}
        stamp = None
        for group, path in (("current", root), ("earlier", previous)):
            folder = path / str(rank)
            for arm in ("repeat", "repeat2"):
                info = json.loads((folder / arm / "inputs.json").read_bytes())
                (inp,) = (folder / "inputs" / arm).glob("*.json")
                spec = json.loads(inp.read_bytes())
                spec["pattern"]["stitches"].sort(
                    key=lambda v: json.dumps(v, sort_keys=True)
                )
                common = ({k: info[k] for k in ("system", "texture", "config")}, spec)
                if stamp is not None and stamp != common:
                    raise ValueError(
                        "Different native target or simulator configuration"
                    )
                stamp = common
                controls[group + "_" + arm] = records(folder, arm)

        def dist(a, b):
            return mean(curve_distance(a[k], b[k]) for k in a)

        for a, b in combinations(controls, 2):
            if controls[a] is not None and controls[b] is not None:
                yield {
                    "rank": rank,
                    "arm": a,
                    "reference": b,
                    "upper_mm": dist(controls[a][0], controls[b][0]),
                    "kind": "target_pair",
                }
        for method in ORACLE_PARTS:
            for arm in (method, method + "_repeat"):
                candidate = records(root / str(rank), arm)
                for ref, target in controls.items():
                    fields = {
                        "rank": rank,
                        "arm": arm,
                        "reference": ref,
                        "kind": "candidate",
                    }
                    if candidate is None or target is None:
                        yield {**fields, "failure": "missing_curve_or_run"}
                        continue
                    lines, (static, body, self_contacts) = candidate
                    yield {
                        **fields,
                        "static": static,
                        "body_contacts": body,
                        "self_contacts": self_contacts,
                        "upper_mm": dist(lines, target[0]),
                    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "earlier", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("ranks", nargs="+", type=int, choices=(101, 112, 126))
    a = p.parse_args()
    rows = list(compare(a.root, a.earlier, a.ranks))
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
