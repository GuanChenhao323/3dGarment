"""Count garment-level paired outcomes, keeping missing predictions and both receipt directions visible."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def read(p):
    with p.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize(files):
    groups = defaultdict(dict)
    for label, path in files:
        for row in read(path):
            name = f"{label}/{row['method']}"
            arm = row["arm"]
            key = int(row["rank"])
            if key in groups[name, arm]:
                raise ValueError("Duplicate score per garment and receipt")
            groups[name, arm][key] = row
    if not groups or any(
        (m, arm) not in groups for m, _ in groups for arm in ("plain", "both_1.50")
    ):
        raise ValueError("Both receipt interventions are required")
    first = next(iter(groups.values()))
    roster = {n: r["source_mask"] for n, r in first.items()}
    results = []
    for (method, arm), rows in sorted(groups.items()):
        if {n: r["source_mask"] for n, r in rows.items()} != roster:
            raise ValueError("Different garments or incomplete methods")
        other = groups[method, "plain" if arm == "both_1.50" else "both_1.50"]
        joint = lambda row: int(row["joint"])
        intersection = sum(
            float(x["intersection_mm2"])
            for x in rows.values()
            if x.get("intersection_mm2")
        )
        union = sum(float(x["union_mm2"]) for x in rows.values() if x.get("union_mm2"))
        repair_mm = [float(r["repair_mm"]) for r in rows.values() if r["repair_mm"]]
        results.append(
            dict(
                method=method,
                arm=arm,
                designs=len(rows),
                returned=sum(
                    int(r.get("returned", bool(r["selected"]))) for r in rows.values()
                ),
                exact=sum(int(r["exact"]) for r in rows.values()),
                false_gathers=sum(
                    a == "1" and b == "0"
                    for r in rows.values()
                    for a, b in zip(r["selected"], r["source_mask"])
                ),
                missed_gathers=sum(
                    a == "0" and b == "1"
                    for r in rows.values()
                    for a, b in zip(r["selected"], r["source_mask"])
                ),
                repair=sum(int(r["repair"]) for r in rows.values()),
                edit=sum(int(r["edit"]) for r in rows.values()),
                joint=sum(joint(r) for r in rows.values()),
                both_receipts=sum(joint(r) * joint(other[n]) for n, r in rows.items()),
                queries=sum(
                    int(r.get("query", method.startswith("record/"))) for r in rows.values()
                ),
                wire_bytes=sum(int(r.get("bytes", 0)) for r in rows.values()),
                median_scored_repair_mm=median(repair_mm) if repair_mm else None,
                micro_iou=intersection / union if union else None,
                unexpected_unqueried_failures=(
                    sum(
                        1
                        for r in rows.values()
                        if r.get("query") == "0" and not joint(r)
                    )
                    if "query" in next(iter(rows.values()))
                    else None
                ),
            )
        )
    for x in results:
        if not x["method"].startswith("query/"):
            x["uniform_queries_expected_joint"] = None
            continue
        bounds = [groups["query/" + name, x["arm"]] for name in ("never", "always")]
        base, all_read = (sum(int(r["joint"]) for r in b.values()) for b in bounds)
        x["uniform_queries_expected_joint"] = (
            base + (all_read - base) * x["queries"] / x["designs"]
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--source", action="append", nargs=2, metavar=("LABEL", "CSV"), required=True
    )
    a = p.parse_args()
    results = summarize([(name, Path(path)) for name, path in a.source])
    with a.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
