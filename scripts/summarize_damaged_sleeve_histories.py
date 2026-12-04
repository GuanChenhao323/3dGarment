"""Audit four received states per design and score preservation of true unilateral gathering."""

import argparse
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

from summarize_complete_published_frozen import read
from trace_sleeve_decisions_to_edits import save

MASKS = ("00", "01", "10", "11")
METHODS = (
    "receipt",
    "count_left",
    "count_right",
    "declared_mirror",
    "declared_local",
    "measured_local",
    "declared_template",
)


def run(a):
    data = defaultdict(dict)
    for r in read(a.actions):
        group = data[int(r["rank"]), r["enrollment"]]
        key = r["received"], r["source"], r["method"]
        if key in group or int(r["repair"]) * int(r["edit"]) != int(r["joint"]):
            raise ValueError("Duplicate or inconsistent grade")
        group[key] = r
    out = []
    buckets = defaultdict(list)
    for (n, h), d in sorted(data.items()):
        pairs = [
            (x, y)
            for x in MASKS
            for y in MASKS
            if sum(i != j for i, j in zip(x, y, strict=True)) <= 1
        ]
        if set(d) != {(x, y, m) for x, y in pairs for m in METHODS}:
            raise ValueError("Incomplete binary sleeve grid")
        edges = set()
        certified = 0
        for x in MASKS:
            orig = [y for xx, y in pairs if xx == x]
            ref = d[x, orig[0], "receipt"]
            for y, m in product(orig, METHODS):
                if any(
                    d[x, y, m][k] != ref[k]
                    for k in (
                        "same_flat",
                        "same_full_cad",
                        "common_cap_lower_mm",
                        "cap_certificate",
                    )
                ):
                    raise ValueError("Inconsistent shared-receipt certificate")
            if ref["cap_certificate"] == "1":
                if not (
                    int(ref["same_flat"]) and float(ref["common_cap_lower_mm"]) > 3
                ):
                    raise ValueError("Invalid three-way separation")
                certified += 1
                edges.update(tuple(sorted(pair)) for pair in combinations(orig, 2))
                if sum(int(d[x, y, "receipt"]["repair"]) for y in orig) > 1:
                    raise ValueError("One common repair passed incompatible sources")
        result = {
            "rank": n,
            "enrollment": h,
            "certified_triples": certified,
            "certified_pairs": len(edges),
            "four_pre_damage_symbols_required": int(len(edges) == 6),
        }
        for m in METHODS:
            for subset, group in (
                ("all", [d[x, y, m] for x, y in pairs]),
                ("intact", [d[x, y, m] for x, y in pairs if x == y]),
                (
                    "damaged_asymmetric",
                    [d[x, y, m] for x, y in pairs if y in ("01", "10") and x != y],
                ),
                (
                    "missing_plain",
                    [d[x, y, m] for x, y in pairs if y in ("01", "10") and x == "11"],
                ),
                (
                    "missing_gather",
                    [d[x, y, m] for x, y in pairs if y in ("01", "10") and x == "00"],
                ),
            ):
                buckets[subset, m].append(group)
                if subset == "all":
                    result[m] = int(all(v["joint"] == "1" for v in group))
        out.append(result)
    save(a.certificates, out)
    results = []
    for (subset, m), groups in sorted(buckets.items()):
        flat = [x for g in groups for x in g]
        results.append(
            {
                "subset": subset,
                "method": m,
                "designs": len(groups),
                "receipts": len(flat),
                "all_per_design": sum(
                    all(r["joint"] == "1" for r in g) for g in groups
                ),
                "repair": sum(int(r["repair"]) for r in flat),
                "edit": sum(int(r["edit"]) for r in flat),
                "joint": sum(int(r["joint"]) for r in flat),
            }
        )
    save(a.summary, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("actions", "certificates", "summary"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
