"""Audit the three repairs of each mixed sleeve receipt, including intentionally unequal sleeves."""

import argparse
from collections import defaultdict
from pathlib import Path

from summarize_complete_published_frozen import read
from trace_sleeve_decisions_to_edits import save

STATES = ("both_plain", "both_gather", "one_gather")
METHODS = (*STATES, "overall_class", "declared_sides", "source_ruler_sides")
BOUNDS = (
    "both_plain_both_gather_mm",
    "both_plain_one_gather_mm",
    "both_gather_one_gather_mm",
)


def run(a):
    rows = read(a.input)
    data = defaultdict(dict)
    for r in rows:
        k = int(r["rank"]), r["enrollment"]
        u = r["fuller_side"], r["history"], r["method"]
        if u in data[k] or int(r["joint"]) != int(r["repair"]) * int(r["edit"]):
            raise ValueError("Invalid action score")
        data[k][u] = r
    expected = {(s, h, m) for s in ("left", "right") for h in STATES for m in METHODS}
    summary = defaultdict(list)
    certs = []
    for (rank, h), d in sorted(data.items()):
        if set(d) != expected:
            raise ValueError("Missing history or action")
        proofs = []
        for side in ("left", "right"):
            base = d[side, "one_gather", "one_gather"]
            cert = int(base["same_flat"]) and min(float(base[b]) for b in BOUNDS) > 3
            for hist in STATES:
                for m in METHODS:
                    r = d[side, hist, m]
                    if any(
                        r[k] != base[k]
                        for k in (*BOUNDS, "same_flat", "same_full_cad", "available")
                    ) or int(r["cap_certificate"]) != int(cert):
                        raise ValueError("Inconsistent three-history certificate")
                    control = d[side, hist, r["action"]]
                    if any(r[k] != control[k] for k in ("repair", "edit", "joint")):
                        raise ValueError(
                            "Selected action does not reproduce the stored repair"
                        )
            if cert and any(
                sum(int(d[side, h, m]["repair"]) for h in STATES) > 1 for m in STATES
            ):
                raise ValueError("A common repair violates the cap-length certificate")
            proofs.append(base)
        certified = all(r["cap_certificate"] == "1" for r in proofs)
        row = {
            "rank": rank,
            "enrollment": h,
            "both_orientations_identical": int(
                all(r["same_flat"] == "1" for r in proofs)
            ),
            "cap_certified": int(certified),
            "min_pair_bound_mm": min(float(r[k]) for r in proofs for k in BOUNDS),
        }
        for method in METHODS:
            group = [d[s, hist, method] for s in ("left", "right") for hist in STATES]
            row[method] = int(all(r["joint"] == "1" for r in group))
            for subset in ("all", "certified" if certified else "uncertified"):
                summary[subset, method].append(group)
        certs.append(row)
    out = []
    for (subset, method), groups in sorted(summary.items()):
        flat = [r for g in groups for r in g]
        out.append(
            {
                "subset": subset,
                "method": method,
                "designs": len(groups),
                "receipts": len(flat),
                "passed_all_six": sum(
                    all(r["joint"] == "1" for r in g) for g in groups
                ),
                "joint": sum(int(r["joint"]) for r in flat),
                "intact_asym_joint": sum(
                    int(r["joint"]) for r in flat if r["history"] == "one_gather"
                ),
                "intact_asym_receipts": sum(r["history"] == "one_gather" for r in flat),
            }
        )
    save(a.certificates, certs)
    save(a.summary, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "certificates", "summary"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
