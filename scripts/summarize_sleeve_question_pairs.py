"""Check paired native executions and certify when any fixed one-bit source code collides."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from summarize_complete_published_frozen import read
from trace_sleeve_decisions_to_edits import save

EDGES = {
    "below": (1.04, 1.08),
    "triangle_ac": (1.04, 1.16),
    "triangle_bc": (1.08, 1.16),
}
PAIRS = set(EDGES) | {"mixed", "across", "above"}
METHODS = {
    "received",
    "conditional_class",
    "class_order",
    "fixed_bit",
    "adaptive_bit",
    "known_ratio",
    "measured_adaptive",
    "measured_1bit",
    "measured_2bit",
    "measured_4bit",
}


def summarize(a):
    cap_rows = read(a.caps)
    caps = {
        (
            int(r["rank"]),
            r["enrollment"],
            float(r["low_q"]),
            float(r["high_q"]),
            r["fuller_side"],
        ): r
        for r in cap_rows
    }
    if len(caps) != len(cap_rows):
        raise ValueError("Duplicated cap certificate")
    rows = read(a.scores)
    groups = defaultdict(dict)
    for r in rows:
        key = (int(r["rank"]), r["enrollment"])
        index = (r["pair"], r["fuller_side"], r["origin"], r["method"])
        if index in groups[key] or int(r["joint"]) != int(r["repair"]) * int(r["edit"]):
            raise ValueError("Repeated receipt or invalid joint score")
        groups[key][index] = r
    expected = {
        (p, s, o, m)
        for p in PAIRS
        for s in ("left", "right")
        for o in ("low", "high")
        for m in METHODS
    }
    certificates = []
    summaries = defaultdict(list)
    for (rank, enrollment), data in sorted(groups.items()):
        if set(data) != expected:
            raise ValueError("Incomplete design")
        certified_edges = {}
        for pair in sorted(PAIRS):
            flat = []
            separated = []
            for side in ("left", "right"):
                rec = [data[pair, side, o, "received"] for o in ("low", "high")]
                same = all(r["same_flat"] == "1" and r["available"] == "1" for r in rec)
                flat.append(same)
                if (
                    pair in EDGES
                    and tuple(float(r["source_q"]) for r in rec) != EDGES[pair]
                ):
                    raise ValueError("Triangle sources differ across pairs")
                # Either the repair or the edit suffices to contradict joint success.
                conflict = max(
                    float(rec[0][k] or 0)
                    for k in ("repair_rigid_lower_mm", "edit_rigid_lower_mm")
                )
                if pair in EDGES:
                    proof = caps[(rank, enrollment) + EDGES[pair] + (side,)]
                    if (proof["exact_flat"] == "1") != same or proof[
                        "available"
                    ] != rec[0]["available"]:
                        raise ValueError(
                            "Independent flat-paper reconstruction disagrees"
                        )
                    gap = float(proof["common_cap_lower_mm"])
                    if abs(2 * gap - float(proof["cap_target_gap_mm"])) > 1e-8:
                        raise ValueError("Inconsistent cap-length certificate")
                    conflict = max(conflict, gap)
                separated.append(conflict)
                if same:
                    for m in METHODS:
                        lo, hi = (data[pair, side, o, m] for o in ("low", "high"))
                        if any(lo[k] != hi[k] for k in ("left_ratio", "right_ratio")):
                            raise ValueError(
                                "Unequal measurements for identical records"
                            )
                        if m == "received" or (
                            pair in EDGES and m in {"conditional_class", "class_order"}
                        ):
                            if (lo["chosen"], lo["selected"]) != (
                                hi["chosen"],
                                hi["selected"],
                            ):
                                raise ValueError(
                                    "Equal source information leads to different choices"
                                )
                            if conflict > 3 and lo["joint"] == hi["joint"] == "1":
                                raise ValueError("Equal input violates lower bound")
            if pair in EDGES:
                certified_edges[pair] = min(separated) if all(flat) else 0.0
            for method in METHODS:
                case = [
                    data[pair, s, o, method]
                    for s in ("left", "right")
                    for o in ("low", "high")
                ]
                for subset in ("all", "exact_flat" if all(flat) else "other"):
                    summaries[pair, subset, method].append(case)
        # A triangle requires at least three source symbols even if the encoder
        # depends on the design and the decoder is separately tailored to each pair.
        tri = min(certified_edges.values()) > 3
        certificate = dict(
            rank=rank,
            enrollment=enrollment,
            **{p + "_bound_mm": certified_edges[p] for p in EDGES},
            triangle_certified=int(tri),
        )
        for method in sorted(METHODS):
            certificate[method] = int(
                all(
                    data[p, s, o, method]["joint"] == "1"
                    for p in EDGES
                    for s in ("left", "right")
                    for o in ("low", "high")
                )
            )
        certificates.append(certificate)
    expected_pairs = set(combinations((1.04, 1.08, 1.16), 2))
    if set(EDGES.values()) != expected_pairs:
        raise ValueError("Incomplete triangle graph")
    save(a.certificates, certificates)
    out = []
    for (p, sub, m), cases in sorted(summaries.items()):
        flat = [r for rs in cases for r in rs]
        out.append(
            {
                "pair": p,
                "subset": sub,
                "method": m,
                "designs": len(cases),
                "receipts": len(flat),
                "source_bits": None
                if m == "known_ratio"
                else sum(int(r["source_bits"] or 0) for r in flat),
                "all_repairs": sum(all(r["repair"] == "1" for r in rs) for rs in cases),
                "all_edits": sum(all(r["edit"] == "1" for r in rs) for rs in cases),
                "all_joint": sum(all(r["joint"] == "1" for r in rs) for rs in cases),
                "receipt_joint": sum(int(r["joint"]) for r in flat),
            }
        )
    save(a.summary, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("scores", "caps", "certificates", "summary"):
        p.add_argument(key, type=Path)
    summarize(p.parse_args())
