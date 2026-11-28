"""Compare real injected equal-seam failures with distinct-design gathers at matched observed lengths."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
from audit_seam_ambiguity import load_arm
from compare_visible_repairs import length_relation, pair
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree
from trace_sparse_repairs import by_id


def matched(left, right, band, named):
    if not left or not right:
        return []
    feature = "ordered" if named else "sorted"
    tree = cKDTree([r[feature] for r in right])
    ii, jj, cc = [], [], []
    for i, a in enumerate(left):
        for j in tree.query_ball_point(a[feature], band + 1e-8, p=np.inf):
            b = right[j]
            if a["design"] == b["design"] or (named and a["key"] != b["key"]):
                continue
            dist = max(abs(x - y) for x, y in zip(a[feature], b[feature], strict=True))
            ii.append(i)
            jj.append(j)
            cc.append(1 + dist)
        ii.append(i)
        jj.append(len(right) + i)
        cc.append((len(left) + 1) * (band + 2))
    costs = coo_matrix(
        (cc, (ii, jj)), shape=(len(left), len(right) + len(left))
    ).tocsr()
    rows, cols = min_weight_full_bipartite_matching(costs)
    return [
        (left[i], right[j]) for i, j in zip(rows, cols, strict=True) if j < len(right)
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("records", "traces", "out"):
        ap.add_argument("--" + key, required=True, type=Path)
    ap.add_argument(
        "--arm",
        nargs=2,
        action="append",
        required=True,
        metavar=("NAME", "PREDICTIONS"),
    )
    args = ap.parse_args()
    with args.records.open() as f:
        records = list(map(json.loads, islice(f, 500)))
    ids = {r["id"] for r in records}
    traces = by_id(args.traces)
    if len(ids) != 500 or ids != set(traces):
        raise ValueError("Incomplete validation data")
    arms = {name: load_arm(path, ids) for name, path in args.arm}
    if len(arms) != len(args.arm) or "length" in arms:
        raise ValueError("Prediction names must be distinct from the length baseline")
    ordinary, gathers = [], []
    for r in records:
        gid = r["id"]
        trace = {pair(*s["pair"]): s for s in traces[gid]["seams"]}
        for a, b, _, la, lb in json.loads(r["geometry_text"])["stitches"]:
            key = pair(a, b)
            s = trace[key]
            if s["truth"] == "gather":
                target = gathers
            elif (
                s["truth"] == "seam_equal"
                and s["injected"]
                and s["before_status"] == "fail"
            ):
                target = ordinary
            else:
                continue
            correct = {
                name: preds[gid].get(key) == [s["truth"]]
                for name, preds in arms.items()
            }
            correct["length"] = length_relation(a, b, la, lb)[0] == s["truth"]
            target.append(
                {
                    "id": gid,
                    "design": r["design_id"],
                    "key": key,
                    "correct": correct,
                    "ordered": (la, lb) if tuple(a) == key[0] else (lb, la),
                    "sorted": sorted((la, lb)),
                }
            )
    results = []
    for named in (False, True):
        for band in (1, 3):
            pairs = matched(ordinary, gathers, band, named)
            results.append(
                {
                    "band_mm": band,
                    "named": named,
                    "n_pairs": len(pairs),
                    "designs": len({r["design"] for p in pairs for r in p}),
                    "both_correct": {
                        name: sum(
                            a["correct"][name] and b["correct"][name] for a, b in pairs
                        )
                        for name in (*arms, "length")
                    },
                    "pairs": pairs,
                }
            )
    with args.out.open("x") as f:
        json.dump(
            {
                "failed_injected_equal": len(ordinary),
                "declared_gathers": len(gathers),
                "results": results,
            },
            f,
        )


if __name__ == "__main__":
    main()
