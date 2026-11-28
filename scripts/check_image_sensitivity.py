"""Measure sensitivity to a same-topology donor photograph at fixed input geometry."""

import argparse
import copy
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from trace_sparse_repairs import by_id


def topology(g):
    panels = [
        (p["name"], len(p["verts"]), len(p["edges"]), p.get("ep", []))
        for p in g["panels"]
    ]
    stitches = sorted(pair(a, b) for a, b, *_ in g["stitches"])
    return json.dumps([sorted(panels), stitches]), set(stitches)


def signature(rows):
    if len(rows) != 1:
        return None
    c = rows[0]
    if c[0] == "seam_equal":
        return [c[0]]
    if len(c) != 4 or not isinstance(c[3], (float, int)) or not math.isfinite(c[3]):
        return None
    return [c[0], c[1], c[3]]


def difference(a, b):
    types = {a[0], b[0]}
    if types == {"seam_equal", "gather"}:
        return "equal_gather"
    if types == {"seam_equal", "ease"}:
        return "equal_ease"
    if a[:2] == b[:2] and a[0] == "gather" and abs(a[2] - b[2]) >= 0.15:
        return "gather_ratio"
    return None


def prepare(args):
    rows = by_id(args.records, 500)
    if len(rows) != 500 or len({r["design_id"] for r in rows.values()}) != 500:
        raise ValueError("Expected 500 distinct designs")
    groups = defaultdict(list)
    targets = {}
    for gid, r in rows.items():
        key, visible = topology(json.loads(r["geometry_text"]))
        groups[key].append(gid)
        labels = relations(r["messages"][-1]["content"][0]["text"])
        targets[gid] = {k: signature(labels[k]) for k in visible}
        if len(r["images"]) != 1 or not Path(r["images"][0]).is_file():
            raise ValueError("Missing front render")

    pools = defaultdict(list)
    for group in groups.values():
        for a, b in combinations(sorted(group), 2):
            for k in sorted(targets[a]):
                x, y = targets[a][k], targets[b][k]
                if x is None or y is None:
                    continue
                kind = difference(x, y)
                if kind:
                    rank = hashlib.sha256(
                        json.dumps(["image-swap-v1", a, b, k]).encode()
                    ).digest()
                    pools[kind].append((rank, a, b, k))
    for pool in pools.values():
        pool.sort(reverse=True)
    selected, used = [], set()
    while any(pools.values()):
        for kind in ("equal_gather", "gather_ratio", "equal_ease"):
            pool = pools[kind]
            while pool:
                _, a, b, k = pool.pop()
                if a in used or b in used:
                    continue
                controls = sorted(
                    key
                    for key, v in targets[a].items()
                    if v is not None and v == targets[b][key]
                )
                selected.append(
                    {
                        "kind": kind,
                        "designs": [a, b],
                        "seam": k,
                        "declarations": [targets[a][k], targets[b][k]],
                        "stable_seams": controls,
                    }
                )
                used.update([a, b])
                break

    if not selected:
        raise ValueError("Empty matched roster")
    args.out.mkdir(exist_ok=False)
    with (args.out / "pairs.json").open("x") as f:
        json.dump(selected, f, indent=2)
    for arm in ("own", "swap"):
        with (args.out / f"{arm}.jsonl").open("x") as f:
            for item in selected:
                a, b = item["designs"]
                for gid, donor in [(a, b), (b, a)]:
                    row = copy.deepcopy(rows[gid])
                    images = [
                        p
                        for m in row["messages"]
                        for p in m["content"]
                        if p["type"] == "image"
                    ]
                    if len(images) != 1 or [images[0]["image"]] != row["images"]:
                        raise ValueError("Inconsistent image paths")
                    if arm == "swap":
                        images[0]["image"] = rows[donor]["images"][0]
                        row["images"] = [images[0]["image"]]
                    print(json.dumps(row), file=f)


def decoded(text):
    try:
        return relations(text)
    except (ValueError, KeyError, TypeError, IndexError):
        return {}


def score(args):
    pairs = json.loads((args.study / "pairs.json").read_text())
    ids = [gid for p in pairs for gid in p["designs"]]
    predictions = {}
    for arm in ("own", "swap"):
        records = by_id(args.study / arm / "raw.jsonl")
        if list(records) != ids:
            raise ValueError("Prediction roster differs")
        predictions[arm] = {g: decoded(r["text"]) for g, r in records.items()}
    cases = []
    counts = defaultdict(Counter)
    for p in pairs:
        k = pair(*p["seam"])
        for i, gid in enumerate(p["designs"]):
            rec = {"id": gid, "kind": p["kind"]}
            targets = p["declarations"]
            graphs = [predictions[arm][gid] for arm in ("own", "swap")]
            outputs = [signature(graph.get(k, [])) for graph in graphs]
            counts[p["kind"]]["designs"] += 1
            rec["outputs"] = outputs
            if None in outputs:
                counts[p["kind"]]["unresolved"] += 1
            elif p["kind"] == "gather_ratio":
                if any(v[:2] != targets[i][:2] for v in outputs):
                    counts[p["kind"]]["off_relation_or_orientation"] += 1
                else:
                    toward = abs(outputs[0][2] - targets[1 - i][2]) - abs(
                        outputs[1][2] - targets[1 - i][2]
                    )
                    rec["reduction_in_distance_to_donor_ratio"] = toward
                    counts[p["kind"]][
                        "toward"
                        if toward > 1e-8
                        else "away"
                        if toward < -1e-8
                        else "unchanged_distance"
                    ] += 1
            else:
                counts[p["kind"]]["own_photo_matches_own_type"] += (
                    outputs[0][0] == targets[i][0]
                )
                counts[p["kind"]]["swap_photo_matches_own_type"] += (
                    outputs[1][0] == targets[i][0]
                )
                counts[p["kind"]]["changed_to_donor_type"] += (
                    outputs[0][0] != targets[1 - i][0]
                    and outputs[1][0] == targets[1 - i][0]
                )
            controls = [
                [signature(g.get(pair(*key), [])) for g in graphs]
                for key in p["stable_seams"]
            ]
            counts[p["kind"]]["stable_seams"] += len(controls)
            counts[p["kind"]]["stable_unresolved"] += sum(None in v for v in controls)
            counts[p["kind"]]["stable_type_changed"] += sum(
                a is not None and b is not None and a[0] != b[0] for a, b in controls
            )
            cases.append(rec)
    with (args.study / "sensitivity.json").open("x") as f:
        json.dump({"counts": counts, "cases": cases}, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--records", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("score")
    run.add_argument("--study", type=Path, required=True)
    args = ap.parse_args()
    (prepare if args.action == "prepare" else score)(args)
