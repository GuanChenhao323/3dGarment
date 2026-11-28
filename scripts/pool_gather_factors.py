"""Use agreement among visible segments to refine a repeated predicted gather factor."""

import argparse
import json
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

from ablation_grade import TYPES
from calibrate_seam_residuals import lengths
from compare_visible_repairs import pair
from prepare_recovered_drapes import record_json
from trace_sparse_repairs import by_id

from sewable.core.constraints import GATHER_MIN
from sewable.gen.metrics import constraint_pr
from sewable.gen.schema import text_to_pattern
from sewable.gen.train import target_of


def leave_one_out(obj, sides):
    groups = defaultdict(list)
    counts = Counter()
    for index, c in enumerate(obj["constraints"]):
        if (
            not isinstance(c, list)
            or len(c) < 3
            or c[0] not in ("seam_equal", "ease", "gather")
        ):
            continue
        key = pair(c[1], c[2])
        counts[key] += 1
        if c[0] == "gather" and len(c) == 4 and key in sides:
            la, lb = sides[key] if tuple(c[1]) == key[0] else sides[key][::-1]
            if min(la, lb) > 0 and isfinite(la / lb):
                groups[c[3]].append((index, key, la, lb))
    changes = []
    for old, entries in groups.items():
        unique = [item for item in entries if counts[item[1]] == 1]
        for index, key, _, _ in unique:
            peers = [
                (la, lb) for _, other, la, lb in unique if set(key).isdisjoint(other)
            ]
            if len(peers) < 2:
                continue
            new = round(median(la / lb for la, lb in peers), 3)
            if new < 1.10 or new == old:
                continue
            votes = sum(abs(la / new - lb) <= 1 for la, lb in peers)
            if votes >= 2 and votes * 2 > len(peers):
                obj["constraints"][index][3] = new
                changes.append(
                    {
                        "row": index,
                        "old": old,
                        "new": new,
                        "support": votes,
                        "peers": len(peers),
                    }
                )
    return changes


def refine(record, prediction, policy="majority"):
    try:
        obj = json.loads(prediction)
    except (TypeError, ValueError):
        return prediction, []
    if not isinstance(obj, dict) or not isinstance(obj.get("constraints"), list):
        return prediction, []
    sides = lengths(record)
    if policy == "leave_one_out":
        changes = leave_one_out(obj, sides)
        return (json.dumps(obj) if changes else prediction), changes
    stitches = json.loads(record["geometry_text"])["stitches"]
    used = Counter(tuple(e) for stitch in stitches for e in stitch[:2])
    groups = defaultdict(list)
    declared = Counter()
    for c in obj["constraints"]:
        if (
            not isinstance(c, list)
            or len(c) < 3
            or c[0] not in ("seam_equal", "ease", "gather")
        ):
            continue
        try:
            k = pair(c[1], c[2])
            if k not in sides:
                continue
            declared[k] += 1
            if c[0] != "gather" or len(c) != 4 or not all(used[e] == 1 for e in k):
                continue
            a, b = map(tuple, c[1:3])
            la, lb = sides[k] if k[0] == a else sides[k][::-1]
            factor = float(c[3])
            if (
                a[0] != b[0]
                and min(la, lb) > 0
                and isfinite(factor)
                and factor >= 1 + GATHER_MIN
            ):
                groups[a[0], b[0], factor].append((c, la, lb, k))
        except (TypeError, ValueError, IndexError):
            continue
    changes = []
    for (a, b, old), group in groups.items():
        if len(group) < 3 or any(declared[k] != 1 for _, _, _, k in group):
            continue
        new = round(median(la / lb for _, la, lb, _ in group), 3)
        if new < 1 + GATHER_MIN or not isfinite(new):
            continue
        votes = [
            sum(abs(la / r - lb) <= 3 for _, la, lb, _ in group) for r in (old, new)
        ]
        if votes[0] * 2 >= len(group) or votes[1] * 2 <= len(group):
            continue
        if policy == "localized":
            residuals = [
                (abs(la / old - lb), abs(la / new - lb)) for _, la, lb, _ in group
            ]
            tight = sum(after <= 1 for _, after in residuals)
            isolated = any(before <= 1 and after > 3 for before, after in residuals)
            if tight * 2 <= len(group) or not isolated:
                continue
        for c, _, _, _ in group:
            c[3] = new
        changes.append(
            {
                "panels": [a, b],
                "old": old,
                "new": new,
                "votes": votes,
                "segments": len(group),
            }
        )
    return (json.dumps(obj) if changes else prediction), changes


def full_matches(text, record, reference):
    _, graph, _ = text_to_pattern(text, geometry_text=record["geometry_text"])
    return {g for _, g in constraint_pr(graph, reference, types=TYPES)["matches"]}


def run(a):
    records, predictions = by_id(a.records, a.limit), by_id(a.predictions)
    if records.keys() != predictions.keys() or len(records) != a.limit:
        raise ValueError("Different evaluation cohort")
    audit, lines = [], []
    for gid, row in records.items():
        pred = predictions[gid]
        updated, changes = refine(row, pred["text"], a.policy)
        if changes:
            _, true, _ = text_to_pattern(
                target_of(row), geometry_text=row["geometry_text"]
            )
            old = full_matches(pred["text"], row, true)
            new = full_matches(updated, row, true)
            audit.append(
                {
                    "id": gid,
                    "groups": changes,
                    "gains": sorted(new - old),
                    "losses": sorted(old - new),
                }
            )
        lines.append(json.dumps({**pred, "text": updated}, ensure_ascii=False) + "\n")
    a.out.mkdir(parents=True, exist_ok=True)
    raw = a.out / "raw.jsonl"
    content = "".join(lines)
    if raw.exists():
        if raw.read_text() != content:
            raise ValueError("Existing adjusted predictions differ")
    else:
        with raw.open("x") as f:
            f.write(content)
    record_json(a.out / "changes.json", audit)
    print(
        len(audit),
        sum(len(r["gains"]) for r in audit),
        sum(len(r["losses"]) for r in audit),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("records", "predictions", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--policy",
        choices=("majority", "localized", "leave_one_out"),
        default="majority",
    )
    p.add_argument("--limit", type=int, default=500)
    run(p.parse_args())
