"""Revise numeric gathers using other stitches of the same garment.

The model's identical predicted factors nominate groups. A strict majority of the
other disjoint edge pairs must support their median in directed seam-line mm.
Inference reads only model outputs, garment IDs and the shown stitch lengths.
"""

import argparse
from collections import Counter, defaultdict
from itertools import islice
import json
from math import isfinite
from pathlib import Path
from statistics import median


def adjust(graph, stitches, tolerance_mm):
    lengths = {}
    for a, b, _, la, lb in stitches:
        a, b = tuple(a), tuple(b)
        if (a, b) in lengths:
            raise ValueError("Repeated input stitch")
        lengths[a, b] = float(la), float(lb)
        lengths[b, a] = float(lb), float(la)
    groups = defaultdict(list)
    occurrences = Counter()
    for idx, row in enumerate(graph["constraints"]):
        if row[0] not in ("gather", "ease", "seam_equal"):
            continue
        a, b = tuple(row[1]), tuple(row[2])
        occurrences[frozenset((a, b))] += 1
        if row[0] != "gather" or (a, b) not in lengths:
            continue
        la, lb = lengths[a, b]
        if min(la, lb) > 0 and isfinite(la / lb):
            groups[row[3]].append((idx, frozenset((a, b)), la, lb))
    changes = []
    for predicted, group in groups.items():
        # A malformed duplicate may not vote twice or become a calibration target.
        group = [entry for entry in group if occurrences[entry[1]] == 1]
        for idx, refs, la, lb in group:
            peers = [(i, edges, long, short) for i, edges, long, short in group if refs.isdisjoint(edges)]
            if len(peers) < 2:
                continue
            ratio = round(median(long / short for _, _, long, short in peers), 3)
            if ratio < 1.10 or ratio == predicted:
                continue
            support = [i for i, _, long, short in peers if abs(long / ratio - short) <= tolerance_mm]
            if len(support) < 2 or len(support) <= len(peers) / 2:
                continue
            graph["constraints"][idx][3] = ratio
            changes.append(
                {
                    "row": idx,
                    "pair": graph["constraints"][idx][1:3],
                    "original": predicted,
                    "new": ratio,
                    "peer_count": len(peers),
                    "support_rows": support,
                }
            )
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "predictions", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--tolerance-mm", type=float, default=1.0)
    args = parser.parse_args()
    if not isfinite(args.tolerance_mm) or args.tolerance_mm <= 0:
        parser.error("Peer tolerance must be finite and positive")
    with args.predictions.open() as stream:
        preds = list(map(json.loads, stream))
    indexed = {r["id"]: r for r in preds}
    if len(indexed) != len(preds):
        raise ValueError("Repeated model prediction ID")
    seen = set()
    counts = Counter()
    with args.records.open() as stream, args.out.open("x") as out:
        for record in map(json.loads, islice(stream, args.limit)):
            gid = record["id"]
            if gid in seen:
                raise ValueError("Repeated input ID")
            seen.add(gid)
            raw = indexed[gid]
            try:
                graph = json.loads(raw["text"])
                changes = adjust(graph, json.loads(record["geometry_text"])["stitches"], args.tolerance_mm)
            except (ValueError, TypeError, KeyError, IndexError) as error:
                result = dict(raw, peer_error=str(error), peer_changes=[])
                counts["unprocessed"] += 1
            else:
                result = dict(
                    raw,
                    text=json.dumps(graph, separators=(",", ":")) if changes else raw["text"],
                    peer_changes=changes,
                )
                counts["changes"] += len(changes)
                counts["changed_garments"] += bool(changes)
            print(json.dumps(result), file=out)
    if len(seen) != args.limit:
        raise ValueError("Incomplete validation records")
    print(json.dumps({"n": len(seen), **counts}))


if __name__ == "__main__":
    main()
