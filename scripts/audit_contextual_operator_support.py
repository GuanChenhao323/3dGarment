"""Check whether training programs support the direction of a registered gather proposal."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from compare_visible_repairs import length_relation
from evaluate_contextual_seam_lengths import borderline, geometry, grade, selected_rows
from prepare_recovered_drapes import record_json
from trace_sparse_repairs import by_id


def directed_label(c, edges):
    return c[0] if c[0] == "seam_equal" else f"{c[0]}:{edges.index(tuple(c[1]))}"


def donors(values, target, cols, limit=15):
    # Hide the entire target seam from neighbor selection. Include all ties at the cutoff.
    keep = np.ones(len(target), dtype=bool)
    keep[list(cols)] = False
    context = values[:, keep]
    diff = (context - target[keep]) / context.std(axis=0).clip(1.0)
    distances = np.square(diff).sum(axis=1)
    rank = min(len(distances), limit) - 1
    return distances <= np.partition(distances, rank)[rank]


def run(a):
    requests, queries, forbidden = defaultdict(set), [], set()
    for arm, registry in a.arm or ():
        base = Path(registry)
        protocol = json.loads((base / "protocol.json").read_text())
        path = base / "records.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != protocol["records_sha256"]:
            raise ValueError("Registered input bytes changed")
        rows = by_id(path)
        if list(rows) != protocol["candidates"]:
            raise ValueError("Registry order differs")
        for gid, row in rows.items():
            if row["split"] != "val":
                raise ValueError("Expected a validation input")
            forbidden.add(row["design_id"])
            layout, edges, lengths, stitches = geometry(row)
            labels = relations(row["messages"][-1]["content"][0]["text"])
            for proposal in protocol["proposals"][gid]:
                pair = tuple(map(tuple, proposal["edges"]))
                cols = tuple(edges.index(e) for e in pair)
                if cols not in stitches:
                    raise ValueError("Proposal outside observed stitches")
                (truth,) = labels[pair]
                requests[layout].add(pair)
                queries.append(
                    (
                        arm,
                        gid,
                        layout,
                        pair,
                        cols,
                        lengths,
                        proposal["after"],
                        truth,
                        None,
                    )
                )

    populations = {}
    for arm, trace, records, roster in a.compare or ():
        rows = (
            by_id(Path(records), 500)
            if roster == "first500"
            else selected_rows(
                records, None, set(json.loads(Path(roster).read_text())["ids"])
            )
        )
        ids = list(rows)
        geometries = {gid: geometry(row) for gid, row in rows.items()}
        if any(row["split"] != "val" for row in rows.values()):
            raise ValueError("Expected validation inputs")
        forbidden.update(row["design_id"] for row in rows.values())
        populations[arm] = ids
        seams = json.loads(Path(trace).read_text())["seams"]
        seen_pairs = set()
        for seam in seams:
            gid = seam["id"]
            layout, edges, lengths, pairs = geometries[gid]
            pair = tuple(map(tuple, seam["edge_pair"]))
            cols = tuple(edges.index(e) for e in pair)
            if (
                (gid, cols) in seen_pairs
                or cols not in pairs
                or not borderline(lengths, cols)
            ):
                raise ValueError("Duplicate or invalid seam trace")
            seen_pairs.add((gid, cols))
            if not np.array_equal(lengths[list(cols)], seam["observed"]):
                raise ValueError("Trace and input disagree")
            raw, before = seam["raw"], seam["original"]
            if raw != length_relation(*map(list, pair), *lengths[list(cols)]):
                raise ValueError("Observed relation differs")
            if raw[0] == "ease" and before and raw[:3] == before[:3]:
                requests[layout].add(pair)
                proposed = ["gather", *before[1:3]]
                queries.append(
                    (
                        arm,
                        gid,
                        layout,
                        pair,
                        cols,
                        lengths,
                        proposed,
                        seam["true"],
                        seam,
                    )
                )
        expected = sum(
            1
            for _, _, v, pairs in geometries.values()
            for cols in pairs
            if borderline(v, cols)
        )
        if len(seen_pairs) != expected:
            raise ValueError("Incomplete borderline seam trace")

    seen, bank = set(), defaultdict(list)
    with a.train.open() as f:
        for row in map(json.loads, islice(f, 16000)):
            design = row["design_id"]
            if (
                row["split"] != "train"
                or row["meta"].get("perturb_geometry")
                or design in forbidden
            ):
                raise ValueError("Expected disjoint clean training inputs")
            if "__default_body__" not in row["id"] or design in seen:
                continue
            seen.add(design)
            layout, _, lengths, _ = geometry(row)
            if layout not in requests:
                continue
            labels = relations(row["messages"][-1]["content"][0]["text"])
            for pair in requests[layout]:
                # An ambiguous donor counts against unanimous support.
                c = labels[pair][0] if len(labels[pair]) == 1 else None
                label = directed_label(c, pair) if c else "unknown"
                bank[layout, pair].append(
                    (lengths, label, c[3] if c and c[0] == "gather" else np.nan)
                )

    audit = []
    paired = defaultdict(lambda: defaultdict(Counter))
    eligible = Counter()
    interventions = defaultdict(list)
    for arm, gid, layout, pair, cols, target, proposed, truth, seam in queries:
        entries = bank[layout, pair]
        full, near = Counter(), Counter()
        if entries:
            x, labels, factors = zip(*entries, strict=True)
            full.update(labels)
            nearest = donors(np.array(x), target, cols)
            near.update(np.asarray(labels)[nearest].tolist())
        label = directed_label(proposed, pair)
        if seam:
            eligible[arm] += 1
            local = seam["updated"]
            geometry_support = local and local[:3] == proposed[:3]
            uniform = len(entries) >= 15 and full[label] == len(entries)
            nearby = len(entries) >= 15 and near[label] == sum(near.values())
            candidates = {}
            if uniform:
                candidates["topology"] = proposed + [float(np.median(factors))]
                interventions[arm].append(
                    {
                        "id": gid,
                        "edges": list(map(list, pair)),
                        "before": seam["raw"],
                        "after": candidates["topology"],
                    }
                )
            if nearby:
                candidates["neighbors"] = proposed + [
                    float(np.median(np.asarray(factors)[nearest]))
                ]
            if geometry_support:
                candidates["geometry"] = local
                if uniform:
                    candidates["geometry_and_topology"] = local
                if nearby:
                    candidates["geometry_and_neighbors"] = local
            before = grade(seam["original"], truth)
            for policy, c in candidates.items():
                tally = paired[arm, policy][gid]
                tally["applied"] += 1
                tally["true_direction"] += int(label == directed_label(truth, pair))
                tally["false_gather"] += int(truth[0] != "gather")
                tally["gains"] += int(grade(c, truth) and not before)
                tally["losses"] += int(before and not grade(c, truth))
            continue
        audit.append(
            {
                "arm": arm,
                "id": gid,
                "edges": list(map(list, pair)),
                "proposed": directed_label(proposed, pair),
                "true": directed_label(truth, pair),
                "topology": dict(full),
                "masked_neighbors": dict(near),
            }
        )
    comparisons = {}
    for arm, ids in populations.items():
        results = {}
        for policy in (
            "geometry",
            "topology",
            "neighbors",
            "geometry_and_topology",
            "geometry_and_neighbors",
        ):
            counts = paired[arm, policy]
            total = Counter()
            for row in counts.values():
                total.update(row)
            net = np.array([counts[i]["gains"] - counts[i]["losses"] for i in ids])
            rng = np.random.default_rng(2307)
            sample = (
                net[rng.integers(len(ids), size=(4000, len(ids)))].mean(axis=1) * 100
            )
            results[policy] = {
                **dict(total),
                "net_per_100": float(net.mean() * 100),
                "interval": np.quantile(sample, [0.025, 0.975]).tolist(),
            }
        comparisons[arm] = {
            "garments": len(ids),
            "eligible_seams": eligible[arm],
            "policies": results,
        }
    result = {"training_designs": len(seen), "nearest_designs": 15, "seams": audit}
    if comparisons:
        result["comparisons"] = comparisons
    record_json(a.out, result)
    if a.topology_evidence:
        a.topology_evidence.mkdir(exist_ok=True, parents=True)
        for arm in populations:
            record_json(
                a.topology_evidence / (arm + ".json"),
                {"policy": "unanimous-construction-v1", "changes": interventions[arm]},
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--arm", nargs=2, action="append", metavar=("NAME", "REGISTRY"))
    parser.add_argument(
        "--compare",
        nargs=4,
        action="append",
        metavar=("NAME", "TRACE", "RECORDS", "ROSTER"),
    )
    parser.add_argument("--topology-evidence", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (args.arm or args.compare):
        parser.error("Supply a registered study or a complete geometry trace.")
    run(args)
