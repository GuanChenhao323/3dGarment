"""Transfer directed construction labels across garments using anonymous edge adjacency."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import islice
from pathlib import Path
from statistics import median

import numpy as np
from calibrate_seam_residuals import lengths as stitch_lengths
from calibrate_seam_residuals import relations
from compare_visible_repairs import length_relation, pair
from evaluate_contextual_seam_lengths import grade, selected_rows
from panel_shape_prior import topology
from prepare_recovered_drapes import record_json


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def layout(obj):
    return (
        tuple(sorted(topology(p) for p in obj["panels"])),
        tuple(sorted(pair(a, b) for a, b, *_ in obj["stitches"])),
    )


@lru_cache(maxsize=2048)
def fingerprint(layout_key):
    panels, stitches = layout_key
    colors, boundary, sewn = {}, defaultdict(set), defaultdict(set)
    for encoded in panels:
        name, _, ends, kinds = json.loads(encoded)
        incident = defaultdict(set)
        for i, (ab, kind) in enumerate(zip(ends, kinds, strict=True)):
            edge = (name, i)
            colors[edge] = digest([kind, len(ends)])
            for v in ab:
                incident[v].add(edge)
        for neighbors in incident.values():
            for edge in neighbors:
                boundary[edge].update(neighbors - {edge})
    for a, b in stitches:
        sewn[a].add(b)
        sewn[b].add(a)
    for _ in range(3):
        colors = {
            edge: digest(
                [
                    c,
                    sorted(colors[k] for k in boundary[edge]),
                    sorted(colors[k] for k in sewn[edge]),
                ]
            )
            for edge, c in colors.items()
        }
    # Isomorphic labeled-incidence graphs always agree here. Collisions only exclude more donors.
    return digest(sorted(colors.values())), colors


def seam_role(colors, edges):
    ordered = tuple(sorted(colors[e] for e in edges))
    return None if ordered[0] == ordered[1] else ordered


def read_training(path, forbidden, needed):
    votes, seen = defaultdict(lambda: defaultdict(list)), set()
    with path.open() as f:
        for row in map(json.loads, islice(f, 16000)):
            design = row["design_id"]
            if (
                row["split"] != "train"
                or design in forbidden
                or row["meta"].get("perturb_geometry")
            ):
                raise ValueError("Expected disjoint clean training designs")
            if "__default_body__" not in row["id"] or design in seen:
                continue
            seen.add(design)
            layout_key = layout(json.loads(row["geometry_text"]))
            source, colors = fingerprint(layout_key)
            per_design = defaultdict(list)
            declarations = relations(row["messages"][-1]["content"][0]["text"])
            for edges in layout_key[1]:
                role = seam_role(colors, edges)
                if role not in needed:
                    continue
                labels = declarations[edges]
                c = labels[0] if len(labels) == 1 else None
                direction = (
                    role.index(colors[tuple(c[1])]) if c and c[0] == "gather" else None
                )
                per_design[role].append(
                    (direction, c[3] if direction is not None else None)
                )
            for role, entries in per_design.items():
                directions = {d for d, _ in entries}
                if len(directions) == 1 and None not in directions:
                    vote = (entries[0][0], median(f for _, f in entries))
                else:
                    vote = (None, None)
                votes[role][source].append(vote)
    return votes, len(seen)


def unanimous_gather(families, exclude):
    votes = [
        v for family, group in families.items() if family != exclude for v in group
    ]
    directions = {d for d, _ in votes}
    if len(votes) >= 15 and len(directions) == 1 and None not in directions:
        return len(votes), (votes[0][0], median(f for _, f in votes))
    return len(votes), None


def run(a):
    roster = (
        None
        if str(a.roster) == "first500"
        else set(json.loads(a.roster.read_text())["ids"])
    )
    clean_rows = selected_rows(a.clean, 500, roster)
    ids = list(clean_rows)
    if any(r["meta"].get("perturb_geometry") for r in clean_rows.values()):
        raise ValueError("Expected clean reference sewing lines for evaluation")
    clean = {gid: stitch_lengths(row) for gid, row in clean_rows.items()}
    forbidden, queries, needed = set(), defaultdict(list), set()
    generated = dict(a.generator or ())
    for name, records in a.view:
        raw = (
            selected_rows(generated[name], None, set(ids)) if name in generated else {}
        )
        for gid, row in selected_rows(records, None, set(ids)).items():
            if row["split"] != "val":
                raise ValueError("Expected validation input")
            forbidden.add(row["design_id"])
            obj = json.loads(row["geometry_text"])
            shape, colors = fingerprint(layout(obj))
            truth = relations(row["messages"][-1]["content"][0]["text"])
            try:
                guesses = relations(raw[gid]["text"]) if raw else {}
            except (KeyError, ValueError, TypeError):
                guesses = {}
            for left, right, _, x, y in obj["stitches"]:
                if min(x, y) <= 0 or not 1.05 <= max(x, y) / min(x, y) <= 1.15:
                    continue
                before = length_relation(left, right, x, y)
                if before[0] != "ease":
                    continue
                edges = pair(left, right)
                (label,) = truth[edges]
                role = seam_role(colors, edges)
                direction = role.index(colors[tuple(before[1])]) if role else None
                if role:
                    needed.add(role)
                guess = guesses.get(edges, [])
                queries[name].append(
                    (
                        gid,
                        shape,
                        role,
                        direction,
                        before,
                        label,
                        guess,
                        max(x, y) / min(x, y),
                    )
                )
    bank, training = read_training(a.train, forbidden, needed)
    report = {}
    for name, seams in queries.items():
        arms = {}
        for policy in ("fixed_ratio_1.08", "all_layouts", "other_layouts"):
            transfer = policy == "other_layouts"
            counts = Counter()
            gains, donors, trace = Counter(), {}, []
            for gid, shape, role, direction, before, label, guess, ratio in seams:
                if policy == "fixed_ratio_1.08":
                    if ratio <= 1.08:
                        continue
                    n, pred = 0, (direction, round(ratio, 3))
                elif role is None:
                    counts["indistinguishable_sides"] += 1
                    continue
                else:
                    key = (shape if transfer else None, role)
                    if key not in donors:
                        donors[key] = unanimous_gather(bank[role], key[0])
                    n, pred = donors[key]
                    counts["with_15_donors"] += int(n >= 15)
                if pred is None or pred[0] != direction:
                    continue
                after = ["gather", *before[1:3], pred[1]]
                edges = pair(*after[1:3])
                long_side = edges.index(tuple(after[1]))
                lengths = clean[gid][edges]
                short_mm, long_mm = lengths[1 - long_side], lengths[long_side]
                directed = label[:3] == after[:3]
                parameter_mm = abs(after[3] - label[3]) * short_mm if directed else None
                fit_mm = abs(long_mm - after[3] * short_mm)
                delta = int(grade(after, label)) - int(grade(before, label))
                gains[gid] += delta
                counts.update(
                    applied=1,
                    above_1_08=int(ratio > 1.08),
                    true_direction=int(directed),
                    program_target_within_3mm=int(directed and parameter_mm <= 3),
                    clean_sewing_line_within_3mm=int(directed and fit_mm <= 3),
                    false_gather=int(label[0] != "gather"),
                    gains=int(delta > 0),
                    losses=int(delta < 0),
                )
                if name in generated:
                    if len(guess) == 1 and guess[0][:3] == before[:3]:
                        counts["generator_changed"] += 1
                        counts["generator_gained"] += int(
                            grade(after, label) and not grade(guess[0], label)
                        )
                        counts["generator_lost"] += int(
                            grade(guess[0], label) and not grade(after, label)
                        )
                    elif len(guess) == 1 and guess[0][:3] == after[:3]:
                        counts["generator_already_directed_gather"] += 1
                    else:
                        counts["generator_other_or_missing"] += 1
                trace.append(
                    {
                        "id": gid,
                        "before": before,
                        "after": after,
                        "true": label,
                        "training_designs": n,
                        "observed_ratio": ratio,
                        "program_target_error_mm": parameter_mm,
                        "clean_sewing_line_error_mm": fit_mm,
                    }
                )
            net = np.array([gains[gid] for gid in ids])
            rng = np.random.default_rng(2307)
            ci = np.quantile(
                net[rng.integers(len(ids), size=(4000, len(ids)))].mean(axis=1) * 100,
                [0.025, 0.975],
            )
            arms[policy] = {
                "counts": dict(counts),
                "net_per_100": float(net.mean() * 100),
                "interval": ci.tolist(),
                "changes": trace,
            }
            if a.evidence and transfer:
                a.evidence.mkdir(parents=True, exist_ok=True)
                changes = [
                    {
                        "id": t["id"],
                        "edges": list(map(list, pair(*t["before"][1:3]))),
                        "before": t["before"],
                        "after": t["after"],
                    }
                    for t in trace
                ]
                record_json(
                    a.evidence / (name + ".json"),
                    {"policy": "anonymous-other-layouts-v1", "changes": changes},
                )
        report[name] = {"eligible": len(seams), "arms": arms}
    record_json(
        a.out, {"garments": len(ids), "training_designs": training, "views": report}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("train", "out", "roster", "clean"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--view", nargs=2, action="append", required=True)
    p.add_argument("--generator", nargs=2, action="append", metavar=("VIEW", "RAW"))
    p.add_argument("--evidence", type=Path)
    run(p.parse_args())
