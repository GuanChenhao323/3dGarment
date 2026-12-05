"""Certify finite edit-message bounds when both side and source edition are hidden."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from functools import cache
from itertools import combinations, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_personalized_length_collision import canonical, observed_doc
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import SIDES, score
from test_external_sleeve_mounts import placed_boundary
from test_paired_release_grading import comparable
from test_published_single_gather_edits import atomic_table

from sewable.core.pattern import load_garmentcode
from sewable.core.sleeve_record import pack_unilateral_edit, unpack_unilateral_edit


def signature(doc):
    pat = load_garmentcode(doc)
    points = np.vstack([placed_boundary(pat.panels[n]) for n in sorted(pat.panels)])
    return pat, points


def wide(a, b, c, d):
    if not comparable(a[0], b[0]) or not comparable(c[0], d[0]):
        return float("inf")
    return max(
        float(np.linalg.norm(p[1] - q[1], axis=1).max()) for p, q in ((a, b), (c, d))
    )


def clique_and_cover(edges, cover):
    best = []
    for root in range(len(edges)):
        nodes = {root, *edges[root]}
        clique = []
        while nodes:
            v = max(sorted(nodes), key=lambda k: len(edges[k] & nodes))
            clique.append(v)
            nodes.intersection_update(edges[v])
        if len(clique) > len(best):
            best = clique
    todo = set(range(len(edges)))
    chosen = []
    while todo:
        v = max(range(len(edges)), key=lambda k: len(cover[k] & todo))
        if not cover[v] & todo:
            raise ValueError("A target cannot be served")
        chosen.append(v)
        todo -= cover[v]
    if not all(b in edges[a] for a, b in combinations(best, 2)):
        raise ValueError("Invalid lower bound")
    return best, chosen


def refine_bounds(edges, cover, clique, chosen):
    from scipy.optimize import Bounds, LinearConstraint, milp

    n = len(edges)
    bounds = Bounds(np.zeros(n), np.ones(n))

    def solve(cost, matrix, lo, hi):
        result = milp(
            cost,
            integrality=np.ones(n),
            bounds=bounds,
            constraints=LinearConstraint(matrix, lo, hi),
            options={"time_limit": 15},
        )
        if result.x is None:
            return []
        return list(np.flatnonzero(result.x > 0.5))

    forbidden = [(i, j) for i, j in combinations(range(n), 2) if j not in edges[i]]
    if forbidden:
        constraint = np.zeros((len(forbidden), n))
        for k, (i, j) in enumerate(forbidden):
            constraint[k, [i, j]] = 1
        proposal = solve(-np.ones(n), constraint, -np.inf, 1)
    else:
        proposal = list(range(n))
    if len(proposal) > len(clique) and all(
        j in edges[i] for i, j in combinations(proposal, 2)
    ):
        clique = proposal
    coverage = np.array([[int(i in c) for c in cover] for i in range(n)])
    proposal = solve(np.ones(n), coverage, 1, np.inf)
    if (
        proposal
        and len(proposal) < len(chosen)
        and set.union(*(cover[i] for i in proposal)) == set(range(n))
    ):
        chosen = proposal
    return clique, chosen


def add_midpoints(grid, prior_grid, library, challenge, plan):
    base = read(library / "protocol.json")
    trial = read(challenge / "protocol.json")
    if (
        base["grid"] != digest(prior_grid / "scores.csv")
        or trial["library"] != digest(library / "scores.csv")
        or base["cohort"] != digest(plan)
        or trial["cohort"] != digest(plan)
        or base["rank"] != trial["rank"]
    ):
        raise ValueError(
            "The midpoint challenge and the trained dictionary must use the certified grid"
        )
    values = {}
    for row in table(challenge / "scores.csv"):
        if row["method"] == "uniform":
            key = int(row["interval"]), int(row["source_edition"]), row["side"]
            if key in values:
                raise ValueError("Duplicate off-grid target")
            values[key] = float(row["length"])
    mid = [(a + b) / 2 for a, b in pairwise(grid)]
    if values != {
        (i, ed, side): v for i, v in enumerate(mid) for ed in range(2) for side in SIDES
    }:
        raise ValueError("Expected all 64 verified interstitial targets")
    return sorted([*grid, *mid])


def run(a):
    plan = a.cohort / "protocol.json"
    prior = read(a.grid / "protocol.json")
    if prior["cohort"] != digest(plan):
        raise ValueError("Different receipt grid")
    grid = table(a.grid / "scores.csv")
    if len(grid) != 17 or [int(r["index"]) for r in grid] != list(range(17)):
        raise ValueError(
            "The registered shared observation requires seventeen histories"
        )
    lengths = [float(r["length"]) for r in grid]
    extra = {}
    if a.include_midpoints:
        library, challenge = a.include_midpoints
        lengths = add_midpoints(lengths, a.grid, library, challenge, plan)
        extra = {
            "midpoint_scores": digest(challenge / "scores.csv"),
            "midpoint_source": digest(challenge / "protocol.json"),
            "refinement": "33 lengths with bounded-time binary optimization; all clique and cover witnesses rechecked",
        }
    rank = prior["rank"]
    item = read(plan)["roster"][rank - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    src = folder / (folder.name + "_design_params.yaml")
    if digest(src) != item["design"]:
        raise ValueError("Changed public design")
    bounds = load_yaml(src)["design"]["left"]["sleeve"]["length"]["range"]
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cohort": digest(plan),
            "rank": rank,
            "grid": digest(a.grid / "scores.csv"),
            "previous_check": digest(a.grid / "protocol.json"),
            **extra,
            "observation": "one common incoming 1.14.1 native receipt verified on the fixed grid; source edition and side cross independently",
            "decoder": "public list of possible private settings; source sends representative index. Greedy clique and greedy passing cover give lower and upper bounds; one-byte uniform packing compared at full native outputs",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    records = []
    values = set()
    for v in range(2):
        for side in SIDES:
            for i, value in enumerate(lengths):
                wire = pack_unilateral_edit(side, v, value, bounds)
                pick, ed, quant = unpack_unilateral_edit(wire, bounds)
                if (pick, ed) != (side, v):
                    raise ValueError("Mismatched source bits")
                records.append((v, side, i, value, wire[0], quant))
                values.update((value, quant))
    libs = []
    with TemporaryDirectory(dir=a.out) as t:
        tmp = Path(t)
        inp, out = tmp / "values.json", tmp / "actions.json"
        inp.write_text(json.dumps(sorted(values)))
        for v in range(2):
            env = os.environ.copy()
            if v:
                env["PYTHONPATH"] = str(a.overlay) + os.pathsep + env["PYTHONPATH"]
            subprocess.run(
                [
                    sys.executable,
                    Path(__file__).with_name("test_joint_native_handoff.py"),
                    "actions",
                    gid,
                    folder,
                    str(v),
                    inp,
                    out,
                ],
                env=env,
                check=True,
            )
            libs.append(read(out))
    docs, pairs, index = [], [], {}

    def intern(v, side, value):
        cut = libs[v][str(value)]
        pair = cut[side], cut["edit_" + side]
        key = tuple(
            hashlib.sha256(canonical(observed_doc(d, True)).encode()).digest()
            for d in pair
        )
        if key not in index:
            index[key] = len(pairs)
            pairs.append(pair)
            docs.append(tuple(signature(d) for d in pair))
        return index[key]

    targets = [intern(v, side, value) for v, side, _, value, _, _ in records]
    n = len(pairs)
    quantized = [intern(v, side, q) for v, side, _, _, _, q in records]
    edges, cover = [set() for _ in range(n)], [set() for _ in range(n)]

    @cache
    def assess(i, j):
        grades = [score(u, v) for u, v in zip(pairs[i], pairs[j], strict=True)]
        return (
            int(all(p and mm is not None and mm <= 3 for p, _, mm in grades)),
            grades[0][2],
            grades[1][2],
        )

    for i in range(n):
        for j in range(i, n):
            dist = wide(docs[i][0], docs[j][0], docs[i][1], docs[j][1])
            if dist > 6:
                edges[i].add(j)
                edges[j].add(i)
            if dist <= 3:
                for src_id, dst_id in {(i, j), (j, i)}:
                    if assess(src_id, dst_id)[0]:
                        cover[src_id].add(dst_id)
    clique, chosen = clique_and_cover(edges, cover)
    if a.include_midpoints:
        clique, chosen = refine_bounds(edges, cover, clique, chosen)
    rows = []
    for history, (v, side, i, value, code, q) in enumerate(records):
        target = targets[history]
        label = next(k for k, j in enumerate(chosen) if target in cover[j])
        picked = chosen[label]
        rep = records[targets.index(picked)]
        exact, r, e = assess(picked, target)
        packed, pr, pe = assess(quantized[history], target)
        conflicts = sum(
            t in edges[target]
            for t, z in zip(targets, records, strict=True)
            if z[4] == code
        )
        rows.append(
            {
                "rank": rank,
                "source_edition": v,
                "side": side,
                "index": i,
                "length": value,
                "response": target,
                "clique_member": int(
                    target in clique and targets.index(target) == history
                ),
                "lower_symbols": len(clique),
                "upper_symbols": len(chosen),
                "label": label,
                "representative_edition": rep[0],
                "representative_side": rep[1],
                "representative_length": rep[3],
                "joint": exact,
                "repair_mm": r,
                "edit_mm": e,
                "packed_value": code,
                "packed_joint": packed,
                "packed_repair_mm": pr,
                "packed_edit_mm": pe,
                "same_byte_conflicts": conflicts,
            }
        )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "grid", "overlay", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--include-midpoints", type=Path, nargs=2, metavar=("DICTIONARY", "CHALLENGE")
    )
    run(p.parse_args())
