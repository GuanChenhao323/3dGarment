"""Certify finite edit-message bounds when both side and source edition are hidden."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from functools import cache
from itertools import combinations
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
            "observation": "one common incoming 1.14.1 native receipt verified on the fixed grid; source edition and side cross independently",
            "decoder": "public list of 17 possible private settings; source sends representative index. Greedy clique and greedy passing cover give lower and upper bounds; one-byte uniform packing compared at full native outputs",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    records = []
    values = set()
    for v in range(2):
        for side in SIDES:
            for i, r in enumerate(grid):
                value = float(r["length"])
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
    run(p.parse_args())
