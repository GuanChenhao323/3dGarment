"""Test anonymity and role coverage on every proposal and verify transported witnesses."""

import argparse
import json
from collections import Counter
from math import sqrt
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from generate_inventory_plans import BANK
from grade_inventory_plans import SEALED
from grade_panel_inventory import SUBSETS
from paired_program_peers import archive
from panel_inventory import inventories, load
from predict_stitch_program import digest
from scipy.optimize import linear_sum_assignment
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from visual_gather_votes import PAIRING

PLAN = Path("docs/inventory-role-support.md")
GRADED = "75576faea718b639b628faee33955fbb651c7455d74e68cde3a4b9280e128482"
CAPACITY = "61d714d62e4d2ad8db90d2a3139a6471c56cd895b9bcf6a3dffd381cdc613550"


def align(a, b):
    if len(a) != len(b):
        return None
    u = min(a)
    for v in sorted(b):
        stack = [(u, v)]
        seen = {}
        taken = set()
        while stack:
            i, j = stack.pop()
            if i in seen:
                if seen[i] != j:
                    break
                continue
            if j in taken or a[i][2] != b[j][2]:
                break
            taken.add(j)
            seen[i] = j
            stack.append((a[i][0], b[j][0]))
            if a[i][1] is not None:
                stack.append((a[i][1], b[j][1]))
        else:
            if len(seen) == len(a):
                return seen
    return None


def transport(data, truth):
    source = rings(annotated(data, ops=[0] * len(data[1])), True)
    target = rings(truth, True)
    if len(source) != len(target):
        raise ValueError("Component mismatch")
    maps = [[align(a, b) for b in target] for a in source]
    cost = np.array([[m is None for m in row] for row in maps], int)
    x, y = linear_sum_assignment(cost)
    if cost[x, y].sum():
        raise ValueError("No structural map")
    mapping = {}
    for i, j in zip(x, y, strict=True):
        mapping.update(maps[i][j])
    labels = []
    for a, b, flag in data[1]:
        partner, f, (kind, donor, value, _) = truth[1][mapping[a]]
        if partner != mapping[b] or f != flag:
            raise ValueError("Broken transferred link")
        labels.append(0 if kind == "seam_equal" else [kind, int(not donor), value])
    restored = annotated(data, ops=labels)
    tokens = inventories(restored)["sewn_donor"]
    if match(rings(restored, True), target) != 4 or Counter(tokens) != Counter(
        inventories(truth)["sewn_donor"]
    ):
        raise ValueError("Invalid witness")
    return labels, tokens


def overlap(bag, goal):
    return (Counter(bag) & goal).total() / sqrt(len(bag) * goal.total())


def analyze(plan, grade, capacity, truth, vocab):
    goal = {k: Counter(v) for k, v in inventories(truth).items()}
    scores = []
    for p in plan["plans"]:
        bag = inventories(annotated(named(p), ops=p["operations"]))
        a = overlap(bag["sewn_order"], goal["sewn_order"])
        b = overlap(bag["sewn_donor"], goal["sewn_donor"])
        scores.append(
            {
                "structure": a,
                "combined": (a + b) / 2,
                "legal": int(all(t in vocab for t in bag["sewn_donor"])),
            }
        )
    details = grade["details"]
    ids = [j for j, v in enumerate(details) if v["oriented"]]
    allowed = sum(scores[j]["legal"] for j in ids)
    roles = capacity["support"]["sewn_donor"]["complete"]
    feasible = int(bool(ids) and roles)
    witness = None
    if feasible:
        labels, tokens = transport(named(plan["plans"][ids[0]]), truth)
        if not all(t in vocab for t in tokens):
            raise ValueError("Role support failed")
        witness = {"plan": ids[0], "ops": labels}
    measures = {
        k: grade["scores"]["any"][k] for k in ("oriented", "kind", "donor", "full")
    }
    failed = feasible and not measures["donor"]
    measures.update(
        feasible=feasible,
        attainable_miss=int(failed),
        all_legal=int(failed and allowed == len(ids)),
        some_legal=int(failed and 0 < allowed < len(ids)),
        none_legal=int(failed and not allowed),
    )
    for name in ("structure", "combined"):
        j = min(
            range(len(scores)),
            key=lambda k: (-scores[k][name], k != 0, plan["plans"][k]["cost"], k),
        )
        measures[name + "_order"] = details[j]["oriented"]
        measures[name + "_roles"] = details[j]["donor"]
    for m in ("base", "anonymous"):
        j = plan["choice"][m]
        measures[m + "_supported"] = scores[j]["legal"]
        measures[m + "_possible"] = int(roles and details[j]["oriented"])
        measures[m + "_already"] = int(details[j]["donor"] and roles)
        measures[m + "_order"] = details[j]["oriented"]
        measures[m + "_wrong"] = details[j]["oriented"] - details[j]["donor"]
        measures[m + "_missed"] = int(bool(ids) and not details[j]["oriented"])
    return {
        "unseen": grade["unseen"],
        "novel": grade["novel"],
        "measures": measures,
        "witness": witness,
        "scores": scores,
    }


def tables(rows):
    result = []
    for sub, n in SUBSETS:
        g = [r["measures"] for r in rows if sub == "all" or r[sub]]
        if len(g) != n:
            raise ValueError("Different subset")
        result.append(
            {"subset": sub, "n": n, **{k: sum(r[k] for r in g) for k in g[0]}}
        )
    return {"inventory_roles.csv": result}


def run(paired, refs, root, first, published):
    archives = (
        ("inventory_plans", "generate_inventory_plans", SEALED),
        ("inventory_scores", "grade_inventory_plans", GRADED),
        ("inventory_grade", "grade_panel_inventory", CAPACITY),
    )
    src = []
    for folder, script, h in archives:
        path = root / folder
        meta, idx = inputs(path, "all", script)
        if digest(path / "all/done.json") != h or (
            folder == "inventory_scores" and meta["refs"] != digest(refs)
        ):
            raise ValueError("Changed proposal archives")
        src.append((path, idx))
    if (
        digest(paired / "paired.json") != PAIRING
        or digest(root / "panel_inventory/all/done.json") != BANK
    ):
        raise ValueError("Changed training")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "archives": [x[2] for x in archives],
        "bank": BANK,
        "refs": digest(refs),
        "helpers": signature(
            (
                "panel_inventory",
                "grade_inventory_plans",
                "grade_panel_inventory",
                "generate_inventory_plans",
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_coupled_images",
                "score_rule_recovery",
                "score_stitch_program",
                "stitch_topology",
                "paired_program_peers",
            )
        ),
    }
    out = root / "inventory_roles"

    def sig(name):
        return [idx[name] for _, idx in src]

    if published:
        rec, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        if rec != stamp or any(
            r["input"] != sig(f"case_{i:03d}.json") for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Changed records")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced inventory role support")
        return
    truth = cohort(paired, refs)
    vocab = load(paired, root)["tokens"]["sewn_donor"]

    def one(i, name):
        p, g, c = [checked(path, idx, i) for path, idx in src]
        if (
            g["input"] != [src[0][1][name], c["input"]]
            or g["selected"] != p["choice"]
            or len(g["details"]) != len(p["plans"])
        ):
            raise ValueError("Different plans")
        r = truth[i - 1]
        target = annotated(
            structure(json.loads(r["geometry_text"])), truth=expected(*reference(r))
        )
        return {"input": sig(name), **analyze(p, g, c, target, vocab)}

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for k in sorted(folder.glob("*.csv")):
        print(k.name, digest(k))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
