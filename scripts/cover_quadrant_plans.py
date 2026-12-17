"""Separate missing local options from incorrect blind choices in the regional experiment."""

import argparse
import json
from pathlib import Path

import numpy as np
from anonymous_cover import check, witness
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_quadrant_plans import METHODS, evidence
from draw_port_stream import checked
from grade_quadrant_plans import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure

GRADE = "5d25df1376d02d8bb8469170c654f0ede2cb394f3dd1f617c4f7c0aea483c61b"
PRED = "d23317d0145f4c2c7baa065bbf7e1b8cc85b7dbc9f4e57b94513d84b565e550a"
ALL = (*METHODS, "union")


def allowed(offsets, options, picks):
    ids = set()
    for a, b, opts, j in zip(offsets[:-1], offsets[1:], options, picks, strict=True):
        if len(set(opts)) != min(b - a, 2) or any(
            t < 0 or t >= b - a for t in [*opts, j]
        ):
            raise ValueError("Wrong local rank")
        ids.update(int(a) + t for t in [*opts, j])
    return ids


def classify(blind, status):
    if status not in ("unknown", "infeasible", "feasible") or (
        blind and status != "feasible"
    ):
        raise ValueError("Lost original witness")
    return {
        "selected": int(blind),
        "feasible": int(status == "feasible"),
        "missed": int(not blind and status == "feasible"),
        "excluded": int(status == "infeasible"),
        "unknown": int(status == "unknown"),
    }


def solve(search, p, g, target):
    scopes = {}
    proofs = {}
    counts = {}
    for k in METHODS:
        plan = p["plans"][k]
        ranks = evidence(search, np.array(p["logits"][k]), plan)
        if ranks != p["options"][k]:
            raise ValueError("Different ranking")
        scopes[k] = allowed(search.offsets, ranks, plan["picks"])
    scopes["union"] = set.union(*scopes.values())
    for k in ALL:
        ids = sorted(scopes[k])
        members = METHODS if k == "union" else (k,)
        correct = [m for m in members if g["scores"][m]["incidence"]]
        if correct:
            key = correct[0]
            proof = {
                "status": "feasible",
                "picks": p["plans"][key]["picks"],
                "actions": p["plans"][key]["actions"],
            }
        elif k == "union" and any(v["feasible"] for v in counts.values()):
            proof = next(z for z in proofs.values() if z["status"] == "feasible")
        else:
            proof = witness(search, ids, target, "incidence")
        if proof["status"] == "feasible":
            pick = search.offsets[:-1] + np.array(proof["picks"])
            zero = np.zeros_like(search.ind)
            if (
                not set(pick) <= scopes[k]
                or search.unpack(pick, zero, zero)["actions"] != proof["actions"]
            ):
                raise ValueError("Invalid support")
            check(proof["actions"], target, "incidence")
        counts[k] = classify(bool(correct), proof["status"])
        proofs[k] = proof
    return {"proofs": proofs, "counts": counts, "tags": g["tags"]}


def tables(rows):
    out = []
    for tag, n in SUPPORT.items():
        subset = [r for r in rows if tag in r["tags"]]
        if n != len(subset):
            raise ValueError("Lost cases")
        for k in ALL:
            arm = [r["counts"][k] for r in subset]
            out.append(
                {
                    "support": tag,
                    "method": k,
                    "n": n,
                    **{t: sum(v[t] for v in arm) for t in arm[0]},
                }
            )
    return {"quadrant_cover.csv": out}


def run(root, paired, refs, first, published):
    private(root)
    x = root / "quadrant_plans"
    y = root / "quadrant_grade"
    a, ai = inputs(x, "all", "decode_quadrant_plans")
    b, bi = inputs(y, "all", "grade_quadrant_plans")
    fit = root / "quadrant_fit/all/done.json"
    if not (
        digest(x / "all/done.json") == PRED == b["sources"][0]
        and digest(y / "all/done.json") == GRADE
        and digest(fit) == a["fit"]
        and digest(paired / "paired.json") == a["paired"]
        and digest(refs) == read(root / "topology/protocol.json")["refs"]
    ):
        raise ValueError("Different inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **signature(
                (
                    "decode_quadrant_plans",
                    "grade_quadrant_plans",
                    "anonymous_cover",
                    "propose_bundle_graphs",
                )
            ),
        },
        "grade": GRADE,
        "plans": PRED,
    }
    out = root / "quadrant_cover"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, idx, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Different coverage")
        print("Verified candidate coverage")
        return
    m = read(fit)
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
        for k, choices in zip(keys, m["vocab"], strict=True)
    ]
    search = Search(keys, vocab)
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        p, g = checked(x, ai, i), checked(y, bi, i)
        if g["input"][0] != ai[name]:
            raise ValueError("Wrong comparison")
        target = structure(json.loads(truth[i - 1]["geometry_text"]))
        rows.append(
            {"rank": i, "input": [ai[name], bi[name]], **solve(search, p, g, target)}
        )
        if i % 50 == 0:
            print("covered", i, flush=True)
    t = {} if first else tables(rows)
    seal(out, stamp, rows, first, t)
    if not first:
        print(render(t["quadrant_cover.csv"][:12]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
