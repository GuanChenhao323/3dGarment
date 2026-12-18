"""Optimistic garment-level ceiling for selecting which predicted allowances to use."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_ease_endpoint import ARMS, evaluate
from marginal_draw import seal
from measure_ease_sensitivity import trace
from paired8_transfer import load_sources, reconstruct
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import displacement
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual, solve_local

from sewable.gen.stitch_program import compact

FILES = {
    "ease_endpoint_grade": "grade_ease_endpoint",
    "ease_endpoint": "project_ease_endpoint",
    "ease_origins": "trace_ease_sources",
}
PLAN = Path("docs/ease-mask-ceiling.md")
ENDS = ("verified", "fixed_verified", "joint", "fixed_joint")
HASH = "ac65b8f48b68c9de258d4520e3d1818746b35ec2c0244eceeb8d1f5d31ee1bf3"


def actions(ops, mask):
    out = []
    if mask < 0:
        raise ValueError("Negative mask")
    for op in ops:
        if op[0] == "ease":
            if mask & 1:
                op = ["gather", op[1], op[2], 1 + op[3]]
            mask >>= 1
        out.append(op)
    if mask:
        raise ValueError("Unused mask bit")
    return out


def potential(complete, full):
    return {k for k in ENDS if complete and (full or not k.endswith("joint"))}


def passes(v):
    return {k for k in ENDS if v[k]}


def check_candidate(p, ops, links, truth, ease, pending):
    checks, bad, n = trace(p, links, truth, ease)
    if n != len(truth) or n != len(links):
        raise ValueError("Missing complete match")
    if bad:
        return "directed"
    if all(k.startswith("fixed_") for k in pending) and any(
        c["source"] == "explicit" and not c["pass"][1] for c in checks.values()
    ):
        return "amount"
    if all(k.endswith("joint") for k in pending) and any(
        residual(p, op) > 3 for op in ops
    ):
        return "own"
    return None


def coords(p):
    return {k: v.vertices.tolist() for k, v in p.panels.items()}


def search(arm_key, grade, projected, meta, draw, g, texts, ref, i):
    arm, policy = arm_key.split("_")
    b, e = [grade["scores"][arm_key][k] for k in ("interval", "endpoint")]
    if b["full_rule"] != e["full_rule"] or b["complete"] != e["complete"]:
        raise ValueError("Unexpected original drift")
    record = projected["outputs"][arm_key]
    count = record.get("ease", 0)
    last = (1 << count) - 1
    first, both = passes(b), passes(b) | passes(e)
    possible = potential(b["complete"], b["full_rule"])
    if not both <= possible or (not count and b != e):
        raise ValueError("Impossible baseline")
    pending = possible - both
    r = {
        "complete": b["complete"],
        "full": b["full_rule"],
        "count": count,
        "off": sorted(first),
        "on": sorted(passes(e)),
        "log": [],
        "witness": {},
    }
    if not pending or last <= 1:
        return r
    item = draw["drawings"][arm]
    proof = g["proof"][arm]
    text = texts[arm][i - 1]
    p = parse_output(text, arm)[0]
    q, ops = reconstruct(p, item["variants"], policy)
    if sum(op[0] == "ease" for op in ops) != count:
        raise ValueError("Incorrect variable count")
    cache = {compact(coords(q)): 0}
    if record["status"] == "ok":
        cache[compact(record["vertices"])] = last
    elif record["status"] != "same":
        raise ValueError("Unexpected prior solve failure")
    truth = reference(ref)
    wanted = expected(*truth)
    ease = {pair(x["a"], x["b"]): x for x in meta["ease"]}
    for mask in range(1, last):
        if not pending:
            break
        try:
            q = solve_local(p, actions(ops, mask))
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            r["log"].append("solver_failed")
            continue
        motion = displacement(p, q)
        if not motion <= 10.00001:
            raise ValueError("Exceeded budget")
        verts = coords(q)
        key = compact(verts)
        if key in cache:
            r["log"].append(cache[key])
            continue
        cache[key] = mask
        reason = check_candidate(q, ops, proof["initial"], wanted, ease, pending)
        if reason:
            r["log"].append(reason)
            continue
        c = {"vertices": verts, "operations": ops, "motion": motion, "status": "ok"}
        v, detail = evaluate(c, item, arm, policy, text, proof, b, truth, ease)
        new = pending & passes(v)
        r["log"].append("witness" if new else "miss")
        if new:
            r["witness"][str(mask)] = {
                "gains": sorted(new),
                "vertices": verts,
                "scores": v,
                "proof": detail,
            }
            pending -= new
    return r


def accounting(r):
    last = (1 << r["count"]) - 1
    possible = potential(r["complete"], r["full"])
    both = set(r["off"]) | set(r["on"])
    if not both <= possible or len(r["log"]) > max(0, last - 1):
        raise ValueError("Bad endpoints or search domain")
    found = set(both)
    c = Counter()
    recorded = set()
    for mask, reason in enumerate(r["log"], 1):
        if found == possible:
            raise ValueError("Excess probes")
        if type(reason) is int:
            if not (reason == last or 0 <= reason < mask):
                raise ValueError("Invalid reuse")
            c["same"] += 1
            continue
        if reason not in (
            "amount",
            "directed",
            "own",
            "solver_failed",
            "witness",
            "miss",
        ):
            raise ValueError("Invalid reason")
        if reason == "amount" and any(
            not k.startswith("fixed_") for k in possible - found
        ):
            raise ValueError("Overpruned for amount")
        if reason == "own" and any(not k.endswith("joint") for k in possible - found):
            raise ValueError("Overpruned for own")
        c[reason] += 1
        if reason == "witness":
            record = r["witness"][str(mask)]
            recorded.add(str(mask))
            added = passes(record["scores"]) - found
            if not added or sorted(added) != record["gains"]:
                raise ValueError("Incorrect gains")
            found |= added
    if (
        recorded != r["witness"].keys()
        or not found <= possible
        or (found != possible and len(r["log"]) != max(0, last - 1))
    ):
        raise ValueError("Incomplete search")
    return found, c


def tables(rows):
    if [x["rank"] for x in rows] != list(range(1, 501)):
        raise ValueError("Cohort drift")
    summary = []
    costs = []
    for k in ARMS:
        results = [r["arms"][k] for r in rows]
        sums = Counter()
        hits = Counter()
        for r in results:
            found, stat = accounting(r)
            sums.update(stat)
            hits.update(found)
        for key in ENDS:
            off = sum(key in r["off"] for r in results)
            on = sum(key in r["on"] for r in results)
            either = sum(key in r["off"] or key in r["on"] for r in results)
            summary.append(
                {
                    "arm": k,
                    "metric": key,
                    "n": len(results),
                    "off": off,
                    "on": on,
                    "either": either,
                    "ceiling": hits[key],
                    "new": hits[key] - either,
                    "above_off": hits[key] - off,
                }
            )
        costs.append(
            {
                "arm": k,
                "complete": sum(x["complete"] for x in results),
                "multi": sum(x["complete"] and x["count"] > 1 for x in results),
                "max_ease": max(x["count"] for x in results if x["complete"]),
                "searched": sum(bool(r["log"]) for r in results),
                "probes": sum(sums.values()),
                **{
                    m: sums[m]
                    for m in (
                        "solver_failed",
                        "same",
                        "directed",
                        "amount",
                        "own",
                        "miss",
                        "witness",
                    )
                },
            }
        )
    return {"ease_mask_ceiling.csv": summary, "ease_mask_search.csv": costs}


def run(root, val, adr, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m, _, e = [x[0] for x in src.values()]
    hashes, get, _, cases, texts, refs_all = load_sources(val, adr, refs)
    if not (
        h["ease_endpoint_grade"] == HASH
        and m["models"] == hashes
        and e["refs"] == digest(refs)
        and all(m["sources"][k] == h[k] for k in ("ease_origins", "ease_endpoint"))
    ):
        raise ValueError("Archive changed")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": digest(PLAN),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "measure_ease_sensitivity",
                    "paired8_transfer",
                    "solve_local_seam_graph",
                )
            ),
        },
    }
    out = root / "ease_mask_ceiling"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different published results")
        print("Verified mask ceiling")
        return
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        r, d, meta = [checked(root / k, f, i) for k, (_, f) in src.items()]
        base, g, z = get(i)
        if (
            any(
                r["input"][k] != v
                for k, v in {**z, **sig}.items()
                if k != "ease_endpoint_grade"
            )
            or cases[i - 1]["design_id"] != refs_all[i - 1]["design_id"]
        ):
            raise ValueError("Unpaired records")
        arms = {
            k: search(k, r, d, meta, base, g, texts, refs_all[i - 1], i) for k in ARMS
        }
        for result in arms.values():
            accounting(result)
        rows.append({"rank": i, "input": sig, "arms": arms})
        if i % 25 == 0 or first:
            print(
                "checked",
                i,
                sum(len(a["log"]) for row in rows for a in row["arms"].values()),
                flush=True,
            )
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
