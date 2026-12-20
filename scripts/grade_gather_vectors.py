"""Test sealed vector decisions by coherent role-preserving correspondences."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, match, rings
from bound_monotone_gathers import SEAL
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_gather_vectors import PLAN, load
from grade_cycle_options import OLD
from ordered_drawings import relative
from paired8_transfer import load_sources
from paired_program_peers import archive
from predict_gather_vectors import BANK, CROSS, EPS, METHODS, common, index
from predict_stitch_program import digest
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

PRED = "7b796ffdd959505d762e30e5e788e2efed0fd49ea3aed2187aa8e50bead9adfa"


def substitute(ops, groups, method):
    out = list(ops)
    seen = set()
    for row in groups:
        for j, t in zip(row["slots"], row["raw"], strict=True):
            name, a, b, v = ops[j]
            if name != "gather" or row["key"] != [a[0], b[0]] or v != t or j in seen:
                raise ValueError("Group drift")
            seen.add(j)
            if method == "contour" or (method == "repeat" and len(row["slots"]) == 1):
                continue
            out[j] = [
                name,
                a,
                b,
                row["values"]["pair" if method == "repeat" else method],
            ]
    if len(seen) != sum(op[0] == "gather" for op in ops):
        raise ValueError("Incomplete")
    return out


def assignment(groups, ops, a):
    look = {tuple(x["u"]): x for x in a if x["kind"] == "gather"}
    if len(look) != sum(len(row["slots"]) for row in groups):
        raise ValueError("Different donor count")
    return [[look[tuple(ops[j][1])] for j in row["slots"]] for row in groups]


def fits(x, v):
    return abs(v - x["t"]) * x["y"] / x["t"] <= 3


def sufficient(groups, assignments, table):
    # Diagnostic only. All contacts in a group must accept a single
    # training value. All groups must use the same correspondence.
    ids = common(groups, table)
    counts = []
    for req in assignments:
        shared = set(ids)
        possible = True
        for group, requests in zip(groups, req, strict=True):
            obs = table[tuple(group["key"])]
            hits = {
                i for i, (v, _, _) in obs.items() if all(fits(x, v) for x in requests)
            }
            shared.intersection_update(hits)
            if not hits:
                possible = False
        counts.append((possible, len(shared)))
    return {
        "individual": int(any(p for p, _ in counts)),
        "tuples": max((n for _, n in counts), default=0),
    }


def correct(ops, groups, assignments):
    return max(
        (
            sum(
                all(
                    fits(x, ops[j][3]) for x, j in zip(items, row["slots"], strict=True)
                )
                for items, row in zip(req, groups, strict=True)
            )
            for req in assignments
        ),
        default=0,
    )


def evaluate(r, text, c, old, plan, w, table):
    valid = c is not None
    if valid != (plan is not None) or valid != bool(old["valid"]):
        raise ValueError("Rejection drift")
    groups = plan["groups"] if valid else []
    ops = c["shape"]["contour"] if valid else []
    assignments = [
        assignment(groups, ops, a)
        for a in w["maps"].get("shape", [])
        if all(x["original"] for x in a if x["kind"] == "ease")
    ]
    if valid:
        data = structure(json.loads(text))
        target = annotated(
            structure(json.loads(r["geometry_text"])), truth=expected(*reference(r))
        )
        goals = {s: rings(target, s) for s in (True, False)}
    cache = {}
    scores = {}
    for m in METHODS:
        changed = substitute(ops, groups, m)
        key = json.dumps(changed)
        if key not in cache:
            hit = {
                "sewn": 0,
                "boundary": 0,
                "correct": correct(changed, groups, assignments),
            }
            if valid:
                src = annotated(data, ops=relative(data, changed))
                for k, s in (("sewn", True), ("boundary", False)):
                    hit[k] = int(match(rings(src, s), goals[s]) == 4)
            if hit["sewn"] != int(bool(assignments) and hit["correct"] == len(groups)):
                raise ValueError("Correspondence mismatch")
            cache[key] = hit
        scores[m] = cache[key]
    if (
        scores["contour"]["sewn"] != old["sewn_full"]
        or scores["contour"]["boundary"] != old["exact_full"]
    ):
        raise ValueError("Replay failed")
    different = any(g["values"]["joint"] != g["values"]["marginal"] for g in groups)
    if different != bool(
        plan and "best" in plan and plan["best"][0] > plan["start"][0] + EPS
    ):
        raise ValueError("Tie rule")
    return {
        "nonmodal": w["nonmodal"],
        "valid": valid,
        "scores": scores,
        "eligible": bool(assignments),
        "groups": len(groups),
        "common": plan["common"] if valid else 0,
        "changed": different,
        **sufficient(groups, assignments, table),
    }


def detail(g, sub, label):
    def ok(r, m):
        return r["scores"][m]["sewn"]

    return {
        "subset": sub,
        "stratum": label,
        "n": len(g),
        "individual": sum(r["individual"] for r in g),
        "tuple": sum(r["tuples"] > 0 for r in g),
        "changed": sum(r["changed"] for r in g),
        **{m: sum(ok(r, m) for r in g) for m in METHODS},
        "none": sum(not any(ok(r, m) for m in METHODS) for r in g),
        "loss_to_ablation": sum(
            not ok(r, "joint")
            and any(ok(r, m) for m in ("length", "visual", "uniform", "shift"))
            for r in g
        ),
        "unique_joint": sum(
            ok(r, "joint") and not any(ok(r, m) for m in METHODS if m != "joint")
            for r in g
        ),
    }


def tables(rows):
    totals, comparisons, diagnostics = [], [], []
    rng = np.random.default_rng(1212)
    for sub, n, ne, ng in (("all", 500, 132, 210), ("nonmodal", 303, 48, 176)):
        g = [r for r in rows if sub == "all" or r["nonmodal"]]
        eligible = [r for r in g if r["eligible"]]
        if (len(g), len(eligible), sum(r["groups"] for r in eligible)) != (n, ne, ng):
            raise ValueError("Wrong denominators")
        resample = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
        values = {
            m: np.array(
                [
                    [r["scores"][m][k] for k in ("sewn", "boundary", "correct")]
                    for r in g
                ]
            )
            for m in METHODS
        }
        for m, arr in values.items():
            totals.append(
                {
                    "subset": sub,
                    "method": m,
                    "n": n,
                    "valid": sum(r["valid"] for r in g),
                    "eligible": ne,
                    "groups": ng,
                    **dict(
                        zip(
                            ("sewn", "boundary", "correct"),
                            arr.sum(0).tolist(),
                            strict=True,
                        )
                    ),
                }
            )
            if m == "joint":
                continue
            delta = values["joint"] - arr
            limits = np.percentile(resample @ delta, [2.5, 97.5], axis=0)
            for j, k in enumerate(("sewn", "boundary", "correct")):
                d = delta[:, j]
                comparisons.append(
                    {
                        "subset": sub,
                        "control": m,
                        "metric": k,
                        "gain": int(sum(d > 0)),
                        "loss": int(sum(d < 0)),
                        "delta": int(d.sum()),
                        "lo": round(float(limits[0, j]), 3),
                        "hi": round(float(limits[1, j]), 3),
                    }
                )
        active = [r for r in g if r["groups"]]
        failed = [r for r in eligible if not r["scores"]["contour"]["sewn"]]
        for k, z in (
            ("with_gathers", active),
            ("supported", [r for r in active if r["common"] >= 10]),
            ("eligible", eligible),
            ("failures", failed),
            ("no_common", [r for r in failed if not r["common"]]),
            ("sparse", [r for r in failed if 0 < r["common"] < 10]),
            ("uncovered", [r for r in failed if r["common"] >= 10 and not r["tuples"]]),
            ("covered", [r for r in failed if r["common"] >= 10 and r["tuples"]]),
            ("changed_failures", [r for r in failed if r["changed"]]),
        ):
            diagnostics.append(detail(z, sub, k))
    scores = {(r["subset"], r["method"]): r for r in totals}
    a, b = scores["all", "joint"], scores["all", "contour"]
    gate = {
        "sewn_delta": a["sewn"] - b["sewn"],
        "boundary_delta": a["boundary"] - b["boundary"],
        **{
            m: scores["nonmodal", "joint"]["sewn"] - scores["nonmodal", m]["sewn"]
            for m in ("contour", "image", "marginal")
        },
    }
    gate["advance"] = int(
        gate["sewn_delta"] >= 5
        and gate["boundary_delta"] >= 0
        and min(gate[m] for m in ("contour", "image", "marginal")) > 0
    )
    return {
        "vecpool_totals.csv": totals,
        "vecpool_pairs.csv": comparisons,
        "vecpool_support.csv": diagnostics,
        "vecpool_gate.csv": [gate],
    }


def run(data, val, adr, refs, root, first, published):
    src = root / "vector_predictions"
    old = root / "cross_scores"
    cross = root / "cycle_amounts"
    witnesses = root / "gather_witnesses"
    out = root / "vector_scores"
    for path, proof in (
        (src, PRED),
        (old, OLD),
        (cross, CROSS),
        (witnesses, SEAL),
        (root / "vector_fit", BANK),
    ):
        if digest(path / "all/done.json") != proof:
            raise ValueError("Wrong source")
    hashes, source, _, cases, texts, truth = load_sources(val, adr, refs)
    meta, pi = inputs(src, "all", "predict_gather_vectors")
    _, ci = inputs(cross, "all", "predict_cycle_amounts")
    history, oi = inputs(old, "all", "grade_cycle_amounts")
    _, wi = inputs(witnesses, "all", "enumerate_gather_witnesses")
    if meta["plan"] != digest(PLAN) or history["refs"] != digest(refs):
        raise ValueError("Plan or references changed")
    table = index(load(data, root), cases)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "sources": [PRED, OLD, CROSS, SEAL, BANK],
        "refs": digest(refs),
        "drawings": hashes,
        "helpers": {
            **meta["helpers"],
            **history["helpers"],
            **signature(
                (
                    "predict_gather_vectors",
                    "enumerate_gather_witnesses",
                    "grade_cycle_amounts",
                    "audit_ordered_instructions",
                    "ordered_drawings",
                    "bound_monotone_gathers",
                    "paired8_transfer",
                    "score_rule_recovery",
                    "grade_cycle_options",
                )
            ),
        },
    }

    def sig(name):
        return [pi[name], ci[name], oi[name], wi[name]]

    if published:
        record, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        if record != stamp or any(
            r["input"] != sig(f"case_{i:03d}.json") for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Wrong archive")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced gather vector results")
        return

    def one(i, name):
        p = checked(src, pi, i)
        c = checked(cross, ci, i)
        h = checked(old, oi, i)
        w = checked(witnesses, wi, i)
        r = truth[i - 1]
        if not (
            r["design_id"] == cases[i - 1]["design_id"] == p["design"]
            and p["input"] == h["input"][0] == ci[name]
            and source(i)[2]["draw8"] == c["input"][0]
        ):
            raise ValueError("Rank or dependency changed")
        return {
            "input": sig(name),
            **evaluate(
                r,
                texts["geometry"][i - 1],
                c["geometry"],
                h["scores"]["geometry"]["shape_contour"],
                p["plan"],
                w,
                table,
            ),
        }

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for k in sorted(folder.glob("*.csv")):
        print(k.name, digest(k))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
