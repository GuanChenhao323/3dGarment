"""Round-trip strictly selected patterns through DXF and triangulated rest boundaries."""

import argparse
import json
from pathlib import Path

from audit_boundary_lengths import dependencies
from check_plan_evidence import render
from close_program_balance import restore
from compare_vertex_transfer import inputs
from draw_paired_strict import LIMITS, source
from draw_port_stream import checked
from grade_paired_strict import PICKS, restore_graph
from grade_program_peers import study
from paired8_transfer import STAGES, convert, flags
from paired_controls import references
from paired_program_peers import archive
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers
from score_rule_recovery import expected, score
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from summarize_paired_strict import SCORES

from sewable.gen.stitch_program import compact

PLAN = Path("docs/paired-strict-transfer.md")
POLICIES = {
    "geometry": ("procedure", "procedure_floor"),
    "program": ("emitted", "ease_floor"),
}
ARMS = [
    (a, f"{m}_{d}") for a, methods in POLICIES.items() for d in LIMITS for m in methods
]


def passes(rec, a, m):
    return rec["arms"][a]["rows"][m]["clean"]


def shape(p, draw, grade, truth, text, m):
    tag = draw["choices"][m]["shape"]
    q = p if tag == "raw" else restore(p, draw["shapes"][tag]["vertices"])
    ops = draw["rules"][source(m.rsplit("_", 1)[0])]
    links = grade["proof"][tag]
    graph = restore_graph(q, links, truth[1])
    rules = matched_ops(graph)
    ok = score(expected(*truth), json.loads(text)["stitches"], ops, links)["all"]
    if (
        not ok["complete"]
        or len(ops) != len(rules)
        or not rules
        or any(residual(q, r) > 3 for r in rules)
    ):
        raise ValueError("Changed eligibility")
    joint = int(ok["full_rule"] and all(residual(q, r) <= 3 for r in ops))
    if joint != grade["rows"][m]["joint"]:
        raise ValueError("Different own program")
    return q, ops, rules, tag, joint


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing ranks")
    scores = []
    pairs = []
    results = {}
    for a, m in ARMS:
        data = [r["records"].get(a + "_" + m) for r in rows]
        seq = [flags(r) for r in data]
        results[a, m] = seq
        z = {k: sum(v[k] for v in seq) for k in seq[0]}
        for stage in STAGES:
            tests = [r[stage] for r in data if r]
            z[stage + "_failed"] = sum(not v["structural"] for v in tests)
            z[stage + "_warn"] = sum(bool(v.get("warnings")) for v in tests)
            z[stage + "_lost"] = sum(len(v.get("bad", [])) for v in tests)
            z[stage + "_own_bad"] = sum(len(v.get("own_bad", [])) for v in tests)
        scores.append({"arm": a, "policy": m, "n": len(rows), **z})
    for limit in LIMITS:
        for x, y in zip(POLICIES["program"], POLICIES["geometry"], strict=True):
            m = f"{x}_{limit}"
            n = f"{y}_{limit}"
            for key in ("verified", "retained", "joint", "retained_joint"):
                deltas = [
                    r[key] - s[key]
                    for r, s in zip(
                        results["program", m], results["geometry", n], strict=True
                    )
                ]
                pairs.append(
                    {
                        "program": m,
                        "geometry": n,
                        "metric": key,
                        "gain": deltas.count(1),
                        "loss": deltas.count(-1),
                        "difference": sum(deltas),
                    }
                )
    return {
        "paired_drawing_conversion.csv": scores,
        "paired_drawing_conversion_pairs.csv": pairs,
    }


def run(val, refs, draw, lookup, root, first, extra, published):
    cases, _, _, _ = study(val, refs, draw, lookup)
    _, texts, _ = answers(val.parent / "paired", val, False)
    src = root / "edge_balance/paired_strict"
    _, di = inputs(src, "all", "draw_paired_strict")
    a, gi = inputs(src / "grade", "all", "grade_paired_strict")
    if (
        digest(src / "grade/all/done.json") != SCORES
        or digest(src / "all/done.json") != PICKS
        or a["reference"] != digest(refs)
    ):
        raise ValueError("Wrong records")
    out = src / "conversion"
    deps = dependencies()
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "grades": SCORES,
        "helpers": {
            **a["helpers"],
            **deps["helpers"],
            **signature(
                (
                    "grade_paired_strict",
                    "summarize_paired_strict",
                    "paired8_transfer",
                    "verify_boundary_lengths",
                    "audit_boundary_lengths",
                )
            ),
        },
        "modules": deps["modules"],
    }
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        t = tables(rows)
        if stamp != prev or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed conversion")
        print("Verified paired drawing conversion")
        return
    targets = references(cases, "val", refs)

    def evaluate(i, name):
        d = checked(src, di, i)
        g = checked(src / "grade", gi, i)
        if g["input"][0] != di[name]:
            raise ValueError("Changed geometry")
        records = {}
        memo = {}
        for arm, m in ARMS:
            if not passes(g, arm, m):
                continue
            if arm not in memo:
                text = texts[arm][i - 1]
                truth = reference(targets[cases[i - 1]["garment_id"]])
                memo[arm] = (parse_output(text, arm)[0], truth, text)
            p, target, text = memo[arm]
            q, ops, rules, tag, joint = shape(
                p, d["arms"][arm], g["arms"][arm], target, text, m
            )
            key = (arm, tag, compact(ops), compact(rules))
            if key not in memo:
                memo[key] = {
                    stage: convert(out, q, ops, rules, stage) for stage in STAGES
                }
            records[arm + "_" + m] = {
                "owner": tag,
                "joint": joint,
                "reference": rules,
                "own": ops,
                **memo[key],
            }
        return {"input": [di[name], gi[name]], "records": records}

    if first:
        archive(out, stamp, True, evaluate)
        return
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed pilot")
    if extra:
        for i in range(1, 501):
            r = checked(src / "grade", gi, i)
            if any(passes(r, a, m) for a, m in ARMS):
                row = evaluate(i, f"case_{i:03d}.json")
                if not row["records"]:
                    raise ValueError("Empty trial")
                record_json(out / "extra.json", {"rank": i, "result": row})
                print("Trial outputs", len(row["records"]))
                return
        raise ValueError("No eligible candidate")
    trial = read(out / "extra.json")

    def replay(i, name):
        row = evaluate(i, name)
        if i == trial["rank"] and compact(row) != compact(trial["result"]):
            raise ValueError("Changed first eligible result")
        return row

    archive(out, stamp, False, replay, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for flag in ("--first", "--extra", "--published"):
        g.add_argument(flag, action="store_true")
    run(**vars(p.parse_args()))
