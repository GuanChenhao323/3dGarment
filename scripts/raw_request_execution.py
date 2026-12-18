"""Execute reference-selected additional proposals on the sealed Program drawings."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_addresses import audit, displacement, intent_transfer, t2_from_report
from measure_ease_sensitivity import measure, restrict
from paired8_transfer import load_sources
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from raw_request_support import METHODS, level, propose
from score_rule_recovery import expected, score
from score_stitch_program import checked as inspect
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from seam_reach import impossible
from solve_local_seam_graph import residual, solve_local
from trace_paired_policy_disagreement import operations

from sewable.gen.stitch_program import compact

PLAN = Path("docs/raw-request-execution.md")
HASH = "ee1bf76dc1ff820a3f75466d1a6759f2f22355dbe341ec42642dca88528f5296"
ARMS = ("aligned", "rotated")


def gains(row):
    def ok(k):
        return row["complete"] and all(
            e[3][METHODS.index(k)] == 3 for e in row["events"]
        )

    return [a for a in ARMS if not ok("either") and ok(a)]


def choose(key, base, values, label, side):
    extra = []
    if values is not None:
        t, m = propose(key, values, base)
        extra = t + m
    for j, op in enumerate(base + extra):
        if level([op], label, side) == 3:
            return op, "original" if j < len(base) else op[0]
    raise ValueError("Not covered")


def execute(arm, row, get, texts, ref, meta):
    i = row["rank"]
    draw, old, h = get(i)
    item = draw["drawings"]["program"]
    p = parse_output(texts[i - 1], "program")[0]
    gt, graph = reference(ref)
    labels = expected(gt, graph)
    mapping, info = intent_transfer(p, gt, graph)
    links = info["per_stitch"]
    target = matched_ops(mapping)
    if (
        h != row["input"]
        or compact(links) != compact(old["proof"]["program"]["initial"])
        or len(target) != len(p.stitches)
    ):
        raise ValueError("Transfer drift")
    ops = []
    extra = Counter()
    maps = [
        {pair(*op[1:3]): op for op in operations(item, k)}
        for k in ("emitted", "procedure")
    ]
    for s, link, (j, _, other, _) in zip(p.stitches, links, row["events"], strict=True):
        if j != link["stitch"] or link["source"] != "gt_match":
            raise ValueError("Not a complete map")
        a, b = link["gt"]
        label = labels[pair(a, b)]
        side = tuple(s.a if tuple(a) == label[1] else s.b)
        key = pair(s.a, s.b)
        values = None
        if other:
            src = (
                p if arm == "aligned" else parse_output(texts[other - 1], "program")[0]
            )
            values = [src.edge(x).length() for x in key]
        op, k = choose(key, [m[key] for m in maps], values, label, side)
        ops.append(op)
        extra[k] += 1
    ops.sort(key=lambda op: pair(*op[1:3]))
    counts = score(labels, [[s.a, s.b, 0] for s in p.stitches], ops, links)["all"]
    if not counts["full_rule"] or extra["original"] == len(ops):
        raise ValueError("Not a new recovery")
    bad = sorted(impossible(p, target))
    q = solve_local(p, ops)
    motion = displacement(p, q)
    if not motion <= 10.00001:
        raise ValueError("Over budget")
    report, _, seen = inspect(q, mapping)
    post, evidence = audit(q, gt, graph, links)
    t2 = int({pair(s.a, s.b) for s in p.stitches} == seen and t2_from_report(report))
    cut = int(report["summary"]["T1"]["status"] == "fail")
    over = sum(residual(q, x) > 3 for x in target)
    own = int(all(residual(q, x) <= 3 for x in ops))
    stable = int(post["post_directed"] and post["same_match"] == len(ops))
    verified = int(t2 and not cut and not over and stable)
    if bad and verified:
        raise ValueError("Invalid reach exclusion")
    v = {
        "complete": 1,
        "matched": len(target),
        "t2": t2,
        "t1_fail": cut,
        "over": int(over),
        "verified": verified,
        "joint": verified * own,
    }
    e = {pair(x["a"], x["b"]): x for x in meta["ease"]}
    z = measure(q, links, labels, e, v)
    fixed = restrict(z, "explicit")
    stats = {
        **{
            k: old["results"]["program_" + k]["verified"]
            for k in ("emitted", "procedure")
        },
        "excluded": int(bool(bad)),
        "t2": t2,
        "cut": cut,
        "over": int(bool(over)),
        "stable": stable,
        "own": own,
        "verified": verified,
        "joint": v["joint"],
        "fixed_joint": int(fixed["joint"]),
        "numeric": int(bool(extra["ease"] + extra["gather"])),
        "plain": int(bool(extra["seam_equal"])),
    }
    return {
        "stats": stats,
        "sources": dict(extra),
        "excluded": bad,
        "ops": ops,
        "vertices": {k: v.vertices.tolist() for k, v in q.panels.items()},
        "motion": motion,
        "evidence": evidence,
        "checks": z["checks"],
    }


def tables(rows):
    out = []
    for arm in ARMS:
        for scope in ("new", "exclusive"):
            a = [
                r["results"][arm]["stats"]
                for r in rows
                if arm in r["results"] and (scope == "new" or len(r["results"]) == 1)
            ]
            out.append(
                {
                    "arm": arm,
                    "scope": scope,
                    "n": len(a),
                    **{k: sum(x[k] for x in a) for k in sorted(a[0])},
                    "numeric_joint": sum(x["numeric"] * x["joint"] for x in a),
                    "plain_only_joint": sum((1 - x["numeric"]) * x["joint"] for x in a),
                }
            )
    return {"raw_request_execution.csv": out}


def run(root, val, adr, refs, first, published):
    private(root)
    base = root / "raw_request_support"
    origins = root / "ease_origins"
    out = root / "raw_request_execution"
    m, f = inputs(base, "all", "raw_request_support")
    e, ef = inputs(origins, "all", "trace_ease_sources")
    hashes, get, _, cases, texts, targets = load_sources(val, adr, refs)
    if (
        digest(base / "all/done.json") != HASH
        or m["models"] != hashes
        or m["refs"] != e["refs"]
        or e["refs"] != digest(refs)
    ):
        raise ValueError("Different archive")
    subset = {}
    done = set()
    for i in range(1, 501):
        row = checked(base, f, i)
        arms = gains(row)
        if arms and (not first or set(arms) - done):
            subset[i] = row
            done.update(arms)
    if done != set(ARMS) or not first and len(subset) != 6:
        raise ValueError("Wrong subset")
    stamp = {
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "base": HASH,
        "origins": digest(origins / "all/done.json"),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "raw_request_support",
                    "solve_local_seam_graph",
                    "measure_ease_sensitivity",
                    "grade_stitch_addresses",
                    "seam_reach",
                    "rematch_coupled_images",
                )
            ),
        },
    }
    if published:
        prev, s = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, s, i) for i in subset])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Published results changed")
        print("Verified projected witnesses")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    old = {} if first else inputs(out, "first", Path(__file__).stem)[1]
    saved = {}
    rows = []
    for i, row in subset.items():
        if cases[i - 1]["design_id"] != targets[i - 1]["design_id"]:
            raise ValueError("Design drift")
        name = f"case_{i:03d}.json"
        results = {
            a: execute(
                a, row, get, texts["program"], targets[i - 1], checked(origins, ef, i)
            )
            for a in gains(row)
        }
        r = {
            "rank": i,
            "source": digest(out / "protocol.json"),
            "input": [f[name], ef[name]],
            "results": results,
        }
        if name in old and compact(checked(out, old, i)) != compact(r):
            raise ValueError("Different pilot")
        if name not in old:
            record_json(out / name, r)
        saved[name] = digest(out / name)
        rows.append(r)
    if not old.keys() <= saved.keys():
        raise ValueError("Missing pilot")
    finish(out, "first" if first else "all", saved, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
