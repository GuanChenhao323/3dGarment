"""Evaluate independent gather requests and optimistic pre-solve motion limits."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from audit_construction_anchor import NEUTRAL
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from construct_bundle_consensus import ARMS, PLAN, orient
from draw_port_stream import checked
from grade_site_choice import measure
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature
from site_choice import STAMP
from stitch_topology import structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

FILES = {
    "bundle_consensus": "construct_bundle_consensus",
    "neutral_grade": "grade_neutral_joint",
    "typed_construction": "draw_typed_construction",
    "site_grade": "grade_site_choice",
}


def support(row, links):
    counts = Counter()
    idx = []
    for b in row["support"]:
        ids = b["ids"]
        idx.extend(ids)
        counts["bundles"] += 1
        counts["available"] += b["program"]
        counts["multi"] += len(ids) > 1
        for k in ("program", "geometry"):
            choice = b["choices"].get(k)
            if (choice is not None) != (
                b["rotation"] is not None if k == "program" else b[k]
            ):
                raise ValueError("Wrong support")
            if choice is None:
                continue
            for name, val in (
                ("groups", 1),
                ("multi", int(len(ids) > 1)),
                ("edges", len(ids)),
                ("matched", sum(links[j]["source"] == "gt_match" for j in ids)),
                (
                    "gathers",
                    sum(
                        links[j]["source"] == "gt_match"
                        and links[j]["type"] == "gather"
                        for j in ids
                    ),
                ),
                ("winner" + str(choice["winner"]), 1),
            ):
                counts[k + "_" + name] += val
    if sorted(idx) != list(range(len(links))):
        raise ValueError("Bundle partition")
    return counts


def changes(base, codes, links):
    c = Counter()
    for a, b, t in zip(base, codes, links, strict=True):
        if a == b:
            continue
        c["changed"] += 1
        kind = (
            "add"
            if not a
            else "drop"
            if not b
            else "flip"
            if a[1] != b[1]
            else "amount"
        )
        label = (
            "unknown"
            if t["source"] == "unmatched"
            else "gather"
            if t["type"] == "gather"
            else "plain"
        )
        c[kind + "_" + label] += 1
    return c


def evaluate(row, n, old, site, truth):
    proof = n["proof"]["initial"]
    ops, links = proof["ops"], proof["correspondence"]
    obj = old["entries"][old["owners"]["no_ease"]]["drawing"]["geometry"]
    graph = structure(obj)
    cache = {}
    scores = {}
    for k in ARMS:
        rules = row["rules"][k]
        entry = row["entries"][row["owners"][k]]
        if k in ARMS[:2]:
            prev = old["entries"][old["owners"][k]]
            if (
                any(prev[u] != v for u, v in entry.items())
                or [orient(t, False) for t in prev["rules"]] != rules
            ):
                raise ValueError("Different controls")
        key = compact(entry["drawing"])
        if key not in cache:
            cache[key] = measure(entry["drawing"], ops, graph)
        if k in ARMS[:2] and site["scores"][k] != cache[key]:
            raise ValueError("Scoring drift")
        stats = score(truth, obj["stitches"], expand(obj, rules), links)
        if (
            stats["all"]["match"] != len(ops)
            or stats["all"]["complete"] != site["complete"]
        ):
            raise ValueError("Match drift")
        g = stats["gather"]
        called = sum(
            bool(r) and t["source"] == "gt_match"
            for r, t in zip(rules, links, strict=True)
        )
        scores[k] = {
            **cache[key],
            "changes": changes(row["rules"]["separate"], rules, links),
            "rules": {
                "actual": g["match"],
                "called": called,
                "unknown": g["pred"] - called,
                "missed": g["match"] - g["kind"],
                "spurious": called - g["kind"],
                "side": g["side"],
                "three": g["three"],
                "other": stats["other_gather"]["three"],
                "other_total": stats["other_gather"]["match"],
            },
        }
    return {k: site[k] for k in ("predicted", "target", "matched", "complete")} | {
        "valid": row["valid"],
        "support": support(row, links),
        "scores": scores,
        "diff_single": sum(
            a != b
            for a, b in zip(
                row["rules"]["single"], row["rules"]["program"], strict=True
            )
        ),
        "unseen": "unseen" in n["tags"],
    }


def gate(rec):
    p = rec["program"]
    a, b = rec["separate"], rec["no_ease"]
    ok = (
        p["excluded"] < min(a["excluded"], b["excluded"])
        and p["clear"] >= a["clear"]
        and p["cut"] <= b["cut"]
        and p["rejected"] <= min(a["rejected"], b["rejected"])
    )
    aligned = ok and p["excluded"] < min(
        rec[k]["excluded"] for k in ("measured", "rotated")
    )
    return {
        "advance": int(ok),
        "aligned": int(aligned),
        "grouped": int(aligned and p["excluded"] < rec["single"]["excluded"]),
    }


def tables(rows):
    total = {
        k: sum(r[k] for r in rows)
        for k in ("predicted", "target", "matched", "complete")
    }
    if len(rows) != 500 or list(total.values()) != [13992, 14266, 10138, 181]:
        raise ValueError("Different cohort")
    rec = {}
    rules = []
    calls = []
    diffs = []
    baseline = [set(r["scores"]["separate"]["exclusions"]) for r in rows]
    for k in ARMS:
        s = [r["scores"][k] for r in rows]
        count = [set(z["exclusions"]) for z in s]
        rec[k] = dict(
            arm=k,
            images=len(rows),
            **total,
            rejected=sum(z["rejected"] for z in s),
            cut=sum(z["cut"] for z in s),
            over=sum(len(z["over"]) for z in s),
            excluded=sum(map(len, count)),
            removed=sum(len(a - b) for a, b in zip(baseline, count, strict=True)),
            new=sum(len(b - a) for a, b in zip(baseline, count, strict=True)),
            clear=sum(
                r["complete"] and not z["rejected"] and not z["exclusions"]
                for r, z in zip(rows, s, strict=True)
            ),
        )
        rules.append(
            dict(arm=k, **{u: sum(z["rules"][u] for z in s) for u in s[0]["rules"]})
        )
        calls.append(
            dict(
                arm=k,
                images=sum(bool(z["changes"]) for z in s),
                **{
                    u: sum(z["changes"].get(u, 0) for z in s)
                    for u in ["changed"]
                    + [
                        i + "_" + j
                        for i in ("add", "drop", "flip", "amount")
                        for j in ("gather", "plain", "unknown")
                    ]
                },
            )
        )
        if k == "program":
            continue

        def vector(x):
            return np.array(
                [len(x["exclusions"]), len(x["over"]), x["cut"], x["rules"]["three"]]
            )

        delta = np.stack(
            [vector(r["scores"]["program"]) - vector(r["scores"][k]) for r in rows]
        )
        for name, col, (mean, lo, hi) in zip(
            ("excluded", "over", "cut", "three"), delta.T, interval(delta), strict=True
        ):
            diffs.append(
                {
                    "control": k,
                    "metric": name,
                    "lower": int((col < 0).sum()),
                    "higher": int((col > 0).sum()),
                    "delta": int(col.sum()),
                    "mean_ppm": int(mean),
                    "lo_ppm": int(lo),
                    "hi_ppm": int(hi),
                }
            )
    sup = []
    for k in ("program", "geometry"):

        def count(key):
            return sum(r["support"].get(key, 0) for r in rows)

        sup.append(
            dict(
                source=k,
                valid=sum(r["valid"][k] for r in rows),
                images=sum(bool(r["support"].get(k + "_groups")) for r in rows),
                total=count("bundles"),
                all_multi=count("multi"),
                available=count("available" if k == "program" else "geometry_groups"),
                **{
                    x: count(k + "_" + x)
                    for x in (
                        "groups",
                        "multi",
                        "edges",
                        "matched",
                        "gathers",
                        "winner0",
                        "winner1",
                        "winner2",
                    )
                },
            )
        )
    return {
        "consensus_screen.csv": list(rec.values()),
        "consensus_rules.csv": rules,
        "consensus_change.csv": calls,
        "consensus_delta.csv": diffs,
        "consensus_support.csv": sup,
        "consensus_gate.csv": [
            dict(**gate(rec), different_sites=sum(r["diff_single"] for r in rows))
        ],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m, n, _, old = [v[0] for v in src.values()]
    if not (
        h["bundle_consensus"]
        == "d4fbd5804c2a10611087aebfadf60e2193d3f8a6b0905ea2dfbd582e064f7932"
        and h["neutral_grade"] == NEUTRAL == old["sources"]["neutral_grade"]
        and h["site_grade"]
        == "ed70b054e8bdd52a39ecbb611a4e7090d4bd8448ebc6f3aedd6795a5febda0b3"
        and m["sources"]["typed_construction"] == h["typed_construction"] == STAMP
        and m["paired"] == n["paired"] == digest(paired / "paired.json")
        and n["refs"] == digest(refs)
        and m["plan"] == digest(PLAN)
    ):
        raise ValueError("Missing controls")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": m["plan"],
        "helpers": {
            **m["helpers"],
            **n["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "audit_construction_anchor",
                    "minimum_seam_radius",
                    "summarize_visual_mates",
                    "seam_reach",
                    "score_rule_recovery",
                    "guard_cut_geometry",
                    "stitch_topology",
                )
            ),
        },
    }
    out = root / "bundle_consensus_grade"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != q.read_bytes()
            for k, v in t.items()
            for q in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Published tables drifted")
        print("Verified bundle screening")
        return
    refs_all = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        a, b, c, d = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            a["input"]["draw"] == b["input"]["draw"] == c["input"]["draw"]
            and a["input"]["typed_construction"]
            == sig["typed_construction"]
            == d["input"]["typed_construction"]
            and d["input"]["neutral_grade"] == sig["neutral_grade"]
        ):
            raise ValueError("Wrong design")
        r = evaluate(a, b, c, d, expected(*reference(refs_all[i - 1])))
        rows.append({"rank": i, "input": sig, **r})
        if i % 50 == 0:
            print("graded", i, flush=True)
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
