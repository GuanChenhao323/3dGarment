"""Join sealed proposal decisions to the fixed independent grades."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from paired_controls import references
from paired_program_peers import DRAW, archive
from predict_stitch_program import digest
from seam_fragments import signature
from select_paired_redraft import CANDIDATES, PROTOCOL, choose
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval
from trace_paired_policy_disagreement import LOOK, study

PICKS = "996dda8cef1f6f5cfa4e180ef7d351e8cd8aec4b944743d4ee4bafcfd4a26d6f"
CROSS = "3374218b542a5ea34b3f2969b63bcb63eb150968e59809ea8de426b30fb0e828"
COMPARE = (
    ("native", "lookup"),
    ("native", "G"),
    ("native", "E"),
    ("lookup", "G"),
    ("lookup", "fallback"),
    ("native", "frozen"),
    ("frozen", "lookup"),
    ("native", "reverse"),
    ("reverse", "lookup"),
    ("native_alt", "lookup_alt"),
)
TEST = ("t2", "complete", "strict", "verified", "joint", "t1_fail", "iou_ppm", "f1_ppm")
METRICS = (
    "generation_rejected",
    "solver_failed",
    "relation_rejected",
    "no_match",
    "matched",
    "n_pred",
    "repair",
    "harm",
    "own",
    "full_rule",
    "correct",
    "other",
    *TEST,
)


def step(r):
    if r["generation_rejected"]:
        return "rejected"
    if not r["complete"]:
        return "partial"
    if not r["t2"]:
        return "length"
    if not r["verified"]:
        return "other"
    return "pass"


def one(p, g, c, target, source):
    d, l, _, _ = source
    if (
        p["input"] != d
        or g["input"] != d
        or c["input"]["draw8"] != d
        or c["input"]["grade8"] != l
        or choose(p["states"]) != p["choices"]
    ):
        raise ValueError("Changed drawings, choices or grades")
    scores = {}
    for k, (a, m) in CANDIDATES.items():
        r = g["results"][a + "_" + m]
        s = p["states"][k]
        if s["usable"]:
            if not (
                r["ok"] + r["no_match"] == 1
                and s["bad"] == r["own_bad"]
                and s["own"] == r["own"]
                and (s["t1"] == "fail") == r["t1_fail"]
            ):
                raise ValueError("Self check drift")
        elif r[s["status"]] != 1:
            raise ValueError("Missing rejection")
        scores[k] = {z: r[z] for z in METRICS}
        scores[k]["accepted"] = int(s["accepted"])
    topology = contour_key(*structure(json.loads(target["geometry_text"])))
    return {
        "input": source,
        "group": hashlib.sha256(repr(topology).encode()).hexdigest(),
        "novel": c["novel"],
        "unseen": c["unseen"],
        "choices": p["choices"],
        "scores": scores,
    }


def get(r, k):
    return r["scores"][r["choices"][k]]


def totals(rows, tag, k):
    vs = [get(r, k) for r in rows]
    score = {m: sum(v[m] for v in vs) for m in (*METRICS, "accepted")}
    for m in ("iou_ppm", "f1_ppm"):
        score[m] = round(score[m] / len(vs))
    return {
        "support": tag,
        "method": k,
        "n": len(rows),
        "program": sum(r["choices"][k] != "G" for r in rows),
        **score,
    }


def effects(rows):
    keys = [(a, b, m) for a, b in COMPARE for m in TEST]
    x = np.array(
        [[get(r, a)[m] - get(r, b)[m] for a, b, m in keys] for r in rows], float
    )
    x /= np.array([1e6 if m.endswith("_ppm") else 1 for a, b, m in keys])
    groups = cluster([r["group"] for r in rows], x)
    out = []
    for (a, b, m), v, (avg, lo, hi), h in zip(
        keys, x.T, interval(x), groups, strict=True
    ):
        if h["groups"] != 325 or h["delta_ppm"] != avg:
            raise ValueError("Group mismatch")
        out.append(
            {
                "method": a,
                "control": b,
                "metric": m,
                "higher": int(sum(v > 0)),
                "lower": int(sum(v < 0)),
                "delta_ppm": int(avg),
                "lo_ppm": int(lo),
                "hi_ppm": int(hi),
                "group_lo": h["lo_ppm"],
                "group_hi": h["hi_ppm"],
            }
        )
    return out


def switches(rows):
    table = []
    for w, n in (("both", 61), ("G", 15), ("E", 15), ("neither", 409)):

        def category(r):
            a, b = (get(r, k)["verified"] for k in ("G", "E"))
            return "both" if a and b else "G" if a else "E" if b else "neither"

        group = [r for r in rows if category(r) == w]
        if len(group) != n:
            raise ValueError("Verification overlap changed")
        for side in ("G", "E"):
            for stage in ("rejected", "partial", "length", "other", "pass"):
                sel = [r for r in group if step(get(r, side)) == stage]
                if not sel:
                    continue
                table.append(
                    {
                        "winner": w,
                        "side": side,
                        "stage": stage,
                        "n": len(sel),
                        "G_accept": sum(get(r, "G")["accepted"] for r in sel),
                        "E_accept": sum(get(r, "E")["accepted"] for r in sel),
                        "native_E": sum(r["choices"]["native"] == "E" for r in sel),
                        "native_verified": sum(
                            get(r, "native")["verified"] for r in sel
                        ),
                        "lookup_verified": sum(
                            get(r, "lookup")["verified"] for r in sel
                        ),
                        "miss_first_accepted": sum(
                            not get(r, "native")["verified"] and get(r, "G")["accepted"]
                            for r in sel
                        ),
                        "miss_both_declined": sum(
                            not get(r, "native")["verified"]
                            and not get(r, "G")["accepted"]
                            and not get(r, "E")["accepted"]
                            for r in sel
                        ),
                    }
                )
    return table


def decision(data, pairs):
    limits = [
        p
        for p in pairs
        if (p["method"], p["control"], p["metric"]) == ("native", "lookup", "verified")
    ]
    bound = min(limits[0]["lo_ppm"], limits[0]["group_lo"])

    def gap(k, sign=1):
        return min(
            sign * (data["native"][k] - data[b][k]) for b in ("lookup", "G", "E")
        )

    ok = (
        bound > 0
        and gap("verified") > 0
        and gap("joint") >= 0
        and gap("t1_fail", -1) >= 0
        and min(gap("iou_ppm"), gap("f1_ppm")) >= -5000
    )
    return {
        "lower_ppm": bound,
        "verified": gap("verified"),
        "joint": gap("joint"),
        "cut_saved": gap("t1_fail", -1),
        "iou_ppm": gap("iou_ppm"),
        "f1_ppm": gap("f1_ppm"),
        "advance": int(ok),
    }


def tables(rows):
    scores = []
    for tag, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        sel = [r for r in rows if tag == "all" or r[tag]]
        if len(sel) != n:
            raise ValueError("Missing cases")
        scores.extend(totals(sel, tag, k) for k in rows[0]["choices"])
    data = {r["method"]: r for r in scores if r["support"] == "all"}
    for k, base in {
        "G": (141, 109, 76, 63),
        "P": (126, 104, 73, 58),
        "E": (126, 108, 76, 64),
    }.items():
        if tuple(data[k][m] for m in ("complete", "t2", "verified", "joint")) != base:
            raise ValueError("Original endpoint drift")
    pairs = effects(rows)
    gate = decision(data, pairs)
    gate["novel"] = sum(get(r, "native")["verified"] for r in rows if r["novel"])
    oracles = []
    for k in ("P", "E"):
        oracles.append(
            {
                "alternate": k,
                **{
                    m: sum(max(get(r, "G")[m], get(r, k)[m]) for r in rows)
                    for m in ("complete", "t2", "strict", "verified", "joint")
                },
            }
        )
    return {
        "redraft_scores.csv": scores,
        "redraft_pairs.csv": pairs,
        "redraft_gate.csv": [gate],
        "redraft_overlap.csv": switches(rows),
        "redraft_upper.csv": oracles,
    }


def run(val, refs, draw, lookup, root, first, published):
    cases, _, df, lf = study(val, refs, draw, lookup)
    pick = root / "redraft_select"
    cross = root / "cross_generator"
    out = root / "redraft_grade"
    if (
        digest(pick / "all/done.json") != PICKS
        or digest(cross / "all/done.json") != CROSS
    ):
        raise ValueError("Expected sealed selection and topology")
    meta, pf = inputs(pick, "all", "select_paired_redraft")
    _, cf = inputs(cross, "all", "cross_generator_coverage")
    if meta["plan"] != digest(PROTOCOL):
        raise ValueError("Changed decisions")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": meta["plan"],
        "picks": PICKS,
        "cross": CROSS,
        "draw": DRAW,
        "lookup": LOOK,
        "refs": digest(refs),
        "helpers": signature(
            (
                "select_paired_redraft",
                "cluster_plan_rules",
                "summarize_visual_mates",
                "stitch_topology",
                "paired_controls",
                "draw_port_stream",
                "paired_program_peers",
                "trace_paired_policy_disagreement",
                "compare_vertex_transfer",
                "check_plan_evidence",
            )
        ),
    }
    targets = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        return one(
            checked(pick, pf, i),
            checked(lookup, lf, i),
            checked(cross, cf, i),
            targets[cases[i - 1]["garment_id"]],
            [f[name] for f in (df, lf, pf, cf)],
        )

    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        if old != stamp or any(
            r
            != {
                "rank": i,
                "source": digest(out / "protocol.json"),
                **evaluate(i, f"case_{i:03d}.json"),
            }
            for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Per-design grades changed")
        if any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in tables(rows).items()
        ):
            raise ValueError("Changed public reports")
        print("Verified paired decisions, grades and reports")
        return
    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
