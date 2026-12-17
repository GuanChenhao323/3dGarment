"""Compare allocations with the same original Free correspondence."""

import argparse
from pathlib import Path

import numpy as np
from audit_construction_anchor import CATEGORIES, NEUTRAL, OUTPUT
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from construction_excess import ANCHOR, errors
from draw_port_stream import checked
from draw_supported_ease import ARMS as NEW
from free_boundary_lengths import restore
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort, displacement
from score_rule_recovery import pair
from score_stitch_program import parse_output, reference
from score_stitch_vertex import compare
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

DRAW = "1959e5986e5e8205af53a9a8f77e6f414226ac0c8515fa08ca8a7cf9779dbbea"
EXCESS = "6a4ad5ab7e663d274d8fb98e592a52488812246ff233452e09fb893635f2ff5e"
SOURCES = {
    "supported_ease": "draw_supported_ease",
    "construction_excess": "construction_excess",
    "construction_anchor": "audit_construction_anchor",
    "typed_construction": "draw_typed_construction",
    "neutral_grade": "grade_neutral_joint",
}
ARMS = (*NEW, "early", "no_ease")
METRICS = ("bad", "excess_nm", "edge_nm", "pass")


def validate(s, p):
    items = {
        k: r["entries"][r["owners"][k]]
        for k, r in [(k, s if k in NEW else p) for k in ARMS]
    }
    f, e = items["early"], items["no_ease"]
    affected = {
        str(i)
        for i, (x, y) in enumerate(zip(f["goal"], e["goal"], strict=True))
        if x != y
    }
    if affected != set(s["fractions"]):
        raise ValueError("Wrong interventions")
    for k, item in items.items():
        if not (
            item["drawing"]["status"] == item["solution"]["status"] == "ok"
            and item["rules"] == f["rules"]
            and item["drawing"]["geometry"]["stitches"]
            == f["drawing"]["geometry"]["stitches"]
        ):
            raise ValueError("Unexpected execution")
        if k not in NEW:
            continue
        budget = 0
        for j, (x, y, z) in enumerate(
            zip(f["goal"], e["goal"], item["goal"], strict=True)
        ):
            t = s["fractions"].get(str(j), {}).get(k, 0)
            if not 0 <= t <= 1 or any(
                np.float32(b + t * (a - b)).item() != c
                for a, b, c in zip(x, y, z, strict=True)
            ):
                raise ValueError("Changed goal")
            if x != y:
                budget += abs(z[0] - z[1])
        if k in ("supported", "uniform") and abs(budget - s["budget"]) > 0.001:
            raise ValueError("Different budget")
    return items


def score_row(bad, data, full, base, early):
    return {
        "bad": len(bad),
        "pass": int(full and not bad),
        "excess_nm": sum(d[0] for d in data),
        "edge_nm": sum(d[1] for d in data),
        "gain_base": len(base - bad),
        "loss_base": len(bad - base),
        "gain_early": len(early - bad),
        "loss_early": len(bad - early),
    }


def evaluate(s, x, a, p, n, gt):
    items = validate(s, p)
    t = n["proof"]["initial"]
    ops = t["ops"]
    index = {pair(*v[1:3]): j for j, v in enumerate(ops)}
    stitches = items["early"]["drawing"]["geometry"]["stitches"]
    obs = []
    fractions = []
    for i, (st, m) in enumerate(zip(stitches, t["correspondence"], strict=True)):
        cat = "unmatched"
        if m["source"] != "unmatched":
            u, v = map(tuple, st[:2])
            j = index.pop(pair(u, v))
            cat = a["categories"][j]
            lo, hi = [gt.edge(tuple(z)).length() for z in m["gt"]]
            obs.append((j, u, v, lo, hi))
        if str(i) in s["fractions"]:
            fractions.append({"category": cat, **s["fractions"][str(i)]})
    if (
        index
        or [r[0] for r in obs] != [z["index"] for z in x["events"]]
        or x["group"] != n["exact"]
    ):
        raise ValueError("Wrong correspondence")
    result = {}
    cache = {}
    b, h = [set(a["scores"][k]["post"]) for k in ("no_ease", "early")]
    for k, bad, j in (("early", h, 0), ("no_ease", b, 1)):
        data = [t["errors"][1][j] for t in x["events"]]
        key = compact([items[k]["drawing"], items[k]["solution"]])
        cache[key] = result[k] = score_row(bad, data, a["complete"], b, h)
    changed = {}
    for k in NEW:
        item = items[k]
        d = item["drawing"]
        changed[k] = int(d != items["supported"]["drawing"])
        key = compact([d, item["solution"]])
        if key not in cache:
            raw = parse_output(compact(d["geometry"]), "geometry")[0]
            q = restore(raw, **item["solution"]["step"])
            if displacement(raw, q) > 10.00001:
                raise ValueError("Movement")
            bad = compare(q, ops)
            data = [
                errors(q.edge(u).length(), q.edge(v).length(), lo, hi)
                for j, u, v, lo, hi in obs
            ]
            cache[key] = score_row(bad, data, a["complete"], b, h)
        result[k] = cache[key]
    return {
        **{k: a[k] for k in ("complete", "correct", "treated")},
        "group": x["group"],
        "matched": len(obs),
        "predicted": len(stitches),
        "fractions": fractions,
        "scores": result,
        "changed": changed,
    }


def decision(scores, pairs):
    def improves(control, metric):
        v = next(p for p in pairs if p["control"] == control and p["metric"] == metric)
        return max(v["hi"], v["group_hi"]) < 0

    s, u, n = [scores[k] for k in ("supported", "uniform", "no_ease")]
    a = improves("early", "bad")
    b = improves("no_ease", "excess_nm")
    c = s["edge_nm"] <= n["edge_nm"]
    d = (
        s["bad"] < u["bad"]
        and s["excess_nm"] <= u["excess_nm"]
        and s["pass"] >= u["pass"]
    )
    return {
        "violations": int(a),
        "excess": int(b),
        "edges": int(c),
        "proceed": int(a and b and c),
        "location": int(a and b and c and d),
    }


def tables(rows):
    scores = []
    for tag, n in (
        ("all", 500),
        ("complete", 181),
        ("correct", 94),
        ("treated", 218),
        ("different", None),
    ):
        group = [
            r
            for r in rows
            if tag == "all"
            or (r["changed"]["uniform"] if tag == "different" else r[tag])
        ]
        if n is not None and len(group) != n:
            raise ValueError("Missing designs")
        for k in ARMS:
            scores.append(
                {
                    "support": tag,
                    "method": k,
                    "n": len(group),
                    "matched": sum(t["matched"] for t in group),
                    "predicted": sum(t["predicted"] for t in group),
                    "different": sum(t["changed"].get(k, 0) for t in group)
                    if k in NEW
                    else -1,
                    **{
                        m: sum(t["scores"][k][m] for t in group)
                        for m in rows[0]["scores"][k]
                    },
                }
            )
    splits = []
    for cat in ("all", *CATEGORIES[:5], "unmatched"):
        events = [
            e
            for r in rows
            for e in r["fractions"]
            if cat == "all" or cat == e["category"]
        ]
        for k in NEW:
            splits.append(
                {
                    "category": cat,
                    "method": k,
                    "n": len(events),
                    "zero": sum(e[k] == 0 for e in events),
                    "full": sum(e[k] == 1 for e in events),
                    "partial": sum(0 < e[k] < 1 for e in events),
                }
            )
    total = {v["method"]: v for v in scores if v["support"] == "all"}
    if (total["early"]["matched"], total["early"]["predicted"], splits[0]["n"]) != (
        10138,
        13992,
        680,
    ):
        raise ValueError("Lost matches")
    keys = [(k, m) for k in ARMS[1:] for m in METRICS]
    scale = np.array([1e6 if m.endswith("_nm") else 1 for k, m in keys])
    d = (
        np.array(
            [
                [r["scores"]["supported"][m] - r["scores"][k][m] for k, m in keys]
                for r in rows
            ]
        )
        / scale
    )
    pooled = cluster([r["group"] for r in rows], d)
    pairs = []
    for (k, m), v, (delta, lo, hi), c in zip(
        keys, d.T, interval(d), pooled, strict=True
    ):
        if c["groups"] != 325 or c["delta_ppm"] != delta:
            raise ValueError("Wrong bootstrap")
        pairs.append(
            {
                "control": k,
                "metric": m,
                "unit": "nm" if m.endswith("_nm") else "ppm",
                "n": len(rows),
                "lower": int(sum(v < 0)),
                "higher": int(sum(v > 0)),
                "delta": int(delta),
                "lo": int(lo),
                "hi": int(hi),
                "groups": 325,
                "group_lo": c["lo_ppm"],
                "group_hi": c["hi_ppm"],
            }
        )
    return {
        "supported_scores.csv": scores,
        "supported_fractions.csv": splits,
        "supported_pairs.csv": pairs,
        "supported_gate.csv": [decision(total, pairs)],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    h = [digest(root / k / "all/done.json") for k in src]
    n = src["neutral_grade"][0]
    if (
        h != [DRAW, EXCESS, ANCHOR, OUTPUT, NEUTRAL]
        or n["paired"] != digest(paired / "paired.json")
        or n["refs"] != digest(refs)
    ):
        raise ValueError("Stale inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **src["construction_excess"][0]["helpers"],
            **src["supported_ease"][0]["helpers"],
            **signature(
                (*SOURCES.values(), "cluster_plan_rules", "summarize_visual_mates")
            ),
        },
        "sources": h,
        "plan": digest(Path("docs/supported-ease.md")),
    }
    out = root / "supported_grade"
    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, idx, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed totals")
        print("Verified supported allocations")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        s, x, a, p, b = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if (
            s["input"]["typed_construction"] != sig["typed_construction"]
            or any(x["input"][k] != sig[k] for k in x["input"])
            or any(
                a["input"][k] != sig[k] for k in ("typed_construction", "neutral_grade")
            )
        ):
            raise ValueError("Unpaired change")
        result = evaluate(s, x, a, p, b, reference(truth[i - 1])[0])
        rows.append({"rank": i, "input": sig, **result})
        if i % 100 == 0:
            print("measured", i, flush=True)
    t = {} if first else tables(rows)
    seal(out, stamp, rows, first, t)
    if not first:
        print(render(t["supported_gate.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
