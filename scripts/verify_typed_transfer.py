"""Measure the effect of predicted operations at the original geometric correspondence."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_neutral_joint import METRICS, geometry, program
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from run_free_boundary import mapping_of
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from score_stitch_vertex import grade
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

CONTROL = "fbeb24bae490f994e3ec6ab287d34b755c33c029a0e3d5bde28d6d72d31ecc01"
SOURCES = {
    "typed_transfer": "transfer_typed_links",
    "neutral_grade": "grade_neutral_joint",
    "draw": "draw_conditional_links",
    "topology": "grade_conditional_links",
    "neutral_joint": "project_neutral_joint",
}
NEW = ("typed", "mode", "shuffled")
OLD = ("equal", "separate", "categorical")


def evaluate(rows, sig, ref):
    pred, prior, b, top, frozen = rows
    if not (
        pred["input"]["draw"] == prior["input"]["draw"] == sig["draw"]
        and pred["input"]["neutral_joint"]
        == prior["input"]["neutral_joint"]
        == sig["neutral_joint"]
        and prior["input"]["topology"] == sig["topology"]
        and frozen["input"]["plans"] == b["input"] == top["input"][0]
    ):
        raise ValueError("Mismatched drawings")
    d = b["drawings"][b["owners"]["joint"]]["free"]["drawing"]
    exact = top["results"]["joint"]["exact"]
    scores = {k: prior["scores"][k] for k in OLD}
    proof = {}
    if d["status"] != "ok":
        if (
            pred.get("rejection") != d["status"]
            or not scores["equal"]["generation_rejected"]
        ):
            raise ValueError("Different rejection")
        return {**scores, **dict.fromkeys(NEW, scores["equal"])}, proof
    pair = reference(ref)
    target = expected(*pair)
    base, tr, p = grade(d, *pair, None)
    if compact(tr) != compact(prior["proof"]["initial"]):
        raise ValueError("Changed geometric match")
    trace = as_trace(tr)
    obj = d["geometry"]
    ctx = mapping_of(p, ref, trace)
    issues = failures(p)
    cache = {
        compact([v, frozen["solutions"][k]]): k for k, v in frozen["rules"].items()
    }
    for m in NEW:
        codes = pred["rules"][m]
        sol = pred["solutions"][m]
        key = compact([codes, sol])
        if key in cache:
            owner = cache[key]
            scores[m] = scores[owner] if owner in scores else prior["scores"][owner]
            proof[m] = {"reused": owner}
        else:
            z, q, proof[m] = geometry(p, ctx, trace, base, issues, sol, exact)
            scores[m] = program(
                q, z, expand(obj, codes), target, obj["stitches"], trace, exact
            )
            cache[key] = m
        if scores[m]["peak_um"] > 10000 or scores[m]["joint"] > scores[m]["verified"]:
            raise ValueError("Budget or verification drift")
    return scores, proof


def decision(scores, pairs):
    full = {r["method"]: r for r in scores if r["support"] == "all"}
    a, b = full["typed"], full["mode"]
    relevant = [
        r
        for r in pairs
        if r["support"] == "all"
        and r["metric"] == "joint"
        and r["control"] in ("mode", "shuffled")
    ]
    if len(relevant) != 2:
        raise ValueError("Missing controls")
    joint = all(min(r["lo_ppm"], r["graph_lo"]) > 0 for r in relevant)
    safe = a["verified"] >= b["verified"] and a["t1_fail"] <= b["t1_fail"]
    fidelity = all(a[k] >= b[k] for k in ("iou_sum", "f1_sum"))
    return {
        "joint": int(joint),
        "safe": int(safe),
        "fidelity": int(fidelity),
        "replace": int(joint and safe and fidelity),
    }


def tables(rows):
    scores = []
    pairs = []
    for tag, n in (("all", 500), ("unseen", 111)):
        group = [r for r in rows if tag in r["tags"]]
        if len(rows) == 500 and len(group) != n:
            raise ValueError("Denominator")
        if not group:
            continue
        for m in (*NEW, *OLD):
            g = [r["scores"][m] for r in group]
            sums = {k: sum(s[k] for s in g) for k in g[0]}
            sums["peak_um"] = max(s["peak_um"] for s in g)
            sums.update(iou_sum=sums["iou_ppm"], f1_sum=sums["f1_ppm"])
            for k in ("iou_ppm", "f1_ppm", "cd_um"):
                sums[k] = round(sums[k] / len(g))
            scores.append({"support": tag, "method": m, "n": len(g), **sums})
            if m == "typed" or len(rows) != 500:
                continue
            delta = np.array(
                [
                    [r["scores"]["typed"][k] - r["scores"][m][k] for k in METRICS]
                    for r in group
                ]
            )
            for j, k in enumerate(METRICS):
                if k.endswith("_ppm"):
                    delta = delta.astype(float)
                    delta[:, j] /= 1e6
            pooled = cluster([r["exact"] for r in group], delta)
            for k, col, (avg, lo, hi), t in zip(
                METRICS, delta.T, interval(delta), pooled, strict=True
            ):
                if avg != t["delta_ppm"]:
                    raise ValueError("Estimator mismatch")
                pairs.append(
                    {
                        "support": tag,
                        "control": m,
                        "metric": k,
                        "n": len(g),
                        "higher": int(sum(col > 0)),
                        "lower": int(sum(col < 0)),
                        "delta_ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                        "groups": t["groups"],
                        "graph_lo": t["lo_ppm"],
                        "graph_hi": t["hi_ppm"],
                    }
                )
    data = {"typed_transfer_scores.csv": scores}
    if pairs:
        data.update(
            {
                "typed_transfer_pairs.csv": pairs,
                "typed_transfer_decision.csv": [decision(scores, pairs)],
            }
        )
    return data


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    m = src["typed_transfer"][0]
    a = src["neutral_grade"][0]
    if not (
        hashes["neutral_grade"] == CONTROL
        and m["plan"] == digest(Path("docs/typed-transfer.md"))
        and m["paired"] == a["paired"] == digest(paired / "paired.json")
        and a["refs"] == digest(refs)
        and all(
            digest(root / k / "all/done.json") == v
            for s in (m, a)
            for k, v in s["sources"].items()
        )
    ):
        raise ValueError("Stale control or predictions")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {
            **a["helpers"],
            **m["helpers"],
            **signature((*SOURCES.values(), "marginal_draw")),
        },
        "sources": hashes,
        "plan": m["plan"],
    }
    out = root / "typed_verify"
    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        if old != stamp:
            raise ValueError("Changed grades")
        for k, t in tables([checked(out, idx, i) for i in range(1, 501)]).items():
            if (
                render(t) != (out / "all" / k).read_bytes()
                or render(t) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed tables")
        print("Verified same-drawing projections")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        filename = f"case_{i:03d}.json"
        sig = {k: f[filename] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        scores, proof = evaluate(items, sig, truth[i - 1])
        rows.append(
            {
                "rank": i,
                "input": sig,
                "scores": scores,
                "proof": proof,
                "exact": items[1]["exact"],
                "tags": items[1]["tags"],
            }
        )
        if i % 25 == 0:
            print("verified", i, flush=True)
    data = tables(rows)
    seal(out, stamp, rows, first, data)
    print(render(data["typed_transfer_scores.csv"][:6]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
