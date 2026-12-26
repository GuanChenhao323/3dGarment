"""Recheck all generated stitches and measure the effect of placement conditioning."""

import argparse
import json
from pathlib import Path

from cluster_plan_rules import cluster
from grade_typed_links import METRICS, SUPPORT, diagnostic, tally
from predict_stitch_program import digest, read, record_json
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature

from experiments.structure import predict_height_routing as pred

old = pred.old
STUDY = "height_grade"
HISTORY = "6cecdede8caffdfb695f1653629e9d0a90a057243f5845e87946223f3a4d540e"
ARMS = (*pred.ARMS, "regional")
COMPARE = ("incidence", "oriented", "exact", "complete", "named")
RULES = (
    "target",
    "pred",
    "match",
    "hits",
    "complete",
    "named",
    "mode_hits",
    "mode_named",
)


def grade(plan, target, truth):
    stats = tally(plan, target, [])
    r = diagnostic(plan, truth)
    s = r["operations"]
    result = {
        **{m: stats[m] for m in METRICS},
        **{m: s[m] for m in ("target", "pred", "match", "complete")},
        "hits": s["three"],
        "named": s["full_rule"],
        "mode_named": r["mode"]["full_rule"],
        "mode_hits": r["mode"]["three"],
    }
    if not (
        result["named"] <= result["complete"] <= result["valid"]
        and result["hits"] <= result["match"] <= min(s["target"], s["pred"])
        and result["exact"] <= result["oriented"] <= result["incidence"]
    ):
        raise ValueError("Inconsistent grade")
    result.update(
        failed=1 - result["valid"],
        missing=1 - result["complete"],
        wrong=result["complete"] - result["named"],
    )
    return result


def evaluate(items, sig, ref):
    new, control, history = items
    if (
        new["input"] != sig[1]
        or history["input"][0] != sig[1]
        or set(new["plans"]) != set(pred.ARMS)
    ):
        raise ValueError("Different regional control")
    target = old.structure(json.loads(ref["geometry_text"]))
    truth = expected(*reference(ref))
    outputs = {
        k: grade(plan, target, truth)
        for k, plan in {**new["plans"], "regional": control["plans"]["typed"]}.items()
    }
    if any(
        outputs["regional"][m] != history["generated"]["typed"][m]
        for m in (*METRICS, *RULES)
    ):
        raise ValueError("Regional reproduction mismatch")
    return {**{k: history[k] for k in ("unseen", "novel", "group")}, "outputs": outputs}


def decision(t):
    all_h = t["all", "height"]
    result = {
        "orders": int(
            all_h["oriented"]
            >= 5 + max(t["all", a]["oriented"] for a in ("reverse", "mean", "shift"))
        ),
        "novel": int(
            t["novel", "height"]["oriented"]
            > max(t["novel", a]["oriented"] for a in ("reverse", "mean"))
        ),
        "programs": int(
            all_h["named"] >= max(t["all", a]["named"] for a in ("mean", "regional"))
        ),
    }
    return {**result, "draw": int(all(result.values()))}


def tables(rows):
    totals = {}
    pairs = []
    for g, n in SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Different support")
        for k in ARMS:
            results = [r["outputs"][k] for r in seq]
            totals[g, k] = {
                "group": g,
                "arm": k,
                "n": n,
                **{m: sum(row[m] for row in results) for m in results[0]},
            }
        keys = [(a, m) for a in ARMS[1:] for m in COMPARE]
        delta = [
            [r["outputs"]["height"][m] - r["outputs"][a][m] for a, m in keys]
            for r in seq
        ]
        stats = cluster([r["group"] for r in seq], delta)
        for (a, m), d, t in zip(keys, zip(*delta, strict=True), stats, strict=True):
            pairs.append(
                {
                    "group": g,
                    "control": a,
                    "metric": m,
                    "gain": d.count(1),
                    "loss": d.count(-1),
                    "groups": t["groups"],
                    "delta": t["delta_ppm"],
                    "lo": t["lo_ppm"],
                    "hi": t["hi_ppm"],
                }
            )
    return {
        "height_scores.csv": list(totals.values()),
        "height_pairs.csv": pairs,
        "height_gate.csv": [decision(totals)],
    }


def run(root, paired, refs, archive, published):
    old.private(root)
    info = read(root / pred.STUDY / "protocol.json")
    parent = read(root / "regional_grade/protocol.json")
    if (
        info["paired"] != digest(paired / "paired.json")
        or parent["paired"] != info["paired"]
        or parent["refs"] != digest(refs)
        or parent["predictions"] != info["control"]
        or info["control"] != pred.CONTROL
        or info["code"] != digest(Path(pred.__file__))
        or info["spec"] != digest(pred.fit.SPEC)
    ):
        raise ValueError("Changed analysis inputs")
    archives = {
        pred.STUDY: archive,
        "regional_draw": pred.CONTROL,
        "regional_grade": HISTORY,
    }
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    tag = {
        "code": digest(Path(__file__)),
        "spec": info["spec"],
        "archives": archives,
        "refs": parent["refs"],
        "paired": info["paired"],
        "modules": [digest(Path(m.__file__)) for m in (pred, old, pred.archive)],
        "helpers": signature(
            (
                "cluster_plan_rules",
                "grade_typed_links",
                "grade_conditional_links",
                "score_coupled_images",
                "score_stitch_program",
                "score_rule_recovery",
                "stitch_topology",
                "score_prefix_beam",
                "audit_sewn_order",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", tag)
    if read(out / "protocol.json") != tag:
        raise ValueError("Changed protocol")
    rows = []
    for i, ref in enumerate(old.cohort(paired, refs), 1):
        sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
        items = [old.checked(p, idx, i) for p, idx in arc]
        rows.append({"rank": i, "input": sig, **evaluate(items, sig, ref)})
        if i == 8:
            pred.archive.save(out, "first", rows, published)
        if i % 50 == 0:
            print(i, flush=True)
    pred.archive.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
