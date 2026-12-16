"""Cross-check the frozen comparisons before attributing verification gains to ratios."""

import argparse
import functools
import json
import operator
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_gather_attribution import ARMS, deduplicate
from draw_port_stream import checked
from grade_conditional_links import STRATA
from grade_simultaneous import self_check
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from trace_plan_rules import cell, outcome, owners
from verify_conditional_links import PIN, SELF, inspect

from sewable.gen.stitch_program import compact

ARCHIVES = {
    "draw": "draw_conditional_links",
    "controls": "verify_conditional_links",
    "garments": "verify_conditional_links",
    "topology": "grade_conditional_links",
    "intent_rules": "trace_plan_rules",
    "plan_clusters": "cluster_plan_rules",
    "gather_draw": "draw_gather_attribution",
}
COMPARE = (
    ("separate", "fixed"),
    ("fixed", "equal"),
    ("separate", "local"),
    ("local", "equal"),
)
METRICS = (
    "verified",
    "joint",
    "exact_joint",
    "complete",
    "t2",
    "strict",
    "full_rule",
    "nonmodal_hit",
    "fixed_other",
    "pinned_over",
    "iou_ppm",
    "f1_ppm",
)
RATE = ("iou_ppm", "f1_ppm")


def replay(data, sig, ref):
    d = data["gather_draw"]
    old = data["intent_rules"]
    group = data["plan_clusters"]
    base = data["draw"]["drawings"]["conditional"]
    top = data["topology"]["results"]["conditional"]
    if (
        any(sig[k] != v for k, v in old["input"].items())
        or group["input"]["intent_rules"] != sig["intent_rules"]
        or d["input"] != [sig["draw"], data["draw"]["input"]]
        or deduplicate(d["rules"]) != d["owners"]
    ):
        raise ValueError("Mismatched rows")
    gt = reference(ref)
    truth = expected(*gt)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    anchor = data["garments"]["proof"]["conditional"]["initial"]
    scores = {}
    proofs = {}
    for k in ARMS:
        who = d["owners"][k]
        if k in ("separate", "equal"):
            item, initial, _ = owners(data, "rules", k)
            ev = data["controls"]["scores"][k]
            proofs[k] = {"archive": k}
        elif who != k:
            scores[k] = scores[who]
            proofs[k] = {"owner": who}
            continue
        else:
            item = d["entries"][k]
            fields, proofs[k] = inspect(ref, target, gt, item, top["exact"])
            extra = self_check(item, base["free"], anchor)
            ev = {**fields, **{f: extra[f] for f in SELF + PIN}}
            initial = proofs[k]["initial"]
        if item["rules"] != d["rules"][k]:
            raise ValueError("Changed instructions")
        z = outcome(truth, item, initial, ev, top, anchor["correspondence"])
        if k in ("separate", "equal") and (
            z != old["results"][k]
            or any(group[k][f] != v for f, v in {**ev, **z}.items() if f in group[k])
        ):
            raise ValueError("Failed attribution baseline")
        scores[k] = {**ev, **z}
    return scores, proofs


def overlap(g, metric):
    rows = []
    for category in ("all", "none", "modal", "nonmodal"):
        for tag in ("gain", "loss", "both", "neither"):
            subset = [
                r
                for r in g
                if cell(r["separate"][metric], r["equal"][metric]) == tag
                and (
                    category == "all"
                    or category
                    == (
                        "nonmodal"
                        if r["separate"]["other"]
                        else "modal"
                        if r["separate"]["gathers"]
                        else "none"
                    )
                )
            ]
            rows.append(
                {
                    "support": "all",
                    "metric": metric,
                    "split": category,
                    "method": tag,
                    "n": len(subset),
                    "fixed": sum(r["fixed"][metric] for r in subset),
                    "local": sum(r["local"][metric] for r in subset),
                    "both": sum(
                        r["fixed"][metric] * r["local"][metric] for r in subset
                    ),
                }
            )
    return rows


def tables(rows, first):
    scores = []
    pairs = []
    clusters = []
    for tag, n in STRATA.items():
        cases = [r for r in rows if tag in r["tags"]]
        g = [r["scores"] for r in cases]
        if not first and len(g) != n:
            raise ValueError("Wrong support")
        if not g:
            continue
        n = len(g)
        for k in ARMS:
            totals = {f: sum(r[k][f] for r in g) for f in g[0][k]}
            for f in RATE:
                totals[f] = round(totals[f] / n)
            scores.append(dict(support=tag, method=k, n=n, **totals))
        w = np.random.default_rng(1212).multinomial(n, np.full(n, 1 / n), size=10000)
        for a, b in COMPARE:
            z = np.array([[r[a][k] - r[b][k] for k in METRICS] for r in g], dtype=float)
            val = z / np.array([1e6 if k in RATE else 1 for k in METRICS])
            ci = np.quantile(w @ val / n, [0.025, 0.975], axis=0)
            for f, x, d, lim in zip(METRICS, z.T, val.T, ci.T, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "method": a,
                        "control": b,
                        "metric": f,
                        "n": n,
                        "higher": int(sum(x > 0)),
                        "lower": int(sum(x < 0)),
                        "same": int(sum(x == 0)),
                        "delta_ppm": round(1e6 * d.mean()),
                        "lo_ppm": round(1e6 * lim[0]),
                        "hi_ppm": round(1e6 * lim[1]),
                    }
                )
            if not first and tag == "all":
                labels = [r["target"] for r in cases]
                for f, info in zip(
                    METRICS[:-2], cluster(labels, val[:, :-2]), strict=True
                ):
                    clusters.append(
                        dict(support=tag, method=a, control=b, metric=f, n=n, **info)
                    )
    table = {
        "scores.csv": scores,
        "pairs.csv": pairs,
        "overlap.csv": functools.reduce(
            operator.iadd,
            (overlap([r["scores"] for r in rows], k) for k in ("verified", "joint")),
            [],
        ),
    }
    if clusters:
        table["clusters.csv"] = clusters
    return table


def run(paired, refs, root, first):
    private(root)
    meta = {}
    files = {}
    for k, name in ARCHIVES.items():
        meta[k], files[k] = inputs(root / k, "all", name)
    info = meta["intent_rules"]
    if (
        meta["gather_draw"]["plan"] != digest(Path("docs/gather-attribution.md"))
        or info["paired"] != digest(paired / "paired.json")
        or info["refs"] != digest(refs)
        or meta["gather_draw"]["paired"] != info["paired"]
    ):
        raise ValueError("Changed cohort")
    out = root / "gather_grade"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **{k: v for m in meta.values() for k, v in m["helpers"].items()},
                **signature(tuple(ARCHIVES.values())),
            },
            "modules": info["modules"],
            "sources": {k: digest(root / k / "all/done.json") for k in ARCHIVES},
            "refs": info["refs"],
            "paired": info["paired"],
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "grade_gather_attribution")[1]
    truth = cohort(paired, refs)
    rows = []
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        inputs_ = {k: checked(root / k, ff, i) for k, ff in files.items()}
        sig = {k: ff[name] for k, ff in files.items()}
        scores, proof = replay(inputs_, sig, truth[i - 1])
        row = json.loads(
            compact(
                {
                    "source": h,
                    "rank": i,
                    "input": sig,
                    "tags": inputs_["intent_rules"]["tags"],
                    "target": inputs_["plan_clusters"]["target"]["exact"],
                    "scores": scores,
                    "proof": proof,
                }
            )
        )
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if i % 25 == 0:
            print("grade", i, flush=True)
    finish(out, "first" if first else "all", saved, tables(rows, first))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
