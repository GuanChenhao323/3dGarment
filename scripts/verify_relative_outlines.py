"""Grade sealed outline projections and require the original initial matches."""

import argparse
import json
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_conditional_links import STRATA
from grade_simultaneous import self_check
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from project_relative_outlines import ARMS, drawings, originals
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from trace_plan_rules import cell, outcome
from verify_conditional_links import SELF, inspect

from sewable.gen.stitch_program import compact

SOURCES = {
    "draw": "draw_conditional_links",
    "draw_outlines": "draw_relative_outlines",
    "project_outlines": "project_relative_outlines",
    "grade_outlines": "grade_relative_outlines",
    "garments": "verify_conditional_links",
    "topology": "grade_conditional_links",
    "intent_links": "trace_plan_rules",
    "plan_clusters": "cluster_plan_rules",
}
PAIRS = (("relative", "individual"), ("relative", "free"), ("individual", "free"))
RATE = ("iou_ppm", "f1_ppm")
METRICS = (
    "verified",
    "complete",
    "t2",
    "strict",
    "t1_fail",
    "joint",
    "exact_joint",
    "full_rule",
    "fixed",
    "harmed",
    "over",
    *RATE,
)


def replay(data, sig, ref):
    base = data["draw"]
    new = data["draw_outlines"]
    initial = data["grade_outlines"]
    projected = data["project_outlines"]
    frozen = data["garments"]
    old = data["intent_links"]
    top = data["topology"]["results"]["joint"]
    if not (
        projected["input"] == [sig["draw"], sig["draw_outlines"]]
        and initial["input"] == [sig["draw_outlines"], sig["draw"], sig["garments"]]
        and all(sig[k] == v for k, v in old["input"].items())
        and data["plan_clusters"]["input"]["garments"] == sig["garments"]
        and projected["rules"] == originals(base)[0]["rules"]
        and initial["tags"] == old["tags"] == frozen["tags"]
    ):
        raise ValueError("Inconsistent grading archives")
    truth = reference(ref)
    requests = expected(*truth)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    scores = {}
    proofs = {}
    for k, d, free in drawings(base, new):
        item = {
            "drawing": d,
            "solution": projected["solutions"][k],
            "rules": projected["rules"],
        }
        if k == "free":
            if item != originals(base)[0]:
                raise ValueError("Changed original")
            ev = frozen["scores"]["joint"]
            proof = frozen["proof"][base["owners"]["joint"]]
            proofs[k] = {"archive": "joint"}
        else:
            z, proof = inspect(ref, target, truth, item, top["exact"])
            extra = self_check(item, free, None)
            ev = {**z, **{f: extra[f] for f in SELF}}
            proofs[k] = proof
        pre = initial["results"][k]
        if json.loads(compact(proof["initial"])) != initial["proof"][k] or (
            ev["valid"]
            and (
                pre["matched"] != ev["matched"]
                or pre["complete"] != ev["complete"]
                or pre["over"] - ev["fixed"] + ev["harmed"] != ev["over"]
            )
        ):
            raise ValueError("Replayed assignment or residual differs")
        audit = outcome(requests, item, proof["initial"], ev, top, None)
        if k == "free" and any(
            audit[f] != v for f, v in old["results"]["joint"].items()
        ):
            raise ValueError("Program replay changed")
        scores[k] = {
            **ev,
            **{f: v for f, v in audit.items() if not f.startswith("fixed_")},
        }
    return scores, proofs


def tables(rows, first):
    counts = []
    pairs = []
    robust = []
    overlap = []
    for tag, n in STRATA.items():
        cases = [r for r in rows if tag in r["tags"]]
        if not first and len(cases) != n:
            raise ValueError("Changed support")
        if not cases:
            continue
        g = [r["scores"] for r in cases]
        n = len(g)
        for k in ARMS:
            totals = {f: sum(z[k][f] for z in g) for f in g[0][k]}
            for f in RATE:
                totals[f] = round(totals[f] / n)
            counts.append(dict(support=tag, method=k, n=n, **totals))
        w = np.random.default_rng(1212).multinomial(n, np.full(n, 1 / n), size=10000)
        for a, b in PAIRS:
            val = np.array(
                [[z[a][f] - z[b][f] for f in METRICS] for z in g], dtype=float
            )
            val[:, -len(RATE) :] /= 1e6
            ci = np.quantile(w @ val / n, [0.025, 0.975], axis=0)
            for f, x, lim in zip(METRICS, val.T, ci.T, strict=True):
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
                        "delta_ppm": round(1e6 * x.mean()),
                        "lo_ppm": round(1e6 * lim[0]),
                        "hi_ppm": round(1e6 * lim[1]),
                    }
                )
            if not first and tag == "all":
                labels = [r["target"] for r in cases]
                for f, info in zip(
                    METRICS[:-2], cluster(labels, val[:, :-2]), strict=True
                ):
                    robust.append(
                        dict(support=tag, method=a, control=b, metric=f, n=n, **info)
                    )
            for status in ("gain", "loss", "both", "neither"):
                part = [
                    z for z in g if cell(z[a]["complete"], z[b]["complete"]) == status
                ]
                outcome_counts = {}
                for f in ("verified", "joint"):
                    for key in ("gain", "loss", "both", "neither"):
                        outcome_counts[f + "_" + key] = sum(
                            cell(z[a][f], z[b][f]) == key for z in part
                        )
                overlap.append(
                    dict(
                        support=tag,
                        method=a,
                        control=b,
                        metric=status,
                        n=len(part),
                        **outcome_counts,
                    )
                )
    t = {"scores.csv": counts, "pairs.csv": pairs, "overlap.csv": overlap}
    if robust:
        t["clusters.csv"] = robust
    return t


def run(paired, refs, root, first):
    private(root)
    meta = {}
    files = {}
    for k, name in SOURCES.items():
        meta[k], files[k] = inputs(root / k, "all", name)
    info = meta["project_outlines"]
    if (
        info["plan"] != digest(Path("docs/outline-projection.md"))
        or info["draw"] != digest(root / "draw_outlines/all/done.json")
        or info["paired"] != digest(paired / "paired.json")
        or meta["grade_outlines"]["refs"] != digest(refs)
        or meta["intent_links"]["refs"] != digest(refs)
    ):
        raise ValueError("Wrong inputs")
    out = root / "verify_outlines"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **{k: v for m in meta.values() for k, v in m["helpers"].items()},
                **signature(tuple(SOURCES.values())),
            },
            "modules": meta["garments"]["modules"],
            "paired": info["paired"],
            "refs": digest(refs),
            "sources": {k: digest(root / k / "all/done.json") for k in SOURCES},
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "verify_relative_outlines")[1]
    truth = cohort(paired, refs)
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        data = {k: checked(root / k, ff, i) for k, ff in files.items()}
        sig = {k: ff[name] for k, ff in files.items()}
        scores, proof = replay(data, sig, truth[i - 1])
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": h,
                    "input": sig,
                    "scores": scores,
                    "proof": proof,
                    "tags": data["garments"]["tags"],
                    "target": data["plan_clusters"]["target"]["exact"],
                }
            )
        )
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if i % 25 == 0:
            print("verified", i, flush=True)
    finish(out, "first" if first else "all", saved, tables(rows, first))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
