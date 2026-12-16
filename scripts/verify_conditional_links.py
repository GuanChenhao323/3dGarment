"""Verify sealed free drawings, prioritizing the structural comparison before rule controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_conditional_links import STRATA
from grade_port_stream import RULES, evaluate
from grade_simultaneous import FIELDS, self_check
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact

SELF = ("requests", "draft_bad", "final_bad", "draft_pass", "self_pass")
PIN = ("pinned", "pinned_over", "nonmodal_hit", "nonmodal")
KEYS = (
    "complete",
    "t2",
    "strict",
    "verified",
    "exact_verified",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
    "over",
    "matched",
    "self_pass",
)
PAIRS = (
    ("conditional", "joint"),
    ("conditional", "half"),
    ("conditional", "plain"),
    ("joint", "plain"),
)
CHECKS = (("separate", "equal"), ("coupled", "measured"))


def inspect(ref, target, truth, item, exact):
    d = item["drawing"]
    actual = int(
        d["status"] == "ok" and contour_key(*structure(d["geometry"])) == target
    )
    if d["status"] == "ok" and actual != exact:
        raise ValueError("Graph changed")
    scores, proof = evaluate(
        ref,
        target,
        truth,
        {"drawing": d, "solutions": dict.fromkeys(RULES, item["solution"])},
        actual,
    )
    return {k: scores["program"][k] for k in FIELDS}, proof


def main_score(ref, target, truth, drawing, top, old):
    scores = {}
    proofs = {}
    for arm in ("conditional", "joint", "half"):
        key = drawing["owners"][arm]
        if key != arm:
            if top["results"][arm] != top["results"][key]:
                raise ValueError("Wrong shared plan")
            scores[arm] = scores[key]
            proofs[arm] = {"owner": key}
            continue
        d = drawing["drawings"][key]
        entry = d["entries"]["separate"]
        z, proof = inspect(ref, target, truth, entry, top["results"][arm]["exact"])
        audit = self_check(entry, d["free"], None)
        scores[arm] = {**z, **{k: audit[k] for k in SELF}}
        proofs[arm] = proof
    scores["plain"] = {k: old["scores"]["two_separate"][k] for k in FIELDS + SELF}
    return scores, proofs


def controls(ref, target, truth, drawing, top, old):
    d = drawing["drawings"]["conditional"]
    exact = top["results"]["conditional"]["exact"]
    scores = {}
    proof = {}
    anchor = old["proof"]["conditional"]["initial"]
    for k, owner in d["owners"].items():
        if owner != k:
            scores[k] = scores[owner]
            proof[k] = {"owner": owner}
            continue
        item = d["entries"][k]
        extra = self_check(item, d["free"], anchor)
        if k == "separate":
            z = old["scores"]["conditional"]
            if (
                any(z[f] != extra[f] for f in SELF)
                or z["over"] != extra["pinned_over"]
                or z["matched"] != extra["pinned"]
            ):
                raise ValueError("Unreproducible conditional drawing")
            proof[k] = {"owner": "main"}
        else:
            z, proof[k] = inspect(ref, target, truth, item, exact)
        scores[k] = {**z, **{f: extra[f] for f in SELF + PIN}}
    return scores, proof


def tables(rows, extra):
    scores = []
    pairs = []
    fields = FIELDS + SELF + (PIN if extra else ())
    metrics = KEYS + (("pinned_over", "nonmodal_hit") if extra else ())
    for tag in STRATA:
        g = [r["scores"] for r in rows if tag in r["tags"]]
        if not g:
            continue
        n = len(g)
        for k in g[0]:
            counts = {f: sum(r[k][f] for r in g) for f in fields}
            for f in ("iou_ppm", "f1_ppm"):
                counts[f] = round(counts[f] / n)
            scores.append(dict(support=tag, method=k, n=n, **counts))
        w = np.random.default_rng(1212).multinomial(n, np.full(n, 1 / n), size=10000)
        for a, b in CHECKS if extra else PAIRS:
            delta = np.array(
                [[r[a][f] - r[b][f] for f in metrics] for r in g], dtype=float
            )
            val = delta * np.array(
                [1 if f.endswith("_ppm") else 1000000 for f in metrics]
            )
            ci = np.quantile(w @ val / n, [0.025, 0.975], axis=0)
            for j, f in enumerate(metrics):
                x = delta[:, j]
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
                        "delta_ppm": round(val[:, j].mean()),
                        "lo_ppm": round(ci[0, j]),
                        "hi_ppm": round(ci[1, j]),
                    }
                )
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, base, root, extra, first):
    private(root)
    part = "first" if first else "all"
    out = root / ("controls" if extra else "garments")
    sources = (root / "draw", root / "topology", base / "summary", base / "grade")
    names = (
        "draw_conditional_links",
        "grade_conditional_links",
        "summarize_simultaneous",
        "grade_simultaneous",
    )
    meta, ff = zip(
        *(
            inputs(p, part if j == 0 else "all", name)
            for j, (p, name) in enumerate(zip(sources, names, strict=True))
        ),
        strict=True,
    )
    if (
        meta[0]["plan"] != digest(Path("docs/conditional-drawings.md"))
        or meta[1]["refs"] != digest(refs)
        or meta[3]["refs"] != digest(refs)
        or meta[1]["sources"][0] != digest(root / "plans/protocol.json")
        or meta[0]["plans"] != digest(root / "plans/all/done.json")
    ):
        raise ValueError("Mixed inputs")
    parent = root / "garments"
    if extra:
        prev, keys = inputs(parent, part, "verify_conditional_links")
        if prev["extra"]:
            raise ValueError("Invalid parent")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[3]["helpers"],
                **signature(
                    (
                        *names,
                        "plan_conditional_links",
                        "compare_vertex_transfer",
                        "direct_gather_mode",
                        "draw_port_stream",
                        "score_stitch_vertex",
                    )
                ),
            },
            "modules": meta[3]["modules"],
            "inputs": [digest(d / "protocol.json") for d in sources],
            "extra": extra,
            "paired": digest(paired / "paired.json"),
            "refs": digest(refs),
            "parent": digest(parent / "protocol.json") if extra else None,
        },
    )
    stamp = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "verify_conditional_links")[1]
    truth = cohort(paired, refs)
    rows = []
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = [f[name] for f in ff]
        d, t, s, b = [checked(p, f, i) for p, f in zip(sources, ff, strict=True)]
        if (
            d["input"] != t["input"][0]
            or s["hashes"]["grade"] != sig[3]
            or s["scores"] != b["scores"]
            or t["input"][2] != b["old"]
            or bool(s["unseen"]) != ("unseen" in t["tags"])
        ):
            raise ValueError("Row mismatch")
        ref = truth[i - 1]
        target = contour_key(*structure(json.loads(ref["geometry_text"])))
        if extra:
            p = checked(parent, keys, i)
            if p["input"] != sig:
                raise ValueError("Changed baseline")
            sig.append(keys[name])
        scores, proof = (controls if extra else main_score)(
            ref, target, reference(ref), d, t, p if extra else s
        )
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": stamp,
                    "input": sig,
                    "tags": t["tags"],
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
        if i % 20 == 0:
            print(out.name, i, flush=True)
    finish(out, part, saved, tables(rows, extra))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--extra", action="store_true")
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
