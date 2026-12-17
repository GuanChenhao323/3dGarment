"""Independent full-vector screen on frozen geometric and signed correspondences."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from context_kernel import ARMS, PROTOCOL
from draw_port_stream import checked
from grade_bundle_neighbors import AMOUNTS, CONTROL, local
from marginal_draw import seal
from ordered_maps import bounds
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature
from signed_lengths import signed
from stitch_topology import structure

from sewable.gen.stitch_program import expand

PRED = "948e106c5d67115a41ae2d84425f4dcb279c0f56401f44c020a152d9e15f72ae"
FILES = {
    "context_kernel": "context_kernel",
    "signed_amounts": "signed_amounts",
    "draw": "draw_conditional_links",
    "neutral_grade": "grade_neutral_joint",
    "signed_options": "signed_options",
}


def evaluate(b, a, d, n, s, ref):
    obj = d["drawings"][d["owners"]["joint"]]["free"]["drawing"]["geometry"]
    trace = n["proof"]["initial"]["correspondence"]
    truth = expected(*reference(ref))
    parts = (
        signed(structure(obj), structure(json.loads(ref["geometry_text"])))
        if "exact" in s["tags"]
        else None
    )
    result = {}
    for arm in ARMS:
        rules = b["rules"][arm]
        ops = expand(obj, rules)
        r = score(truth, obj["stitches"], ops, trace)
        z = r["all"]
        if (
            z["match"] != n["scores"]["raw"]["matched"]
            or z["complete"] != n["scores"]["raw"]["complete"]
        ):
            raise ValueError("Correspondence drift")
        out = {
            "changed": int(rules != b["rules"]["typed"]),
            "matched": z["match"],
            "hits": z["three"],
            "family_hits": z["kind"],
            "side_hits": z["side"],
            "other_match": r["other_gather"]["match"],
            "other_hits": r["other_gather"]["three"],
            "complete": z["complete"],
            "direction": z["full_side"],
            "program": z["full_rule"],
        }
        if parts:
            q = bounds(parts, lambda m, ops=ops: local(m, truth, ops))
            for j, t in enumerate(("family", "direction", "program")):
                out["signed_" + t] = q[j][0]
            if out["signed_program"] > a["values"]["any_donor"]:
                raise ValueError("Above all-observed bound")
            if arm == "typed" and out["signed_program"] != s["metrics"]["typed_three"]:
                raise ValueError("Different signed baseline")
        result[arm] = out
    return result


def decide(v):
    if v["joint"] > max(v[k] for k in ARMS if k != "joint"):
        return "joint"
    if v["frequency"] > v["typed"] and v["frequency"] >= v["joint"]:
        return "frequency"
    for a in ("image", "plan"):
        if v[a] > max(v[k] for k in ARMS if k != a):
            return a
    return "retain"


def contrast(x, y):
    d = np.asarray(x) - np.asarray(y)
    means = np.random.default_rng(1212).choice(d, size=(10000, len(d))).mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "gain": int((d > 0).sum()),
        "loss": int((d < 0).sum()),
        "delta_ppm": round(1e6 * d.mean()),
        "low_ppm": round(1e6 * lo),
        "high_ppm": round(1e6 * hi),
    }


def tables(rows):
    scores = []
    structural = []
    pairs = []
    for tag, n in (
        ("all", 500),
        ("unseen", 111),
        ("exact", 177),
        ("miss", 49),
        ("type_fail", 21),
    ):
        g = [r["scores"] for r in rows if tag in r["tags"]]
        if len(g) != n:
            raise ValueError("Denominator changed")
        geom = tag in ("all", "unseen")
        for arm in ARMS:
            fields = [k for k in g[0][arm] if k.startswith("signed_") != geom]
            counts = {
                k.removeprefix("signed_"): sum(r[arm][k] for r in g) for k in fields
            }
            (scores if geom else structural).append(
                {"support": tag, "arm": arm, "n": n, **counts}
            )
    if [scores[0][k] for k in ("matched", "complete", "hits", "program")] != [
        10138,
        181,
        8594,
        94,
    ] or structural[0]["program"] != 70:
        raise ValueError("Changed Typed")
    for a in ("joint", "frequency", "plan", "image"):
        for b in ARMS if a == "joint" else ("typed",):
            if a == b:
                continue
            pairs.append(
                {
                    "arm": a,
                    "baseline": b,
                    **contrast(
                        *[[r["scores"][k]["program"] for r in rows] for k in [a, b]]
                    ),
                }
            )
    v = {r["arm"]: r["program"] for r in scores if r["support"] == "all"}
    return {
        "context_scores.csv": scores,
        "context_signed.csv": structural,
        "context_pairs.csv": pairs,
        "context_decision.csv": [{"next": decide(v), **v}],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    neutral = src["neutral_grade"][0]
    if not (
        h["context_kernel"] == PRED
        and h["signed_amounts"] == AMOUNTS
        and h["neutral_grade"] == CONTROL
        and neutral["paired"] == digest(paired / "paired.json")
        and neutral["refs"] == digest(refs)
        and src["context_kernel"][0]["plan"] == digest(PROTOCOL)
        and src["signed_amounts"][0]["sources"]["signed_options"] == h["signed_options"]
        and src["context_kernel"][0]["sources"]["draw"] == h["draw"]
    ):
        raise ValueError("Wrong sources")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": digest(PROTOCOL),
        "helpers": {
            **src["context_kernel"][0]["helpers"],
            **src["signed_amounts"][0]["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "verify_typed_transfer",
                    "grade_bundle_neighbors",
                    "score_rule_recovery",
                    "signed_lengths",
                    "ordered_maps",
                )
            ),
        },
    }
    out = root / "context_grade"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed scores")
        print("Verified kernel screen")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        b, a, d, n, s = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            a["input"]["signed_options"] == sig["signed_options"]
            and b["input"]["draw"] == sig["draw"] == n["input"]["draw"]
            and b["input"]["typed_draw"] == s["input"]["typed_draw"]
            and s["tags"] == a["tags"]
        ):
            raise ValueError("Wrong design")
        rows.append(
            {
                "rank": i,
                "input": sig,
                "tags": sorted(set(s["tags"] + n["tags"])),
                "scores": evaluate(b, a, d, n, s, truth[i - 1]),
            }
        )
    summary = {} if first else tables(rows)
    seal(out, stamp, rows, first, summary)
    if not first:
        print(render(summary["context_decision.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
