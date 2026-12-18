"""Grade every seam after binary exemptions, partial execution and full execution."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from exempt_seams import DRAW, METHODS, NEW, OLD, SPEC, setup, source, vertices
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from rematch_coupled_images import audit
from score_coupled_images import cohort, displacement
from score_stitch_program import checked as checks
from score_stitch_program import matched_ops, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from summarize_visual_mates import interval

from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact

PLAN = "14dc59b40daafceb63984a7741674d64d6e87315d1de6495ef3477869c25848c"
LOOKUP = "dd93ce05d4bb731802c860f1f2d99e24201ead1b08198b071bb43750bfd6a57a"
FIDELITY = "27eb92c3b364dad3a83528eea475ba93425ea69516b7a8755697db0e182662a7"
METRICS = (
    "t2",
    "strict",
    "verified",
    "repair",
    "harm",
    "over",
    "t1_fail",
    "lost",
    "reassigned",
    "iou_ppm",
    "f1_ppm",
)
STATUS = ("generation_rejected", "solver_failed", "no_match", "moved")
PAIRS = (
    ("emitted", "mask"),
    ("procedure", "lookup_mask"),
    ("mask", "ratio"),
    ("lookup_mask", "ratio"),
    ("mask", "equal"),
    ("lookup_mask", "equal"),
    ("emitted", "procedure"),
    ("mask", "lookup_mask"),
    ("emitted", "equal"),
    ("procedure", "equal"),
    ("emitted", "ratio"),
    ("add_ease", "mask"),
    ("add_gather", "mask"),
    ("emitted", "add_ease"),
    ("emitted", "add_gather"),
)
FIELDS = ("t2", "verified", "iou_ppm", "f1_ppm")


def grade(q, gt, graph, mapping, links, oracle, keys, before, complete):
    # Use the original full map, including equality fallback for every unmatched seam.
    matched = {pair(*op[1:3]) for op in oracle}
    report, valid, seen = checks(q, mapping)
    post, _ = audit(q, gt, graph, links)
    t2 = int(bool(matched) and keys == seen and t2_from_report(report))
    cut = int(report["summary"]["T1"]["status"] == "fail")
    over = sum(residual(q, x) > 3 for x in oracle)
    verified = int(
        complete
        and t2
        and not cut
        and not over
        and post["post_directed"]
        and post["same_match"] == len(keys)
    )
    common = matched & seen & before[2]
    return {
        "t2": t2,
        "strict": t2 * complete,
        "verified": verified,
        "over": int(over),
        "t1_fail": cut,
        "repair": len((valid - before[1]) & common),
        "harm": len((before[1] - valid) & common),
        **{k: post[k] for k in ("lost", "reassigned", "iou_ppm", "f1_ppm")},
    }


def restore(p, v):
    if set(v["vertices"]) != set(p.panels):
        raise ValueError("Panel set drift")
    q = p.copy()
    for name, pan in q.panels.items():
        pan.vertices[:] = v["vertices"][name]
        pan.sync_edges()
    motion = displacement(p, q)
    if not 0 <= motion <= 10.00001 or abs(v["motion"] - motion) > 1e-7:
        raise ValueError("Wrong displacement")
    return q


def scores(text, item, pred, prior, old, ref):
    ready = setup(text, item)
    if pred["rejected"] != (ready is None):
        raise ValueError("Rejection mismatch")
    control = {}
    for k in OLD:
        key = "program_" + k
        v = prior["results"][key]
        if (
            any(v[t] != old[key][t] for t in old[key])
            or bool(v["generation_rejected"]) != pred["rejected"]
        ):
            raise ValueError("Original grade mismatch")
        control[k] = {t: v[t] for t in (*METRICS, *STATUS)}
    raw = old["program_raw"]
    if ready is None:
        if not raw["generation_rejected"]:
            raise ValueError("Lost rejection")
        return {
            "scores": {k: dict(control["equal"], ops=0, static=0) for k in METHODS},
            "reversed": [0, 0],
            "new": 0,
        }
    p, base, ops, flags = ready
    if flags != pred["reversed"] or set(pred["plans"]) != set(NEW):
        raise ValueError("Changed choices")
    gt, graph = reference(ref)
    mapping, info = intent_transfer(p, gt, graph)
    oracle = matched_ops(mapping)
    keys = {pair(s.a, s.b) for s in p.stitches}
    complete = int(0 < len(keys) == len(oracle) == len(gt.stitches))
    if (
        len(oracle) != raw["matched"]
        or info["n_declared"]
        or len(keys) != raw["n_pred"]
        or raw["complete"] != complete
        or compact(prior["proof"]["program"]["initial"]) != compact(info["per_stitch"])
    ):
        raise ValueError("Map drift")
    before = checks(p, mapping)
    args = (gt, graph, mapping, info["per_stitch"], oracle, keys, before, complete)
    memo = {}
    for k in OLD:
        v = base[k]
        q = restore(p, v)
        key = compact(vertices(q))
        metrics = {t: control[k][t] for t in METRICS}
        if memo.setdefault(key, metrics) != metrics or control[k]["moved"] != int(
            v["motion"] > 1e-7
        ):
            raise ValueError("Reused projection disagrees")
        control[k].update(ops=len(v["operations"]), static=int(v["motion"] == 0))
    new = 0
    for k in NEW:
        v = pred["plans"][k]
        if compact(v["operations"]) != compact(ops[k]):
            raise ValueError("Operation drift")
        result = dict.fromkeys((*METRICS, *STATUS, "static"), 0)
        result["ops"] = len(ops[k])
        if v["status"] == "solver_failed":
            result["solver_failed"] = 1
        elif v["status"] == "ok":
            q = restore(p, v)
            key = compact(vertices(q))
            if key not in memo:
                memo[key] = grade(q, *args)
                new += 1
            result.update(
                memo[key],
                moved=int(v["motion"] > 1e-7),
                static=int(v["motion"] == 0),
                no_match=int(not oracle),
            )
            if result["static"] and any(
                result[t] != raw[t] for t in ("t2", "verified", "iou_ppm", "f1_ppm")
            ):
                raise ValueError("Static projection changed scores")
        else:
            raise ValueError("Wrong projected state")
        control[k] = result
    return {
        "scores": control,
        "reversed": [flags["procedure"], flags["emitted"]],
        "new": new,
    }


def explain(v, metric):
    a = v["mask"][metric]
    b = v["emitted"][metric]
    if a == b:
        return "stable", "stable"
    e = v["add_ease"][metric] == b
    g = v["add_gather"][metric] == b
    return ("gain" if b else "loss"), ("joint", "ease", "gather", "either")[
        int(e) + 2 * int(g)
    ]


def tables(rows):
    seq = [r["scores"] for r in rows]
    counts = []
    pairs = []
    effects = []
    supports = []
    if len(seq) != 500:
        raise ValueError("Changed denominator")
    for k in METHODS:
        stats = [r[k] for r in seq]
        total = {
            t: sum(x[t] for x in stats) for t in (*STATUS, *METRICS, "ops", "static")
        }
        for t in ("iou_ppm", "f1_ppm"):
            total[t] = round(total[t] / len(seq))
        counts.append({"method": k, "n": len(seq), **total})
    for a, b in PAIRS:
        x = np.array(
            [
                [
                    (s[a][k] - s[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                    for k in FIELDS
                ]
                for s in seq
            ]
        )
        for t, col, (d, lo, hi) in zip(FIELDS, x.T, interval(x), strict=True):
            pairs.append(
                {
                    "method": a,
                    "control": b,
                    "metric": t,
                    "gain": int((col > 0).sum()),
                    "loss": int((col < 0).sum()),
                    "mean_ppm": int(d),
                    "lo_ppm": int(lo),
                    "hi_ppm": int(hi),
                }
            )
    for t in ("t2", "verified"):
        flips = [explain(v, t) for v in seq]
        for state in ("gain", "loss"):
            names = [k for s, k in flips if s == state]
            effects.append(
                {
                    "metric": t,
                    "change": state,
                    "n": len(names),
                    **{
                        k: names.count(k) for k in ("joint", "ease", "gather", "either")
                    },
                }
            )
    for static, n in ((1, 16), (0, 6)):
        sub = [
            v
            for v in seq
            if v["emitted"]["t2"]
            and not v["equal"]["t2"]
            and v["emitted"]["static"] == static
        ]
        if len(sub) != n:
            raise ValueError("Changed original gains")
        for k in METHODS:
            supports.append(
                {
                    "support": "stationary" if static else "active",
                    "method": k,
                    "n": n,
                    **{
                        t: sum(v[k][t] for v in sub)
                        for t in ("t2", "verified", "static", "moved", "repair", "harm")
                    },
                    "static_verified": sum(
                        v[k]["static"] * v[k]["verified"] for v in sub
                    ),
                }
            )
    (p,) = [
        r
        for r in pairs
        if r["method"] == "emitted"
        and r["control"] == "mask"
        and r["metric"] == "verified"
    ]
    details = {
        "new": sum(r["new"] for r in rows),
        "procedure_reverse": sum(r["reversed"][0] for r in rows),
        "emitted_reverse": sum(r["reversed"][1] for r in rows),
        "verified_net": p["gain"] - p["loss"],
        "positive": int(p["lo_ppm"] > 0),
        "inspect": int(p["gain"] - p["loss"] < 3),
    }
    return {
        "exempt_scores.csv": counts,
        "exempt_pairs.csv": pairs,
        "exempt_effects.csv": effects,
        "exempt_original.csv": supports,
        "exempt_summary.csv": [details],
    }


def run(root, data, validation, draw, lookup, refs, first, published):
    private(root)
    pred = root / "exempt_plans"
    baseline = root / "paired_fidelity"
    out = root / "exempt_grade"
    a, idx = inputs(pred, "all", "exempt_seams")
    b, ff = inputs(lookup, "all", "grade_stitch_addresses")
    c, gg = inputs(baseline, "all", "paired_fidelity")
    dm, df, cases, texts = source(data, validation, draw)
    if not (
        a["spec"] == digest(SPEC)
        and a["source_data"] == DRAW
        and b["refs"] == digest(refs)
        and b["metrics"] == digest(Path("sewable/eval/metrics.py"))
        and b["transfer"] == digest(Path("sewable/eval/sewability.py"))
        and b["draw"] == digest(draw / "protocol.json")
        and dm["paired"] == a["paired"]
        and c["seals"][1] == LOOKUP
        and [digest(p / "all/done.json") for p in (pred, lookup, baseline)]
        == [PLAN, LOOKUP, FIDELITY]
    ):
        raise ValueError("Unpaired study")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **c["helpers"],
            **signature(("exempt_seams", "grade_stitch_addresses", "paired_fidelity")),
        },
        "pred": PLAN,
        "lookup": LOOKUP,
        "base": FIDELITY,
        "spec": digest(SPEC),
        "refs": digest(refs),
    }
    if not first:
        stamp, old = inputs(out, "all" if published else "first", Path(__file__).stem)
        if stamp != meta:
            raise ValueError("Stale grading")
    truth = cohort(data, refs)
    rows = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        new = checked(pred, idx, i)
        d = checked(draw, df, i)
        prior = checked(lookup, ff, i)
        raw = checked(baseline, gg, i)
        ref = truth[i - 1]
        if not (
            new["input"] == df[name] == prior["input"]
            and raw["input"][0] == ff[name]
            and d["design"] == ref["design_id"] == cases[i - 1]["design_id"]
            and ref["garment_id"] == cases[i - 1]["garment_id"]
        ):
            raise ValueError("Wrong rank")
        result = scores(
            texts[i - 1], d["drawings"]["program"], new, prior, raw["scores"], ref
        )
        r = {"rank": i, "input": [idx[name], ff[name], gg[name]], **result}
        if (
            not first
            and (published or i <= 8)
            and checked(out, old, i) != {**r, "source": digest(out / "protocol.json")}
        ):
            raise ValueError("Score drift")
        rows.append(r)
        if i % 100 == 0:
            print("scored", i, flush=True)
    t = {} if first else tables(rows)
    if published:
        for k, items in t.items():
            if (
                not render(items)
                == (out / "all" / k).read_bytes()
                == (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Verified independent scoring under exemptions")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    files = {}
    for r in rows:
        name = f"case_{r['rank']:03d}.json"
        record_json(out / name, {**r, "source": digest(out / "protocol.json")})
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files, t)
    for name in t:
        print(name, digest(out / "all" / name))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "validation", "draw", "lookup", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
