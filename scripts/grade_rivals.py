"""Independent incidence comparison and matched weight exclusions for rival heads."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from check_slot_incidence import signature_key, trace
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_profile import KEYS, PAIRED, SUPPORT
from marginal_draw import seal
from marginal_grade import metrics
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from profile_energy import penalty
from profile_obstruction import intersect
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval
from train_rivals import METHODS

SOURCES = {
    "rival_draw": "plan_rivals",
    "profile_grade": "grade_profile",
    "profile_draw": "plan_profile",
    "plans": "plan_conditional_links",
    "profile_obstruction": "profile_obstruction",
    "profile_conditioning": "profile_conditioning",
    "count_conditioning_v2": "count_conditioning",
}
ARMS = ("joint", "degree", "totals", "profile", *METHODS)


def line(plan, ps):
    return [
        plan["fine"],
        penalty(
            np.bincount(signature_key(trace(plan["actions"])), minlength=len(ps)), ps
        ),
    ]


def check_weights(witness, oracle, control, origin, ps):
    pool = {**control["plans"], **origin["plans"]}
    rows = {k: line(p, ps) for k, p in pool.items() if "actions" in p}
    if rows.keys() != witness["witnesses"].keys() or any(
        rows[k][0] != v[0] for k, v in witness["witnesses"].items()
    ):
        raise ValueError("Witness drift")
    target = line(oracle["plan"], ps)
    return intersect(target, [rows["joint"]]), intersect(target, rows.values())


def evaluate(src, sig, ref, slots):
    v, z, p, b = src[:4]
    if (
        v["input"] != [sig["plans"], sig["profile_draw"]]
        or p["input"] != sig["plans"]
        or z["input"]["profile_draw"] != sig["profile_draw"]
    ):
        raise ValueError("Unpaired")
    scores = {k: z["scores"][k] for k in ARMS if k not in METHODS}
    old = b["plans"]["joint"]["actions"]
    target = structure(json.loads(ref["geometry_text"]))
    degree = signature_key(target)
    if z["novel"]:
        witness, oracle, control = src[4:]
        if (
            witness["input"]["profile_grade"] != sig["profile_grade"]
            or witness["input"]["profile_conditioning"] != sig["profile_conditioning"]
            or witness["input"]["count_conditioning_v2"] != sig["count_conditioning_v2"]
        ):
            raise ValueError("Reference drift")
    bounds = {}
    for k in ("profile", *METHODS):
        plan = v["plans"][k]
        ps = [np.array(a) for a in plan["tails"]]
        median = [int(sum(q > 0.5)) for q in ps]
        if plan["median"] != median:
            raise ValueError("Invalid median")
        s = tally(plan, target, old)
        a = {t: s[t] for t in KEYS if t != "degrees"}
        a["degrees"] = 0
        if s["valid"]:
            d = signature_key(trace(plan["actions"]))
            if (
                np.bincount(d, minlength=len(ps)).tolist() != plan["counts"]
                or abs(sum(line(plan, ps)) - plan["objective"]) > 1e-5
            ):
                raise ValueError("Different energy")
            a["degrees"] = int(d == degree)
        if (
            not a["exact"]
            <= a["oriented"]
            <= a["incidence"]
            <= a["degrees"]
            <= a["both"]
            <= a["valid"]
        ):
            raise ValueError("Invalid outcomes")
        q = metrics(median, degree, median, slots)
        a.update(median_hit=q["hit"], median_error=q["l1"], invalid=q["invalid"])
        if k == "profile" and scores[k] != a:
            raise ValueError("Baseline drift")
        scores[k] = a
        if z["novel"]:
            j, w = check_weights(witness, oracle, control, p, ps)
            if k == "profile" and (j != witness["joint"] or w != witness["whole"]):
                raise ValueError("Original bound changed")
            if a["degrees"] and (not w or w[0] > 1 or (w[1] is not None and w[1] < 1)):
                raise ValueError("Lost optimum")
            bounds[k] = {
                "excluded_joint": int(j is None),
                "excluded": int(w is None),
                "admitted": int(w is not None),
            }
    return {
        **{k: z[k] for k in ("novel", "miss", "unseen", "group")},
        "scores": scores,
        "bounds": bounds,
    }


def tables(rows):
    scores = []
    pairs = []
    risks = []
    for label, n in SUPPORT.items():
        g = [v for v in rows if label == "all" or v[label]]
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Wrong support")
        if not g:
            continue
        for k in ARMS:
            meta = {"support": label, "method": k, "n": len(g)}
            totals = {t: sum(r["scores"][k][t] for r in g) for t in KEYS}
            scores.append({**meta, **totals})
            if k not in ("profile", *METHODS):
                continue
            raw = {
                t: sum(r["scores"][k][t] for r in g)
                for t in ("median_hit", "median_error", "invalid")
            }
            checks = [r["bounds"][k] for r in g if r["novel"]]
            risks.append(
                {
                    **meta,
                    **raw,
                    "checked": len(checks),
                    **{
                        k: sum(z[k] for z in checks)
                        for k in ("excluded_joint", "excluded", "admitted")
                    },
                }
            )
        if len(rows) != 500:
            continue
        for a, b in (
            ("closest", "cyclic"),
            ("closest", "profile"),
            ("closest", "joint"),
            ("cyclic", "profile"),
            ("cyclic", "joint"),
            ("closest", "totals"),
        ):
            delta = np.array(
                [[s["scores"][a][f] - s["scores"][b][f] for f in PAIRED] for s in g]
            )
            pooled = cluster([r["group"] for r in g], delta)
            for f, col, (avg, lo, hi), t in zip(
                PAIRED, delta.T, interval(delta), pooled, strict=True
            ):
                if avg != t["delta_ppm"]:
                    raise ValueError("Different estimates")
                pairs.append(
                    {
                        "support": label,
                        "method": a,
                        "control": b,
                        "metric": f,
                        "gain": int(sum(col > 0)),
                        "loss": int(sum(col < 0)),
                        "delta_ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                        "groups": t["groups"],
                        "graph_lo": t["lo_ppm"],
                        "graph_hi": t["hi_ppm"],
                    }
                )
    result = {"rival_scores.csv": scores, "rival_checks.csv": risks}
    if pairs:
        result["rival_pairs.csv"] = pairs
        result["rival_decisions.csv"] = decide(scores)
    return result


def decide(scores):
    table = {(r["support"], r["method"]): r for r in scores}
    out = []
    for a in METHODS:

        def change(label, metric, arm=a):
            return table[label, arm][metric] - table[label, "joint"][metric]

        incidence = change("novel", "incidence")
        order = change("novel", "oriented")
        contour = change("all", "exact")
        out.append(
            {
                "method": a,
                "graph": incidence,
                "order": order,
                "contour": contour,
                "over_profile": incidence - change("novel", "incidence", "profile"),
                "draw": int(incidence >= 3 and order > 0 and contour >= -5),
            }
        )
    return out


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    m = src["rival_draw"][0]
    b = src["profile_grade"][0]
    d = src["profile_obstruction"][0]
    if (
        m["parent"] != hashes["profile_draw"]
        or m["plans"] != hashes["plans"]
        or b["sources"]["profile_draw"] != hashes["profile_draw"]
        or m["plan"] != digest(Path("docs/profile-rivals.md"))
        or m["weights"] != digest(root / "rival_fit/all/done.json")
        or any(
            d["sources"][k] != hashes[k]
            for k in (
                "profile_conditioning",
                "count_conditioning_v2",
                "profile_grade",
                "profile_draw",
            )
        )
    ):
        raise ValueError("Different planning inputs")
    old, _ = inputs(root / "cone_grade", "all", "grade_cone")
    if (
        old["refs"] != digest(refs)
        or old["paired"] != digest(paired / "paired.json")
        or b["sources"]["cone_grade"] != digest(root / "cone_grade/all/done.json")
    ):
        raise ValueError("Wrong files")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": m["plan"],
        "sources": hashes,
        "helpers": {
            **m["helpers"],
            **b["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "marginal_grade",
                    "cluster_plan_rules",
                    "profile_energy",
                    "check_slot_incidence",
                )
            ),
        },
    }
    out = root / "rival_grade"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != stamp:
            raise ValueError("Different analysis")
        rows = [checked(out, idx, i) for i in range(1, 501)]
        for name, table in tables(rows).items():
            if (
                render(table) != (out / "all" / name).read_bytes()
                or render(table) != (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Changed summary")
        print("Verified rival planner tables")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: z[name] for k, (_, z) in src.items() if name in z}
        items = [checked(root / k, z, i) for k, (_, z) in src.items() if k in sig]
        if len(items) != (7 if items[1]["novel"] else 4):
            raise ValueError("Unexpected cases")
        a = evaluate(items, sig, truth[i - 1], b["slots"])
        rows.append({"rank": i, "input": sig, **a})
    data = tables(rows)
    seal(out, stamp, rows, first, data)
    print(
        render(
            [r for r in data["rival_scores.csv"] if r["support"] in ("all", "novel")]
        ).decode()
    )
    if not first:
        print(render(data["rival_decisions.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
