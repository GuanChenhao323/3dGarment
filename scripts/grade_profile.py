"""Grade count-aware exact-cover plans without dropping rejected plans."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from check_slot_incidence import signature_key
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import tally
from marginal_draw import seal
from marginal_grade import metrics
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from score_anonymous_beam import shape
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval
from train_profile import HEADS

ARMS = ("joint", "degree", *HEADS)
KEYS = ("valid", "both", "degrees", "incidence", "oriented", "exact", "changed")
PAIRED = ("degrees", "incidence", "oriented", "exact")
SUPPORT = {"all": 500, "unseen": 111, "novel": 42, "miss": 36}
SOURCES = {
    "profile_draw": "plan_profile",
    "plans_degree": "plan_mask_degrees",
    "grade_degree": "grade_mask_degrees",
    "full_incidence": "full_incidence",
    "cone_grade": "grade_cone",
}


def evaluate(rows, sig, ref, slots):
    a, b, c, d, z = rows
    if (
        a["input"] != b["input"]
        or d["input"][0] != a["input"]
        or d["input"][2] != sig["cone_grade"]
        or c["input"] != [sig["plans_degree"], d["input"][1]]
    ):
        raise ValueError("Different examples")
    tgt = structure(json.loads(ref["geometry_text"]))
    deg = signature_key(tgt)
    base = b["plans"]["joint"]["actions"]
    target_counts = np.array([len(deg), sum(deg) // 2])
    results = {}
    for k in ARMS:
        v = (a if k in HEADS else b)["plans"][k]
        data = shape(v["actions"]) if "actions" in v else None
        s = tally(v, tgt, base)
        s["degrees"] = int(bool(data) and signature_key(data) == deg)
        if k not in HEADS and c["results"][k] != s:
            raise ValueError("Different baseline")
        if k in HEADS:
            if bool(data) != (v["status"] != "limit"):
                raise ValueError("Dropped limit")
            if data:
                actual = signature_key(data)
                expected = (
                    [len(actual), sum(actual) // 2]
                    if k == "totals"
                    else np.bincount(actual, minlength=len(v["median"])).tolist()
                )
                if expected != v["counts"]:
                    raise ValueError("Different counts")
        if (
            not s["exact"]
            <= s["oriented"]
            <= s["incidence"]
            <= s["degrees"]
            <= s["both"]
            <= s["valid"]
        ):
            raise ValueError("Inconsistent hierarchy")
        result = {key: s[key] for key in KEYS}
        if k == "totals":
            error = int(abs(np.array(v["median"]) - target_counts).sum())
            result.update(
                median_hit=int(error == 0),
                median_error=error,
                invalid=int(min(v["median"]) < 1 or v["median"][0] > slots),
            )
        elif k in HEADS:
            p = v["median"]
            q = metrics(p, deg, p, slots)
            result.update(
                median_hit=q["hit"], median_error=q["l1"], invalid=q["invalid"]
            )
        results[k] = result
    novel = d["target"] != "seen"
    return {
        "scores": results,
        "novel": novel,
        "miss": novel and not results["joint"]["incidence"],
        "unseen": "unseen" in c["tags"],
        "group": z["exact"],
    }


def decisions(scores, pairs):
    a = {r["method"]: r for r in scores if r["support"] == "all"}
    b = {r["method"]: r for r in scores if r["support"] == "novel"}
    pi = {
        r["control"]: r
        for r in pairs
        if r["support"] == "all" and r["metric"] == "incidence"
    }
    ig = b["profile"]["incidence"] - b["joint"]["incidence"]
    og = b["profile"]["oriented"] - b["joint"]["oriented"]
    change = a["profile"]["exact"] - a["joint"]["exact"]
    paired = all(pi[k]["lo_ppm"] > 0 for k in ("joint", "totals"))
    grouped = all(pi[k]["graph_lo"] > 0 for k in ("joint", "totals"))
    return {
        "incidence_gain": ig,
        "order_gain": og,
        "exact_change": change,
        "draw": int(ig >= 3 and og > 0 and change >= -5),
        "design_pass": int(paired and change >= 0),
        "graph_pass": int(grouped and change >= 0),
    }


def tables(rows):
    scores = []
    medians = []
    pairs = []
    for label, n in SUPPORT.items():
        g = [r for r in rows if label == "all" or r[label]]
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Support changed")
        if not g:
            continue
        for k in ARMS:
            a = [r["scores"][k] for r in g]
            info = {"support": label, "method": k, "n": len(g)}
            scores.append({**info, **{f: sum(x[f] for x in a) for f in KEYS}})
            if k in HEADS:
                medians.append(
                    {
                        **info,
                        **{
                            f: sum(x[f] for x in a)
                            for f in ("median_hit", "median_error", "invalid")
                        },
                    }
                )
        if len(rows) != 500:
            continue
        for b in ("joint", "degree", "totals", "shuffled"):
            delta = np.array(
                [
                    [s["scores"]["profile"][f] - s["scores"][b][f] for f in PAIRED]
                    for s in g
                ]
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
                        "control": b,
                        "metric": f,
                        "n": len(g),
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
    data = {"profile_scores.csv": scores, "profile_medians.csv": medians}
    if pairs:
        data.update(
            {
                "profile_pairs.csv": pairs,
                "profile_decision.csv": [decisions(scores, pairs)],
            }
        )
    return data


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    (m, _), (b, _), (c, _), (d, _), (z, _) = src.values()
    if not (
        m["plans"] == b["plans"] == d["sources"]["plans"]
        and d["sources"]["cone_grade"] == hashes["cone_grade"]
        and m["weights"] == digest(root / "profile_fit/all/done.json")
        and m["plan"] == digest(Path("docs/profile-heads.md"))
        and z["paired"] == digest(paired / "paired.json")
        and z["refs"] == c["refs"] == digest(refs)
        and c["archives"][0] == hashes["plans_degree"]
    ):
        raise ValueError("Different inputs")
    slots = read(root / "marginal_draw/protocol.json")["slots"]
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": m["plan"],
        "sources": hashes,
        "slots": slots,
        "helpers": {
            **m["helpers"],
            **c["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "check_slot_incidence",
                    "marginal_grade",
                    "cluster_plan_rules",
                    "summarize_visual_mates",
                    "score_coupled_images",
                )
            ),
        },
    }
    out = root / "profile_grade"
    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        if old != stamp:
            raise ValueError("Stale grades")
        data = tables([checked(out, idx, i) for i in range(1, 501)])
        for name, table in data.items():
            if (
                render(table) != (out / "all" / name).read_bytes()
                or render(table) != (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Changed summaries")
        print("Verified", sum(map(len, data.values())), "aggregate rows")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append(
            {"rank": i, "input": sig, **evaluate(items, sig, truth[i - 1], slots)}
        )
    data = tables(rows)
    seal(out, stamp, rows, first, data)
    print(render(data["profile_scores.csv"]).decode())
    if not first:
        print(render(data["profile_decision.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
