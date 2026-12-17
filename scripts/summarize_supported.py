"""Join independent allocations and trace changes in verification."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_cone import matching
from grade_neutral_joint import METRICS
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from rematch_supported import BASE, NEW, owners, validate
from seam_fragments import signature
from summarize_typed_construction import compare_maps
from summarize_visual_mates import interval

ARMS = (*NEW, *BASE)
CONTRASTS = tuple(("supported", b) for b in ARMS[1:])
SOURCES = {
    "supported_rematch": "rematch_supported",
    "typed_construction_grade": "grade_typed_construction",
    "supported_ease": "draw_supported_ease",
    "typed_construction": "draw_typed_construction",
}


def gates(scores, pairs):
    results = []
    base = {v["method"]: v for v in scores if v["support"] == "all"}
    a = base["supported"]
    for _, k in CONTRASTS:
        b = base[k]

        def improves(metric, k=k):
            p = next(r for r in pairs if r["control"] == k and r["metric"] == metric)
            return min(p["lo_ppm"], p["graph_lo"]) > 0

        v = {
            "intervals": int(improves("verified")),
            "joint": int(a["joint"] >= b["joint"]),
            "cut": int(a["t1_fail"] <= b["t1_fail"]),
            **{
                m: int(a[m + "_sum"] + 2000 * a["n"] >= b[m + "_sum"])
                for m in ("iou", "f1")
            },
        }
        results.append(
            {
                "control": k,
                **v,
                "pass_all": int(all(v.values())),
                "joint_intervals": int(improves("joint")),
            }
        )
    return results


def reason(z):
    if z["verified"]:
        raise ValueError("No verification loss")
    for field, name in (
        ("valid", "invalid"),
        ("complete", "assignment"),
        ("directed", "length"),
        ("cut_directed", "cut"),
        ("stable_cut", "rematch"),
        ("t2", "t2"),
    ):
        if not z[field]:
            return name
    raise ValueError("Unexplained loss")


def transfers(group, a, b):
    t = compare_maps(group, a, b)
    values = {}
    for label, i, j in (("won", a, b), ("lost", b, a)):
        reasons = Counter()
        same = 0
        for r in group:
            left, right = [r["scores"][k] for k in (i, j)]
            if left["verified"] and not right["verified"]:
                reasons[reason(right)] += 1
                same += int(matching(r, a) == matching(r, b))
        values[label] = sum(reasons.values())
        values[label + "_same"] = same
        for cause in ("invalid", "assignment", "length", "cut", "rematch", "t2"):
            values[label + "_" + cause] = reasons[cause]
    return {**t, **values}


def join(fresh, old, s, p, sig):
    if not (
        all(
            fresh["input"][k] == sig[k]
            for k in ("typed_construction", "supported_ease")
        )
        and all(
            fresh["input"][k] == old["input"][k]
            for k in ("typed_construction", "draw", "topology")
        )
        and fresh["rank"] == old["rank"] == s["rank"] == p["rank"]
    ):
        raise ValueError("Different designs")
    owner = owners(validate(s, p))
    if fresh["owners"] != owner or set(fresh["fresh"]) != {
        k for k in NEW if owner[k] == k
    }:
        raise ValueError("Changed executions")
    z = {k: {"score": old["scores"][k], "proof": old["proof"][k]} for k in BASE}
    for k in BASE:
        if z[k] != z[owner[k]]:
            raise ValueError("Duplicate proof mismatch")
    z.update(fresh["fresh"])
    return {
        "scores": {k: z[owner[k]]["score"] for k in ARMS},
        "proof": {k: z[owner[k]]["proof"] for k in ARMS},
        "tags": old["tags"],
        "exact": old["exact"],
    }


def tables(rows):
    scores = []
    pairs = []
    maps = []
    for tag, n in (("all", 500), ("unseen", 111)):
        group = [r for r in rows if tag in r["tags"]]
        if len(group) != n:
            raise ValueError("Bad support")
        for k in ARMS:
            g = [r["scores"][k] for r in group]
            z = {m: sum(v[m] for v in g) for m in g[0]}
            z.update(iou_sum=z["iou_ppm"], f1_sum=z["f1_ppm"])
            for m in ("pre_um", "end_um", "peak_um"):
                z["max_" + m] = max(v[m] for v in g)
            for m in ("pre_um", "end_um", "peak_um", "iou_ppm", "f1_ppm", "cd_um"):
                z[m] = round(z[m] / n)
            scores.append({"support": tag, "method": k, "n": n, **z})
        for a, b in CONTRASTS:
            t = transfers(group, a, b)
            maps.append({"support": tag, "method": a, "control": b, "n": n, **t})
            if tag != "all":
                continue
            delta = np.array(
                [
                    [r["scores"][a][k] - r["scores"][b][k] for k in METRICS]
                    for r in group
                ],
                float,
            )
            delta *= np.array([1e-6 if k.endswith("_ppm") else 1 for k in METRICS])
            summaries = cluster([r["exact"] for r in group], delta)
            for k, x, (avg, lo, hi), p in zip(
                METRICS, delta.T, interval(delta), summaries, strict=True
            ):
                if p["groups"] != 325 or p["delta_ppm"] != avg:
                    raise ValueError("Changed cluster")
                if k == "joint" and (
                    sum(x > 0) != t["gain"] or sum(x < 0) != t["loss"]
                ):
                    raise ValueError("Unpaired")
                pairs.append(
                    {
                        "method": a,
                        "control": b,
                        "metric": k,
                        "higher": int(sum(x > 0)),
                        "lower": int(sum(x < 0)),
                        "delta_ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                        "groups": p["groups"],
                        "graph_lo": p["lo_ppm"],
                        "graph_hi": p["hi_ppm"],
                    }
                )
    return {
        "allocation_scores.csv": scores,
        "allocation_pairs.csv": pairs,
        "allocation_maps.csv": maps,
        "allocation_gate.csv": gates(scores, pairs),
    }


def run(root, published):
    private(root)
    src = {k: inputs(root / k, "all", script) for k, script in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    m = src["supported_rematch"][0]
    g = src["typed_construction_grade"][0]
    if not (
        m["plan"] == digest(Path("docs/supported-rematch.md"))
        and g["plan"] == digest(Path("docs/typed-construction.md"))
        and m["pilot"] == digest(root / "typed_construction_grade/first/done.json")
        and all(
            digest(root / k / "all/done.json") == v
            for meta in (m, g)
            for k, v in meta["sources"].items()
        )
    ):
        raise ValueError("Wrong source")
    meta = {
        "code": digest(Path(__file__)),
        "sources": hashes,
        "helpers": {
            **m["helpers"],
            **g["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "summarize_typed_construction",
                    "summarize_visual_mates",
                    "cluster_plan_rules",
                )
            ),
        },
        "plan": m["plan"],
    }
    rows = []
    for i in range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append(join(*items, sig))
    data = tables(rows)
    out = root / "supported_report"
    if published:
        old, _ = inputs(out, "all", Path(__file__).stem)
        if meta != old or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in data.items()
        ):
            raise ValueError("Changed results")
        print("Verified independent allocations")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    finish(out, "all", {}, data)
    print(render(data["allocation_scores.csv"][:6]).decode())
    print(render(data["allocation_gate.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
