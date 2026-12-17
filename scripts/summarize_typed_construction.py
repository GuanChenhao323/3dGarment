"""Bootstrap early-construction contrasts and separate mapping and request losses."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_typed_construction import ARMS
from grade_cone import matching
from grade_neutral_joint import METRICS
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from summarize_visual_mates import interval

CONTRASTS = tuple(("early", b) for b in ARMS if b != "early") + (
    ("separate_start", "separate"),
    ("equal_start", "equal"),
)


def gates(scores, pairs):
    base = {v["method"]: v for v in scores if v["support"] == "all"}
    early = base["early"]
    result = []
    for c in ("no_ease", "mode"):
        control = base[c]
        (b,) = [
            r
            for r in pairs
            if (r["method"], r["control"], r["metric"]) == ("early", c, "joint")
        ]
        flags = {
            "intervals": min(b["lo_ppm"], b["graph_lo"]) > 0,
            "verified": early["verified"] >= control["verified"],
            "cut": early["t1_fail"] <= control["t1_fail"],
        }
        for k in ("iou", "f1"):
            flags[k] = early[k + "_sum"] + 2000 * early["n"] >= control[k + "_sum"]
        if c == "no_ease":
            flags["controls"] = early["joint"] >= max(
                base[m]["joint"] for m in ("equal_start", "separate_start")
            )
        result.append(
            {
                "control": c,
                **{k: int(v) for k, v in flags.items()},
                "check_controls": int(c == "no_ease"),
                "pass_all": int(all(flags.values())),
            }
        )
        result[-1].setdefault("controls", 1)
    return result


def compare_maps(group, a, b):
    n = Counter()
    for r in group:
        x, y = matching(r, a), matching(r, b)
        same = x is not None and x == y
        l, h = r["scores"][a], r["scores"][b]
        n["same"] += int(same)
        n["unmatched_input"] += int(x is None or y is None)
        if same:
            n["complete"] += l["complete"]
            if l["complete"] != h["complete"]:
                raise ValueError("Changed complete flag")
            for k in ("joint", "verified", "full_rule", "self_pass"):
                n[k + "_a"] += l[k]
                n[k + "_b"] += h[k]
        for m, c, v in (("gain", l, h), ("loss", h, l)):
            if c["joint"] and not v["joint"]:
                n[m] += 1
                n[m + "_same"] += int(same)
                for k in ("verified", "full_rule", "self_pass"):
                    n[m + "_fail_" + k] += 1 - v[k]
    fields = ["same", "unmatched_input", "complete"]
    fields.extend(
        k + "_" + p
        for k in ("joint", "verified", "full_rule", "self_pass")
        for p in ("a", "b")
    )
    fields.extend(
        m + s
        for m in ("gain", "loss")
        for s in ("", "_same", "_fail_verified", "_fail_full_rule", "_fail_self_pass")
    )
    return {k: n[k] for k in fields}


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
            t = compare_maps(group, a, b)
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
        "construction_scores.csv": scores,
        "construction_pairs.csv": pairs,
        "construction_maps.csv": maps,
        "construction_gate.csv": gates(scores, pairs),
    }


def run(root, published):
    private(root)
    src = root / "typed_construction_grade"
    m, idx = inputs(src, "all", "grade_typed_construction")
    if m["plan"] != digest(Path("docs/typed-construction.md")) or any(
        digest(root / k / "all/done.json") != v for k, v in m["sources"].items()
    ):
        raise ValueError("Wrong sources")
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "grade_typed_construction",
                    "cluster_plan_rules",
                    "summarize_visual_mates",
                )
            ),
        },
        "source_grade": digest(src / "all/done.json"),
        "plan": m["plan"],
    }
    data = tables([checked(src, idx, i) for i in range(1, 501)])
    out = root / "typed_construction_report"
    if published:
        old, _ = inputs(out, "all", Path(__file__).stem)
        if meta != old or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in data.items()
        ):
            raise ValueError("Changed results")
        print("Verified timing results")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    finish(out, "all", {}, data)
    print(render(data["construction_scores.csv"][:7]).decode())
    print(render(data["construction_gate.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
