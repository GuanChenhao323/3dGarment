"""Report paired changes and decisions with the full frozen denominators."""

import argparse
import csv
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from project_context_kernel import ARMS, PLAN
from seam_fragments import signature
from summarize_bundle_execution import METRICS
from summarize_visual_mates import interval
from verify_context_kernel import BLIND, NUMBERS

CONTROLS = ("typed", "position")
TEST = ("frequency", "plan")


def gate(main, base, pairs):
    tests = [
        r for r in pairs if r["method"] == main["method"] and r["metric"] == "joint"
    ]
    if {r["control"] for r in tests} != set(CONTROLS) or len(tests) != 2:
        raise ValueError("Missing contrasts")
    flags = {
        "paired": int(all(min(r["lo_ppm"], r["group_lo"]) > 0 for r in tests)),
        "verified": int(all(main["verified"] >= base[k]["verified"] for k in CONTROLS)),
        "cut": int(all(main["t1_fail"] <= base[k]["t1_fail"] for k in CONTROLS)),
        "fidelity": int(
            all(
                main[t] + 1000000 >= base[k][t]
                for k in CONTROLS
                for t in ("iou_sum", "f1_sum")
            )
        ),
    }
    return {**flags, "adopt": int(all(flags.values()))}


def effects(rows):
    keys = [(a, b, k) for a in TEST for b in CONTROLS for k in METRICS]
    diff = np.array(
        [[r["scores"][a][k] - r["scores"][b][k] for a, b, k in keys] for r in rows],
        float,
    )
    for j, (_, _, k) in enumerate(keys):
        if k.endswith("_ppm"):
            diff[:, j] /= 1e6
    groups = cluster([r["group"] for r in rows], diff)
    results = []
    for (a, b, k), d, (avg, lo, hi), z in zip(
        keys, diff.T, interval(diff), groups, strict=True
    ):
        if avg != z["delta_ppm"] or z["groups"] != 325:
            raise ValueError("Inconsistent weights")
        results.append(
            {
                "method": a,
                "control": b,
                "metric": k,
                "higher": int(sum(d > 0)),
                "lower": int(sum(d < 0)),
                "delta_ppm": int(avg),
                "lo_ppm": int(lo),
                "hi_ppm": int(hi),
                "groups": z["groups"],
                "group_lo": z["lo_ppm"],
                "group_hi": z["hi_ppm"],
            }
        )
    return results


def tables(rows):
    scores = []
    for tag, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        g = [r for r in rows if tag in r["tags"]]
        if len(g) != n:
            raise ValueError("Wrong subset")
        for k in ARMS:
            z = [r["scores"][k] for r in g]
            sums = {t: sum(v[t] for v in z) for t in z[0]}
            sums.update(
                peak_um=max(v["peak_um"] for v in z),
                iou_sum=sums["iou_ppm"],
                f1_sum=sums["f1_ppm"],
            )
            for m in ("iou_ppm", "f1_ppm", "cd_um"):
                sums[m] = round(sums[m] / n)
            scores.append({"support": tag, "method": k, "n": n, **sums})
    base = {r["method"]: r for r in scores if r["support"] == "all"}
    with Path("reports/number_scores.csv").open(encoding="ascii") as f:
        prior = {r["method"]: r for r in csv.DictReader(f) if r["support"] == "all"}
    for a, b in zip(CONTROLS, ("median", "frequency"), strict=True):
        if {k: str(v) for k, v in base[a].items()} != {**prior[b], "method": a}:
            raise ValueError("Changed control")
    pairs = effects(rows)
    return {
        "context_execution_scores.csv": scores,
        "context_execution_pairs.csv": pairs,
        "context_execution_gate.csv": [
            {
                "method": a,
                "new_solves_total": sum(r["computed"] for r in rows),
                **gate(base[a], base, pairs),
            }
            for a in TEST
        ],
    }


def run(root, published):
    private(root)
    source = root / "context_execution"
    old, f = inputs(source, "all", "verify_context_kernel")
    if not (
        old["sources"]["context_grade"] == BLIND
        and old["sources"]["number_grade"] == NUMBERS
        and old["plan"] == digest(PLAN)
        and all(
            digest(root / k / "all/done.json") == h for k, h in old["sources"].items()
        )
    ):
        raise ValueError("Changed study")
    stamp = {
        "code": digest(Path(__file__)),
        "source": digest(source / "all/done.json"),
        "helpers": {
            **old["helpers"],
            **signature(
                (
                    "verify_context_kernel",
                    "summarize_bundle_execution",
                    "cluster_plan_rules",
                    "summarize_visual_mates",
                    "check_plan_evidence",
                )
            ),
        },
    }
    rows = [checked(source, f, i) for i in range(1, 501)]
    t = tables(rows)
    out = root / "context_execution_report"
    if published:
        m, _ = inputs(out, "all", Path(__file__).stem)
        if stamp != m or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed reports")
        print("Verified context execution")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    finish(out, "all", {}, t)
    print(render(t["context_execution_gate.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
