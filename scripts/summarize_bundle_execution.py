"""Summarize paired execution and follow gains and losses in instruction recovery."""

import argparse
import csv
from pathlib import Path

import numpy as np
from bundle_neighbors import ARMS
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from summarize_visual_mates import interval
from verify_bundle_neighbors import BLIND, VERIFY

CONTROLS = ("typed", "fixed", "shift")
METRICS = (
    "joint",
    "verified",
    "full_rule",
    "self_pass",
    "t2",
    "strict",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
    "over",
    "fixed",
    "harmed",
)


def gate(main, base, pairs):
    check = {
        r["control"]: min(r["lo_ppm"], r["group_lo"]) > 0
        for r in pairs
        if r["metric"] == "joint"
    }
    if set(check) != set(CONTROLS):
        raise ValueError("Missing control")
    flags = {
        "paired": int(all(check.values())),
        "verified": int(main["verified"] >= base["verified"]),
        "cut": int(main["t1_fail"] <= base["t1_fail"]),
        "fidelity": int(
            all(main[k] + 1000000 >= base[k] for k in ("iou_sum", "f1_sum"))
        ),
    }
    return {**flags, "adopt": int(all(flags.values()))}


def effects(rows):
    keys = [(c, k) for c in CONTROLS for k in METRICS]
    diff = np.array(
        [[r["scores"]["joint"][k] - r["scores"][c][k] for c, k in keys] for r in rows],
        float,
    )
    for j, (_, k) in enumerate(keys):
        if k.endswith("_ppm"):
            diff[:, j] /= 1e6
    groups = cluster([r["group"] for r in rows], diff)
    results = []
    for (c, k), d, (avg, lo, hi), z in zip(
        keys, diff.T, interval(diff), groups, strict=True
    ):
        if avg != z["delta_ppm"] or z["groups"] != 325:
            raise ValueError("Inconsistent design weights")
        results.append(
            {
                "control": c,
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


def transition(rows):
    results = []
    for a, b, key, n in (
        (0, 1, "gain", 6),
        (1, 0, "loss", 5),
        (1, 1, "both", 89),
        (0, 0, "neither", 400),
    ):
        sub = [
            r["scores"]
            for r in rows
            if r["scores"]["typed"]["full_rule"] == a
            and r["scores"]["joint"]["full_rule"] == b
        ]
        if len(sub) != n:
            raise ValueError("Changed program recovery")
        for method in ("typed", "joint"):
            z = [r[method] for r in sub]
            sums = {
                k: sum(s[k] for s in z)
                for k in (
                    "valid",
                    "verified",
                    "directed",
                    "t1_fail",
                    "stable_cut",
                    "t2",
                    "self_pass",
                    "joint",
                )
            }
            results.append({"transition": key, "method": method, "n": n, **sums})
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
    with Path("reports/typed_transfer_scores.csv").open(encoding="ascii") as f:
        prior = next(csv.DictReader(f))
    if {k: str(v) for k, v in base["typed"].items()} != prior:
        raise ValueError("Changed baseline")
    pairs = effects(rows)
    return {
        "bundle_execution_scores.csv": scores,
        "bundle_execution_pairs.csv": pairs,
        "bundle_execution_transfers.csv": transition(rows),
        "bundle_execution_decision.csv": [
            {
                "new_solves": sum(r["computed"] for r in rows),
                **gate(base["joint"], base["typed"], pairs),
            }
        ],
    }


def run(root, published):
    private(root)
    source = root / "bundle_execution"
    old, f = inputs(source, "all", "verify_bundle_neighbors")
    if not (
        old["sources"]["bundle_neighbor_grade"] == BLIND
        and old["sources"]["typed_verify"] == VERIFY
        and old["plan"] == digest(Path("docs/bundle-projection.md"))
        and all(
            digest(root / k / "all/done.json") == h for k, h in old["sources"].items()
        )
    ):
        raise ValueError("Changed projections")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "grade": digest(source / "all/done.json"),
        "plan": old["plan"],
        "helpers": {
            **old["helpers"],
            **signature(
                (
                    "verify_bundle_neighbors",
                    "cluster_plan_rules",
                    "summarize_visual_mates",
                    "check_plan_evidence",
                )
            ),
        },
    }
    rows = [checked(source, f, i) for i in range(1, 501)]
    t = tables(rows)
    out = root / "bundle_execution_report"
    if published:
        m, _ = inputs(out, "all", Path(__file__).stem)
        if stamp != m or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed effects")
        print("Verified execution")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    finish(out, "all", {}, t)
    print(render(t["bundle_execution_decision.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
