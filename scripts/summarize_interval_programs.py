"""Trace ordered recoveries to independent verification on generated geometry."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_interval_programs import READERS, SPEC
from draw_port_stream import checked
from grade_interval_programs import PRIOR
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from repeat_typed_grade import ALL
from seam_fragments import signature
from summarize_forest_programs import METRICS, stage
from summarize_visual_mates import interval

STAGES = ("failed", "missing", "wrong", "unsolved", "cut", "unverified", "passed")
METHODS = (*PRIOR, *READERS)


def trace(items):
    rows = []
    for tag in ("gain", "loss", "both", "neither"):
        subset = [v for v in items if v[0] == tag]
        for k in ("joint", "original"):
            selected = [r[k] for _, r in subset]
            counts = {name: sum(stage(z) == name for z in selected) for name in STAGES}
            if sum(counts.values()) != len(selected):
                raise ValueError("Incomplete trace")
            rows.append(dict(ordered=tag, reader=k, n=len(subset), **counts))
    return rows


def tables(rows, first):
    scores = []
    changes = []
    effects = []
    transfer = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Different denominator")
        if not g:
            continue
        items = []
        for s in ALL:
            here = {"support": tag, "seed": s, "n": len(g)}
            plans = [r["scores"][s] for r in g]
            for r, plan in zip(g, plans, strict=True):
                o = r["ordered"][s]
                key = ("neither", "loss", "gain", "both")[
                    2 * (o["joint"] == 4) + (o["original"] == 4)
                ]
                items.append((key, plan))
            for k in METHODS:
                group = [p[k] for p in plans]
                total = {f: sum(v[f] for v in group) for f in group[0]}
                if sum(
                    total[f]
                    for f in (
                        "valid",
                        "generation_rejected",
                        "solver_failed",
                        "relation_rejected",
                    )
                ) != len(g):
                    raise ValueError("Dropped failures")
                for f in ("iou_ppm", "f1_ppm", "cd_um"):
                    total[f] = round(total[f] / len(g))
                total["peak_um"] = max(v["peak_um"] for v in group)
                if total["peak_um"] > 10000:
                    raise ValueError("Excess movement")
                failures = {
                    "first_" + name: sum(stage(z) == name for z in group)
                    if k != "raw"
                    else 0
                    for name in STAGES
                }
                if failures["first_passed"] != total["joint"]:
                    raise ValueError("Changed joint definition")
                scores.append(dict(**here, reader=k, **total, **failures))
                if k != "joint":
                    contrasts = {
                        f + "_" + key: sum(
                            p["joint"][f] - p[k][f] == sign for p in plans
                        )
                        if k != "raw" or f not in ("joint", "full_rule")
                        else 0
                        for f in ("joint", "verified", "full_rule", "t1_fail")
                        for key, sign in (("up", 1), ("down", -1))
                    }
                    changes.append(dict(**here, control=k, **contrasts))
        transfer.extend(dict(support=tag, **v) for v in trace(items))
        if first:
            continue
        for k in METHODS:
            if k == "joint":
                continue
            cols = [f for f in METRICS if k != "raw" or f not in ("joint", "full_rule")]
            values = np.array(
                [
                    [[p[s]["joint"][f] - p[s][k][f] for f in cols] for s in ALL]
                    for p in (r["scores"] for r in g)
                ]
            ).mean(1)
            values /= np.array([1e6 if f.endswith("_ppm") else 1.0 for f in cols])
            grouped = cluster([r["group"] for r in g], values)
            for f, (v, a, b), u in zip(cols, interval(values), grouped, strict=True):
                effects.append(
                    {
                        "support": tag,
                        "control": k,
                        "metric": f,
                        "delta_ppm": v,
                        "lo_ppm": a,
                        "hi_ppm": b,
                        "groups": u["groups"],
                        "group_lo": u["lo_ppm"],
                        "group_hi": u["hi_ppm"],
                    }
                )
    out = {
        "intdraw_scores.csv": scores,
        "intdraw_changes.csv": changes,
        "intdraw_transfer.csv": transfer,
    }
    if not first:
        out["intdraw_effects.csv"] = effects
    return out


def run(root, first, published):
    private(root)
    part = "first" if first else "all"
    src = root / "interval_verification"
    meta, idx = inputs(src, part, "grade_interval_programs")
    if meta["spec"] != digest(SPEC) or any(
        digest(root / k / "all/done.json") != v for k, v in meta["inputs"].items()
    ):
        raise ValueError("Changed drawings")
    out = root / "interval_summary"
    out.mkdir(exist_ok=True)
    record = {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "grade_interval_programs",
                "draw_interval_programs",
                "summarize_forest_programs",
                "summarize_visual_mates",
                "cluster_plan_rules",
                "grade_typed_links",
                "direct_gather_mode",
            )
        ),
        "spec": digest(SPEC),
        "origin": digest(src / "protocol.json"),
    }
    record_json(out / "protocol.json", record)
    if not first:
        inputs(out, "first", Path(__file__).stem)
    rows = []
    for i in PILOT if first else range(1, 501):
        row = checked(src, idx, i)
        rows.append(
            {
                k: row[k]
                for k in ("group", "unseen", "novel", "ordered", "scores", "fresh")
            }
        )
    result = tables(rows, first)
    if not published:
        finish(out, part, {"verification": digest(src / part / "done.json")}, result)
    _, files = inputs(out, part, Path(__file__).stem)
    if files["verification"] != digest(src / part / "done.json"):
        raise ValueError("Stale grades")
    for k, t in result.items():
        path = out / part / k
        if (
            path.read_bytes() != render(t)
            or published
            and path.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Summary drift")
        print(k, digest(path))
    print("fresh", sum(r["fresh"] for r in rows))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
