"""Paired native-drawing contrasts. Each design contributes once across initializations."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_forest_programs import SPEC
from draw_port_stream import checked
from grade_forest_programs import METHODS
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from repeat_typed_grade import ALL
from seam_fragments import signature
from summarize_visual_mates import interval

CONTROLS = (
    "median",
    "local",
    "product",
    "original",
    "mode",
    "m_mode",
    "equal",
    "m_equal",
    "declared",
    "raw",
    "m_raw",
)
METRICS = ("joint", "verified", "full_rule", "t1_fail", "iou_ppm", "f1_ppm")
RAW = ("raw", "m_raw")


def stage(z):
    if not z["valid"]:
        return "failed"
    if not z["complete"]:
        return "missing"
    if not z["full_rule"]:
        return "wrong"
    if not z["self_pass"]:
        return "unsolved"
    if z["t1_fail"]:
        return "cut"
    if not z["verified"]:
        return "unverified"
    return "passed"


def tables(rows, first):
    totals = []
    changes = []
    effects = []
    errors = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Wrong denominator")
        if not g:
            continue
        strata = {"support": tag, "n": len(g)}
        for s in ALL:
            context = {**strata, "seed": s}
            items = [r["scores"][s] for r in g]
            for m in METHODS:
                z = [case[m] for case in items]
                values = {k: sum(r[k] for r in z) for k in z[0]}
                for k in ("iou_ppm", "f1_ppm", "cd_um"):
                    values[k] = round(values[k] / len(g))
                values["peak_um"] = max(r["peak_um"] for r in z)
                if (
                    sum(
                        values[k]
                        for k in (
                            "valid",
                            "generation_rejected",
                            "solver_failed",
                            "relation_rejected",
                        )
                    )
                    != len(g)
                    or values["peak_um"] > 10000
                ):
                    raise ValueError("Incomplete scoring")
                totals.append({**context, "method": m, **values})
                if m not in RAW:
                    counts = {
                        k: sum(stage(r) == k for r in z)
                        for k in (
                            "failed",
                            "missing",
                            "wrong",
                            "unsolved",
                            "cut",
                            "unverified",
                            "passed",
                        )
                    }
                    if (
                        sum(counts.values()) != len(g)
                        or counts["passed"] != values["joint"]
                    ):
                        raise ValueError("Bad first-failure order")
                    errors.append({**context, "method": m, **counts})
            for m in CONTROLS:
                changes.append(
                    {
                        **context,
                        "control": m,
                        **{
                            metric + "_" + key: sum(
                                c["pair"][metric] - c[m][metric] == sign for c in items
                            )
                            for metric in ("joint", "verified", "full_rule", "t1_fail")
                            for key, sign in (("up", 1), ("down", -1))
                            if m not in RAW or metric not in ("joint", "full_rule")
                        },
                        **(
                            {
                                k + "_" + w: 0
                                for k in ("joint", "full_rule")
                                for w in ("up", "down")
                            }
                            if m in RAW
                            else {}
                        ),
                    }
                )
        if first:
            continue
        for m in CONTROLS:
            cols = [
                k for k in METRICS if m not in RAW or k not in ("full_rule", "joint")
            ]
            delta = np.mean(
                [
                    [
                        [r["scores"][s]["pair"][k] - r["scores"][s][m][k] for k in cols]
                        for r in g
                    ]
                    for s in ALL
                ],
                axis=0,
            )
            delta /= np.array([1e6 if k.endswith("_ppm") else 1.0 for k in cols])
            groups = cluster([r["group"] for r in g], delta)
            for k, (v, lo, hi), t in zip(cols, interval(delta), groups, strict=True):
                effects.append(
                    {
                        **strata,
                        "control": m,
                        "metric": k,
                        "delta_ppm": v,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                        "groups": t["groups"],
                        "group_lo": t["lo_ppm"],
                        "group_hi": t["hi_ppm"],
                    }
                )
    result = {
        "nativeforest_scores.csv": totals,
        "nativeforest_changes.csv": changes,
        "nativeforest_stages.csv": errors,
    }
    if effects:
        result["nativeforest_effects.csv"] = effects
    return result


def run(root, first, published):
    private(root)
    part = "first" if first else "all"
    folder = root / "forest_verification"
    m, idx = inputs(folder, part, "grade_forest_programs")
    src = root / "forest_patterns"
    _, draw = inputs(src, part, "draw_forest_programs")
    _, prior = inputs(root / "forest_number_grade", "all", "grade_forest_amount")
    if (
        m["origin"] != digest(src / "protocol.json")
        or m["spec"] != digest(SPEC)
        or m["prior"] != digest(root / "forest_number_grade/all/done.json")
    ):
        raise ValueError("Unpaired reports")
    out = root / "forest_summary"
    out.mkdir(exist_ok=True)
    meta = {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "draw_forest_programs",
                "grade_forest_programs",
                "cluster_plan_rules",
                "summarize_visual_mates",
                "direct_gather_mode",
            )
        ),
        "spec": digest(SPEC),
        "origin": digest(folder / "protocol.json"),
    }
    record_json(out / "protocol.json", meta)
    if not first:
        inputs(out, "first", Path(__file__).stem)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        row = checked(folder, idx, i)
        if row["input"] != [draw[name], prior[name]]:
            raise ValueError("Unpaired case")
        rows.append({k: row[k] for k in ("group", "unseen", "novel", "scores")})
    t = tables(rows, first)
    if not published:
        finish(out, part, {"verification": digest(folder / part / "done.json")}, t)
    _, files = inputs(out, part, Path(__file__).stem)
    if files["verification"] != digest(folder / part / "done.json"):
        raise ValueError("Changed origin")
    for name, data in t.items():
        path = out / part / name
        if path.read_bytes() != render(data) or (
            published and Path("reports", name).read_bytes() != render(data)
        ):
            raise ValueError("Wrong report")
        print(name, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
