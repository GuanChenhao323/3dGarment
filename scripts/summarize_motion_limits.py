"""Paired retention comparisons on matched generated patterns at a fixed budget."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_motion_limits import GRADES, KINDS
from motion_margin import POLICIES
from plan_conditional_links import private
from predict_motion_limits import ARMS, SPEC, STATUS
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from summarize_visual_mates import interval

BASE = Path("reports/motion_scores.csv")
METRICS = ("retained_joint", "retained", "joint", "verified", "t2", "iou_ppm", "f1_ppm")
FIELDS = (
    "valid",
    "relation_rejected",
    "complete",
    "t1_fail",
    "over",
    "fixed",
    "harmed",
    "lost",
    "reassigned",
    "self_pass",
    "full_rule",
    "dxf_valid",
    "dxf_error",
    "dxf_pass",
    "mesh_valid",
    "mesh_error",
    "mesh_pass",
    *METRICS,
)


def aggregate(rows, m, s):
    records = [r["scores"][m][s] for r in rows]
    total = {k: sum(z[k] for z in records) for k in FIELDS}
    for z in records:
        if not (
            0
            <= z["retained_joint"]
            <= z["joint"]
            <= z["verified"]
            <= z["complete"]
            <= z["valid"]
            <= 1
            and z["retained_joint"] <= z["retained"] <= z["verified"]
            and z["retained"] == z["dxf_pass"] * z["mesh_pass"]
            and z["peak_um"] <= 30000
        ):
            raise ValueError("Inconsistent success")
    if total["valid"] + total["relation_rejected"] != len(rows):
        raise ValueError("Wrong denominator")
    for k in ("iou", "f1"):
        total[k + "_sum"] = total[k + "_ppm"]
        total[k + "_ppm"] = round(total[k + "_sum"] / len(rows))
    total["cd_um"] = (
        round(sum(z["cd_um"] for z in records) / total["valid"])
        if total["valid"]
        else -1
    )
    total["peak_um"] = max(z["peak_um"] for z in records)
    return total


def contrasts():
    for m in ARMS:
        for a, b in (("fixed", "direct"), ("scaled", "direct"), ("scaled", "fixed")):
            yield m, a, m, b
    for m in ARMS[1:]:
        for k in KINDS:
            yield "program", k, m, k


def pairs(rows):
    result = []
    for m, a, c, b in contrasts():
        delta = np.array(
            [
                [r["scores"][m][a][k] - r["scores"][c][b][k] for k in METRICS]
                for r in rows
            ],
            float,
        )
        delta *= np.array([1e-6 if k.endswith("_ppm") else 1.0 for k in METRICS])
        bounds = cluster([r["group"] for r in rows], delta)
        for k, x, (avg, lo, hi), g in zip(
            METRICS, delta.T, interval(delta), bounds, strict=True
        ):
            if abs(avg - g["delta_ppm"]) > 1:
                raise ValueError("Point mismatch")
            result.append(
                {
                    "method": m,
                    "schedule": a,
                    "control": c,
                    "baseline": b,
                    "metric": k,
                    "n": len(rows),
                    "higher": int(sum(x > 0)),
                    "lower": int(sum(x < 0)),
                    "delta_ppm": int(avg),
                    "lo_ppm": int(lo),
                    "hi_ppm": int(hi),
                    "groups": g["groups"],
                    "group_lo": g["lo_ppm"],
                    "group_hi": g["hi_ppm"],
                }
            )
    return result


def choose(scores, comparisons):
    records = {
        r["schedule"]: r
        for r in scores
        if r["support"] == "outside" and r["method"] == "program"
    }
    prior = records["direct"]
    gates = []
    eligible = []
    for k in POLICIES:
        z = records[k]
        entry = next(
            r
            for r in comparisons
            if (r["method"], r["control"], r["schedule"], r["baseline"], r["metric"])
            == ("program", "program", k, "direct", "retained_joint")
        )
        signal = entry["group_lo"] > 0
        keep = all(z[field] >= prior[field] for field in ("retained", "joint"))
        fidelity = all(
            z[field] >= prior[field] - 5000 * prior["n"]
            for field in ("iou_sum", "f1_sum")
        )
        passed = int(signal and keep and fidelity)
        if passed:
            eligible.append(k)
        gates.append(
            {
                "schedule": k,
                "signal": int(signal),
                "keep": int(keep),
                "fidelity": int(fidelity),
                "eligible": passed,
            }
        )
    pick = max(eligible, key=lambda k: records[k]["retained_joint"], default="direct")
    return [{**r, "choice": pick} for r in gates]


def tables(rows):
    with BASE.open(newline="") as f:
        old = {
            (r["support"], r["method"]): r
            for r in csv.DictReader(f)
            if r["schedule"] == "direct"
        }
    scores = []
    gate = []
    output = {}
    for label, n in (("outside", 484), ("prior", 16), ("all", 500), ("novel", 42)):
        group = [
            r
            for r in rows
            if {
                "all": True,
                "outside": not r["prior"],
                "prior": r["prior"],
                "novel": r["novel"],
            }[label]
        ]
        if len(group) != n:
            raise ValueError("Cohort changed")
        for m in ARMS:
            for k in KINDS:
                z = aggregate(group, m, k)
                ident = {"support": label, "method": m, "schedule": k, "n": n}
                scores.append({**ident, **z})
                if k == "direct":
                    if label in ("all", "novel"):
                        ref = old[label, m]
                        if any(int(ref[j]) != v for j, v in z.items() if j in ref):
                            raise ValueError("Direct differs")
                else:
                    c = Counter(r["status"][m][k] for r in group)
                    if set(c) - set(STATUS):
                        raise ValueError("Unrecognized status")
                    for r in group:
                        if (
                            r["status"][m][k] != "accepted"
                            and r["scores"][m][k] != r["scores"][m]["direct"]
                        ):
                            raise ValueError("Changed fallback")
                    gate.append({**ident, **{j: c[j] for j in STATUS}})
        if label in ("all", "outside"):
            output["cumulative_" + label + ".csv"] = pairs(group)
    output.update(
        {
            "cumulative_scores.csv": scores,
            "cumulative_gate.csv": gate,
            "cumulative_decision.csv": choose(scores, output["cumulative_outside.csv"]),
        }
    )
    return output


def run(root, published):
    private(root)
    folder = root / "cumulative_grade"
    m, idx = inputs(folder, "all", "grade_motion_limits")
    p, _ = inputs(root / "cumulative_plan", "all", "predict_motion_limits")
    if (
        p["spec"] != digest(SPEC)
        or m["inputs"]["cumulative_plan"]
        != digest(root / "cumulative_plan/all/done.json")
        or m["inputs"]["motion_grade"] != GRADES
    ):
        raise ValueError("Mismatched parents")
    out = root / "cumulative_report"
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "parent": digest(folder / "all/done.json"),
        "base": digest(BASE),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "grade_motion_limits",
                    "cluster_plan_rules",
                    "summarize_visual_mates",
                    "check_plan_evidence",
                )
            ),
        },
    }
    if published:
        prev, _ = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Protocol mismatch")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
    data = tables([checked(folder, idx, i) for i in range(1, 501)])
    if not published:
        finish(out, "all", {}, data)
    for k, v in data.items():
        if (
            published
            and not render(v)
            == (out / "all" / k).read_bytes()
            == (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Report mismatch")
        print(k, digest(out / "all" / k))
    print(data["cumulative_decision.csv"])
    print(digest(out / "all/done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
