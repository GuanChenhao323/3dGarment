"""Reconcile paired initial assignments, movement bounds and fidelity before projection."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_joint_commands import interval
from grade_local_shape_prior import ARMS, ARTIFACTS, METRICS
from grade_typed_links import SUPPORT
from local_shape_prior import PLAN
from plan_conditional_links import private
from predict_stitch_program import digest

PAIRS = (("geometry", "free"), ("role", "free"), ("role", "geometry"))
GATES = ("valid", "complete", "full_side", "full_rule", "feasible")


def stop(z):
    states = tuple(z[k] for k in GATES)
    if sorted(states, reverse=True) != list(states) or not set(states) <= {0, 1}:
        raise ValueError("Impossible state")
    return next((q for q in GATES if not z[q]), "ready")


def summarize(rows):
    totals = []
    effects = []
    stages = []
    for sub, n in SUPPORT.items():
        cohort = [r for r in rows if sub == "all" or r[sub]]
        if len(cohort) != n:
            raise ValueError("Population mismatch")
        scores = {
            k: np.array(
                [[r["scores"][k][f] for f in METRICS] for r in cohort], dtype=np.int64
            )
            for k in ARMS
        }
        for arm, values in scores.items():
            peak = values[:, METRICS.index("peak_um")]
            support = Counter()
            for r in cohort:
                support.update(r["support"])
            totals.append(
                {
                    "subset": sub,
                    "n": n,
                    "arm": arm,
                    **dict(zip(METRICS, values.sum(0).tolist(), strict=True)),
                    "max_um": int(peak.max()),
                    "peak_gt_10mm": int((peak > 10000).sum()),
                    "role_supported": support["role"],
                    "geometry_only": support["geometry"],
                    "unsupported": support["none"],
                }
            )
        for a, b in PAIRS:
            d = scores[a] - scores[b]
            ng, (lower, upper) = interval(d, [r["group"] for r in cohort])
            for j, k in enumerate(METRICS):
                x = d[:, j]
                scale = 1 if k in (*GATES, "cut_fail") else 100
                effects.append(
                    {
                        "subset": sub,
                        "arm": a,
                        "baseline": b,
                        "metric": k,
                        "n": n,
                        "groups": ng,
                        "up": int((x > 0).sum()),
                        "down": int((x < 0).sum()),
                        "net": int(x.sum()),
                        "delta": round(float(100 * x.mean() / scale), 6),
                        "lo": round(float(lower[j] / scale), 6),
                        "hi": round(float(upper[j] / scale), 6),
                    }
                )
            changes = Counter()
            for r in cohort:
                u, v = (stop(r["scores"][k]) for k in (a, b))
                if u == "ready" and v != "ready":
                    changes["gain_" + v] += 1
                if v == "ready" and u != "ready":
                    changes["loss_" + u] += 1
            stages.append(
                {
                    "subset": sub,
                    "arm": a,
                    "baseline": b,
                    **{
                        s + "_" + k: changes[s + "_" + k]
                        for s in ("gain", "loss")
                        for k in GATES
                    },
                }
            )
    return {
        "shapeprior_counts.csv": totals,
        "shapeprior_effects.csv": effects,
        "shapeprior_stages.csv": stages,
    }


def run(root, published):
    private(root)
    folder = root / "shape_prior_grade"
    meta, index = inputs(folder, "all", "grade_local_shape_prior")
    if meta["input"] != [h for _, _, h in ARTIFACTS] or meta["plan"] != digest(PLAN):
        raise ValueError("Changed plan")
    files = []
    for k, script, h in ARTIFACTS:
        src = root / k
        if digest(src / "all/done.json") != h:
            raise ValueError("Changed inputs")
        files.append(inputs(src, "all", script)[1])
    rows = []
    for i in range(1, 501):
        r = checked(folder, index, i)
        if r["input"] != [idx[f"case_{i:03d}.json"] for idx in files]:
            raise ValueError("Unpaired row")
        for k in ARMS:
            z = r["scores"][k]
            stop(z)
            radius = r["proofs"][k].get("radius")
            if z["feasible"] != int(
                z["full_rule"] and radius is not None and radius <= 10.00001
            ):
                raise ValueError("Displacement inconsistency")
        rows.append(r)
    print("source", digest(folder / "all/done.json"))
    out = root / "shape_prior_report/all"
    if not published:
        out.mkdir(parents=True, exist_ok=True)
    for name, table in summarize(rows).items():
        data = render(table)
        f = out / name
        if not published and not f.exists():
            with f.open("xb") as stream:
                stream.write(data)
        if (
            f.read_bytes() != data
            or published
            and (Path("reports") / name).read_bytes() != data
        ):
            raise ValueError("Changed published counts")
        print(name, digest(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
