"""Compare generated outlines with unchanged partners under fresh geometric matching."""

import argparse
import json
from pathlib import Path

from audit_occupancy import GRADE as VERIFY
from audit_occupancy import diagnose
from draw_assignment_prior import FILES, FIT, LEVELS, PLAN
from execute_local_shape_prior import GRADE
from grade_local_shape_prior import (
    LABELS,
    METRICS,
    batch,
    checked,
    cohort,
    digest,
    expand,
    expected,
    grade,
    inputs,
    movement,
    private,
    radius,
    reference,
    score,
    signature,
)
from plan_conditional_links import PILOT

DRAW = "e5d9ae239266de8eea27323ecd9544cbf07bde0652b82925857f80ce6e5e1ea3"


def measure(item, ref, old=None, replay=False):
    truth = reference(ref)
    target = expected(*truth)
    base = item["drawings"]["free"]
    anchor = None
    stats = {}
    proofs = {}
    for k in LEVELS:
        cached = old is not None and k in ("free", "role")
        if cached and not replay:
            proofs[k] = old["proofs"][k]
            stats[k] = old["scores"][k]
            if k == "free":
                anchor = proofs[k].get("trace")
            continue
        d = item["drawings"][k]
        z, tr, p = grade(d, *truth, anchor)
        row = dict.fromkeys(METRICS, 0)
        if p is not None:
            if k == "free":
                anchor = tr
            obj = d["geometry"]
            ops = expand(obj, item["rules"]["original"])
            a = score(target, obj["stitches"], ops, tr["correspondence"])["all"]
            if a["match"] != z["matched"] or a["complete"] != z["complete"]:
                raise ValueError("Mapping")
            r = radius(p, ops) if a["full_rule"] else None
            peak, mean = movement(base["geometry"], obj)
            row.update({m: z[m] for m in METRICS if m in z})
            row.update(
                full_side=a["full_side"],
                full_rule=a["full_rule"],
                correct=a["three"],
                feasible=int(r is not None and r <= 10.00001),
                peak_um=peak,
                mean_um=mean,
            )
            proofs[k] = {"trace": tr, "radius": r}
        else:
            proofs[k] = {"rejection": d["status"]}
        stats[k] = row
        if cached and (
            old["scores"][k] != row
            or json.loads(json.dumps(proofs[k])) != old["proofs"][k]
        ):
            raise ValueError("Changed baseline")
    return {"scores": stats, "proofs": proofs}


def run(root, paired, refs, first, replay):
    private(root)
    sources = [
        ("assignment_prior", "draw_assignment_prior", DRAW),
        GRADE,
        ("occupancy_verification", "verify_occupancy", VERIFY),
    ]
    files = []
    for name, script, h in sources:
        m, idx = inputs(root / name, "all", script)
        if (
            digest(root / name / "all/done.json") != h
            or "refs" in m
            and m["refs"] != digest(refs)
            or "paired" in m
            and m["paired"] != digest(paired / "paired.json")
        ):
            raise ValueError("Source")
        if name == "assignment_prior" and (
            m["fit"] != FIT
            or m["sources"] != [h for _, _, h in FILES]
            or m["plan"] != digest(PLAN)
        ):
            raise ValueError("Plan")
        files.append(idx)
    truth = cohort(paired, refs)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "draw_assignment_prior",
                "grade_local_shape_prior",
                "execute_local_shape_prior",
                "audit_occupancy",
                "verify_occupancy",
                "audit_ordered_instructions",
                "check_request_gate",
                "score_stitch_vertex",
                "score_stitch_program",
                "score_rule_recovery",
                "grade_forest_programs",
                "score_coupled_images",
                "draw_forest_programs",
                "draw_port_stream",
                "compare_vertex_transfer",
                "trace_command_transfer",
                "free_boundary_lengths",
                "solve_local_seam_graph",
                "guard_cut_geometry",
            )
        ),
        "refs": digest(refs),
        "paired": digest(paired / "paired.json"),
        "plan": digest(PLAN),
        "sources": [h for _, _, h in sources],
    }

    def one(i):
        d, g, v = [
            checked(root / n, f, i) for (n, _, _), f in zip(sources, files, strict=True)
        ]
        ref = truth[i - 1]
        if (
            d["input"][:2] != g["input"][::2]
            or d["input"][3] != v["input"][0]
            or d["runs"] != v["runs"]
            or any(g[k] != v[k] for k in LABELS)
        ):
            raise ValueError("Different images")
        rows = [
            measure(item, ref, None if j else g, i in PILOT)
            for j, item in enumerate(d["programs"])
        ]
        shared = {}
        if v["unseen"] and v["exact"]:
            if v["exact"] != ["global", "unary"]:
                raise ValueError("Wrong contour")
            j = v["runs"]["global"]
            item = d["programs"][j]
            for k, x in item["drawings"].items():
                if x["status"] == "ok":
                    a = diagnose({"drawing": x, "rules": item["rules"]}, ref)
                    if a["f1_ppm"] != rows[j]["scores"][k]["f1_ppm"]:
                        raise ValueError("F1")
                    shared[k] = a
        return {
            "input": [f[f"case_{i:03d}.json"] for f in files],
            **{k: v[k] for k in LABELS},
            "runs": d["runs"],
            "results": rows,
            "shared": shared,
        }

    batch(root / "assignment_grade", stamp, first, one, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
