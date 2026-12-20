"""Independently check each distinct Free drawing and reuse identical baseline programs."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_occupancy import PLANS, POLICIES, SPEC
from draw_port_stream import checked
from grade_forest_programs import verifier
from grade_neutral_joint import EXTRA, FIELDS
from grade_stitch_vertex import as_trace
from grade_typed_links import SUPPORT
from guard_cut_geometry import failures
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from plan_occupancy_tree import ARMS
from predict_stitch_program import digest
from run_free_boundary import mapping_of
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from score_stitch_vertex import grade as initial
from seam_fragments import signature
from stitch_topology import contour_key, structure
from trace_command_transfer import LABELS, SOURCES

from sewable.gen.stitch_program import expand

STRUCT = "28d301d45a49cbceafa8d79ab0ae5bab009fa7f2c2f87056a4edc481fe7eefc4"
METRICS = (
    "valid",
    "generation_rejected",
    "relation_rejected",
    "solver_failed",
    "complete",
    "post_complete",
    "verified",
    "full_rule",
    "joint",
    "exact_joint",
    "t2",
    "cut_directed",
    "stable_cut",
    "iou_ppm",
    "f1_ppm",
    "fixed",
    "harmed",
)
OPTIONS = ("raw", *POLICIES)


def verify(item, ref):
    d = item["drawing"]
    if d["status"] != "ok":
        if any(
            s["status"] != "generation_rejected" for s in item["solutions"].values()
        ):
            raise ValueError("Rejection")
        z = dict.fromkeys((*FIELDS, *EXTRA), 0)
        z["generation_rejected"] = 1
        return dict.fromkeys(OPTIONS, z), {"rejection": d["status"]}
    truth = reference(ref)
    target = expected(*truth)
    obj = d["geometry"]
    shape = contour_key(*structure(json.loads(ref["geometry_text"])))
    exact = int(contour_key(*structure(obj)) == shape)
    base, tr, p = initial(d, *truth, None)
    trace = as_trace(tr)
    proof = {"initial": tr, "final": {}}
    check = verifier(
        p,
        mapping_of(p, ref, trace),
        trace,
        base,
        failures(p),
        exact,
        {},
        proof,
        target,
        obj,
    )
    results = {
        "raw": check(
            {"status": "ok", "step": {"solution": {}, "factor": 0.0}}, None, "raw"
        )
    }
    for k in POLICIES:
        results[k] = check(item["solutions"][k], expand(obj, item["rules"][k]), k)
    return results, proof


def evaluate(draw, prior, structure_grade, ref):
    base = {k: prior["scores"]["1212"][k] for k in OPTIONS}
    scores = [base]
    proofs = []
    for item in draw["new"]:
        z, p = verify(item, ref)
        scores.append(z)
        proofs.append(p)
    if any(prior[k] != structure_grade[k] for k in LABELS):
        raise ValueError("Subsets changed")
    runs = draw["runs"]
    exact = [k for k in ARMS if structure_grade["runs"][k]["exact_full"]]
    return {
        **{k: prior[k] for k in LABELS},
        "runs": runs,
        "scores": scores,
        "proofs": proofs,
        "exact": exact,
    }


def tables(rows, first):
    counts = []
    for sub, n in {**SUPPORT, "shared": 1}.items():
        g = [
            r
            for r in rows
            if sub == "all"
            or (r["unseen"] and r["exact"] if sub == "shared" else r[sub])
        ]
        if not first and len(g) != n:
            raise ValueError("Subset")
        if not g:
            continue
        if sub == "shared" and any(
            r["exact"] != ["global", "unary"]
            or r["runs"]["global"] != r["runs"]["unary"]
            or r["novel"]
            for r in g
        ):
            raise ValueError("Shared recovery changed")
        for k in ARMS:
            for policy in OPTIONS:
                values = [r["scores"][r["runs"][k]][policy] for r in g]
                before = [r["scores"][0][policy] for r in g]
                changes = {}
                for f in ("complete", "verified", "joint"):
                    delta = [a[f] - b[f] for a, b in zip(values, before, strict=True)]
                    changes[f + "_gain"] = delta.count(1)
                    changes[f + "_loss"] = delta.count(-1)
                counts.append(
                    {
                        "subset": sub,
                        "arm": k,
                        "method": policy,
                        "n": len(g),
                        "changed": sum(int(r["runs"][k] != 0) for r in g),
                        **{f: sum(a[f] for a in values) for f in METRICS},
                        **changes,
                    }
                )
    return {"occgeo_counts.csv": counts}


def run(root, paired, refs, first, published):
    private(root)
    name, script, h = SOURCES[3]
    specs = [
        ("occupancy_draw", "draw_occupancy"),
        (name, script),
        ("occupancy_grade", "grade_occupancy_tree"),
    ]
    inputs_all = [inputs(root / n, "all", s) for n, s in specs]
    hashes = [digest(root / n / "all/done.json") for n, _ in specs]
    a, b, c = [m for m, _ in inputs_all]
    if not (
        a["predictions"] == c["draw"] == PLANS
        and a["plan"] == digest(SPEC)
        and a["baseline"] == SOURCES[2][2]
        and hashes[1:] == [h, STRUCT]
        and b["refs"] == c["refs"] == digest(refs)
        and a["paired"] == b["paired"] == c["paired"] == digest(paired / "paired.json")
    ):
        raise ValueError("Incompatible inputs")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {
            **b["helpers"],
            **signature(
                (
                    "grade_forest_programs",
                    "grade_occupancy_tree",
                    "draw_occupancy",
                    "grade_neutral_joint",
                    "grade_typed_links",
                    "trace_command_transfer",
                    "check_plan_evidence",
                    "marginal_draw",
                )
            ),
        },
        "plan": digest(SPEC),
        "inputs": hashes,
        "paired": a["paired"],
        "refs": c["refs"],
    }
    part = "first" if first else "all"
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        v = [
            checked(root / n, files, i)
            for (n, _), (_, files) in zip(specs, inputs_all, strict=True)
        ]
        if v[0]["input"][0] != v[2]["input"][0] or v[0]["input"][1] != v[1]["input"][0]:
            raise ValueError("Different draws")
        rows.append(
            {
                "rank": i,
                "input": [f[f"case_{i:03d}.json"] for _, f in inputs_all],
                **evaluate(*v, truth[i - 1]),
            }
        )
    rows = json.loads(json.dumps(rows, allow_nan=False))
    data = tables(rows, first)
    out = root / "occupancy_verification"
    if not published:
        seal(out, stamp, rows, first, data)
    meta, index = inputs(out, part, Path(__file__).stem)
    if meta != stamp:
        raise ValueError("Protocol drift")
    for r in rows:
        if checked(out, index, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed verdict")
    for file, t in data.items():
        p = out / part / file
        if (
            p.read_bytes() != render(t)
            or published
            and (Path("reports") / file).read_bytes() != render(t)
        ):
            raise ValueError("Table drift")
        print(file, digest(p))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    opts = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        opts.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
