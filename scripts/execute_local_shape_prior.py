"""Project generated Role outlines before independent matching and rematching."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_forest_programs import batch
from draw_port_stream import checked
from grade_common_start import declarations
from grade_forest_programs import verifier
from grade_local_shape_prior import ARTIFACTS
from grade_neutral_joint import EXTRA, FIELDS
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from local_shape_prior import SEED
from plan_conditional_links import PILOT, private
from predict_receiver import solve
from predict_stitch_program import digest
from run_free_boundary import attempt, mapping_of
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from score_stitch_vertex import grade as initial
from seam_fragments import signature
from stitch_topology import contour_key, structure
from trace_command_transfer import LABELS

from sewable.gen.stitch_program import expand

PLAN = Path("docs/local-shape-execution.md")
GRADE = (
    "shape_prior_grade",
    "grade_local_shape_prior",
    "fce29dd2c62c0f5a23bc32e3f831e4ab1c06242d36d72bcc4c39265ff61cbd2b",
)
POLICIES = ("original", "mode", "equal")
ALL = ("raw", *POLICIES, "declared")
BLIND = (ARTIFACTS[0], ARTIFACTS[2])


def policies(d):
    pairs = {k: d["entries"][d["runs"][SEED][k]] for k in POLICIES}
    (u,) = {e["draft"] for e in pairs.values()}
    return u, {k: e["rules"] for k, e in pairs.items()}


def evaluate(ref, d, rules, solutions, anchor=None):
    if d["status"] != "ok":
        if any(v["status"] != "generation_rejected" for v in solutions.values()):
            raise ValueError("Changed rejection")
        z = {**dict.fromkeys((*FIELDS, *EXTRA), 0), "generation_rejected": 1}
        return dict.fromkeys(ALL, z), {"rejection": d["status"]}
    truth = reference(ref)
    target = expected(*truth)
    obj = d["geometry"]
    exact = int(
        contour_key(*structure(obj))
        == contour_key(*structure(json.loads(ref["geometry_text"])))
    )
    base, tr, p = initial(d, *truth, anchor)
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
    scores = {
        "raw": check(
            {"status": "ok", "step": {"solution": {}, "factor": 0.0}}, None, "raw"
        )
    }
    for k in POLICIES:
        scores[k] = check(solutions[k], expand(obj, rules[k]), k)
    ops = declarations(p, trace["oracle"])
    sol = attempt(p, ops, True, True)
    scores["declared"] = check(sol, ops, "declared")
    proof["privileged"] = {"ops": ops, "solution": sol}
    if scores["declared"]["full_rule"] != base["complete"]:
        raise ValueError("Declared mismatch")
    return scores, proof


def run(root, paired, refs, first, replay, grade):
    private(root)
    records = list(BLIND)
    out = root / "shape_prior_solve_v2"
    if grade:
        records.extend(
            [
                ARTIFACTS[1],
                GRADE,
                (out.name, Path(__file__).stem, digest(out / "all/done.json")),
            ]
        )
    files = []
    for name, script, h in records:
        folder = root / name
        m, idx = inputs(folder, "all", script)
        if (
            digest(folder / "all/done.json") != h
            or "refs" in m
            and m["refs"] != digest(refs)
            or "paired" in m
            and m["paired"] != digest(paired / "paired.json")
        ):
            raise ValueError("Changed inputs")
        files.append(idx)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "grade_local_shape_prior",
                "local_shape_prior",
                "grade_forest_programs",
                "draw_forest_programs",
                "grade_neutral_joint",
                "grade_common_start",
                "draw_port_stream",
                "score_stitch_vertex",
                "score_stitch_program",
                "score_coupled_images",
                "score_rule_recovery",
                "compare_vertex_transfer",
                "trace_command_transfer",
                "free_boundary_lengths",
                "solve_local_seam_graph",
                "guard_cut_geometry",
                "run_free_boundary",
                "predict_receiver",
                "free_pair_readout",
            )
        ),
        "input": [h for _, _, h in records],
        "plan": digest(PLAN),
    }
    if grade:
        truth = cohort(paired, refs)
        stamp["refs"] = digest(refs)

    def one(i):
        keys = [f[f"case_{i:03d}.json"] for f in files]
        rec = [
            checked(root / name, idx, i)
            for (name, _, _), idx in zip(records, files, strict=True)
        ]
        d, v = rec[:2]
        if v["input"] != keys[0]:
            raise ValueError("Different drafts")
        u, rules = policies(d)
        drawing = v["drawings"]["role"]
        if not grade:
            solutions = (
                solve(drawing, rules)
                if drawing["status"] == "ok"
                else {m: {"status": "generation_rejected"} for m in POLICIES}
            )
            return {"input": keys, "solutions": solutions, "rules": rules}
        g, b, z = rec[2:]
        if (
            z["input"] != keys[:2]
            or z["rules"] != rules
            or b["input"] != [keys[0], keys[2], keys[1]]
            or any(g[k] != b[k] for k in LABELS)
        ):
            raise ValueError("Unpaired grading")
        scores, proof = evaluate(
            truth[i - 1],
            drawing,
            rules,
            z["solutions"],
            b["proofs"]["free"].get("trace"),
        )
        if drawing["status"] == "ok" and (
            json.loads(json.dumps(proof["initial"])) != b["proofs"]["role"]["trace"]
            or scores["original"]["full_rule"] != b["scores"]["role"]["full_rule"]
        ):
            raise ValueError("Different pre-solve match")
        before = {k: g["scores"][SEED][k] for k in ALL}
        if i in PILOT:
            orig = d["drawings"][u]
            paths = solve(orig, rules)
            if any(
                paths[k] != d["entries"][d["runs"][SEED][k]]["solution"]
                for k in POLICIES
            ):
                raise ValueError("Changed projection")
            if evaluate(truth[i - 1], orig, rules, paths)[0] != before:
                raise ValueError("Changed original scores")
        return {
            "input": keys,
            **{k: g[k] for k in LABELS},
            "free": before,
            "role": scores,
            "proof": proof,
        }

    batch(
        root / "shape_prior_execution_v2" if grade else out, stamp, first, one, replay
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("first", "replay", "grade"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
