"""Match sealed native drawings independently and verify projected and raw patterns."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_forest_programs import MARGINAL, SPEC, TYPED, batch
from draw_port_stream import checked
from grade_common_start import declarations
from grade_neutral_joint import EXTRA, FIELDS, geometry, program
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from plan_conditional_links import private
from predict_stitch_program import digest
from repeat_typed_grade import ALL
from run_free_boundary import attempt, mapping_of
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from score_stitch_vertex import grade as initial
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact, expand

METHODS = (*TYPED, *MARGINAL, "raw", "m_raw", "declared")


def verifier(p, ctx, trace, base, issues, exact, known, proof, target, obj):
    def check(sol, ops, name):
        key = compact(sol)
        if key not in known:
            z, q, info = geometry(p, ctx, trace, base, issues, sol, exact)
            known[key] = z, q, name
            proof["final"][name] = info
        else:
            z, q, owner = known[key]
            proof["final"][name] = {"owner": owner}
        if z["peak_um"] > 10000:
            raise ValueError("Projection budget")
        if ops is None:
            return {**dict.fromkeys(EXTRA, 0), **z}
        r = program(q, z, ops, target, obj["stitches"], trace, exact)
        if r["joint"] != r["verified"] * r["self_pass"] * r["full_rule"]:
            raise ValueError("Bad joint score")
        return r

    return check


def evaluate(row, ref):
    truth = reference(ref)
    target = expected(*truth)
    shape = contour_key(*structure(json.loads(ref["geometry_text"])))
    proofs = []
    results = {}
    raw = {}
    oracle = {}
    for i, d in enumerate(row["drawings"]):
        selected = {j: e for j, e in enumerate(row["entries"]) if e["draft"] == i}
        diagnostic = any(row["runs"][s]["original"] in selected for s in ALL)
        if d["status"] != "ok":
            if any(
                e["solution"]["status"] != "generation_rejected"
                for e in selected.values()
            ):
                raise ValueError("Lost generation failure")
            z = dict.fromkeys((*FIELDS, *EXTRA), 0)
            z["generation_rejected"] = 1
            results.update(dict.fromkeys(selected, z))
            raw[i] = oracle[i] = z
            proofs.append({"rejection": d["status"]})
            continue
        obj = d["geometry"]
        exact = int(contour_key(*structure(obj)) == shape)
        base, tr, p = initial(d, *truth, None)
        trace = as_trace(tr)
        ctx = mapping_of(p, ref, trace)
        issues = failures(p)
        known = {}
        proof = {"initial": tr, "final": {}}

        check = verifier(p, ctx, trace, base, issues, exact, known, proof, target, obj)

        raw[i] = check(
            {"status": "ok", "step": {"solution": {}, "factor": 0.0}}, None, "raw"
        )
        if raw[i]["peak_um"] or raw[i]["over"] != base["over"]:
            raise ValueError("Invalid raw state")
        for j, e in selected.items():
            results[j] = check(e["solution"], expand(obj, e["rules"]), str(j))
        if diagnostic:
            ops = declarations(p, trace["oracle"])
            sol = attempt(p, ops, True, True)
            proof["privileged"] = {"ops": ops, "solution": sol}
            oracle[i] = check(sol, ops, "declared")
            if oracle[i]["full_rule"] != base["complete"]:
                raise ValueError("Wrong declared requests")
        proofs.append(proof)
    scores = {}
    for s in ALL:
        owners = row["runs"][s]

        def single(arms, owners=owners):
            (u,) = {row["entries"][owners[m]]["draft"] for m in arms}
            return u

        a = single(TYPED)
        b = single(MARGINAL)
        scores[s] = {
            **{k: results[j] for k, j in owners.items()},
            "raw": raw[a],
            "m_raw": raw[b],
            "declared": oracle[a],
        }
        if set(scores[s]) != set(METHODS):
            raise ValueError("Missing method")
    return {"scores": scores, "proofs": proofs}


def run(root, paired, refs, first, replay):
    private(root)
    part = "first" if first else "all"
    folder = root / "forest_patterns"
    m, index = inputs(folder, part, "draw_forest_programs")
    prev, files = inputs(root / "forest_number_grade", "all", "grade_forest_amount")
    if not (
        digest(SPEC) == m["spec"]
        and digest(paired / "paired.json") == m["paired"] == prev["paired"]
        and digest(refs) == prev["refs"]
        and all(prev["origin"][k] == v for k, v in m["origin"].items())
    ):
        raise ValueError("Different cohort")
    truth = cohort(paired, refs)
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "draw_forest_programs",
                "grade_forest_amount",
                "grade_neutral_joint",
                "grade_common_start",
                "guard_cut_geometry",
                "score_rule_recovery",
                "score_stitch_vertex",
                "run_free_boundary",
                "grade_port_stream",
                "score_coupled_images",
                "stitch_topology",
            )
        ),
        "spec": digest(SPEC),
        "origin": digest(folder / "protocol.json"),
        "paired": m["paired"],
        "refs": prev["refs"],
        "prior": digest(root / "forest_number_grade/all/done.json"),
    }

    def read_case(i):
        row = checked(folder, index, i)
        old = checked(root / "forest_number_grade", files, i)
        name = f"case_{i:03d}.json"
        if any(old["input"][k] != v for k, v in row["input"].items()):
            raise ValueError("Wrong design")
        return {
            "input": [index[name], files[name]],
            **{k: old[k] for k in ("group", "unseen", "novel")},
            **evaluate(row, truth[i - 1]),
        }

    batch(root / "forest_verification", meta, first, read_case, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
