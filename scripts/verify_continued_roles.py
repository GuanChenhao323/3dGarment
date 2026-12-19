"""Independently regrade changed continuation drawings before joining the control scores."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_stitch_addresses import assess
from grade_symmetric_execution import PRED, small
from paired_controls import references
from paired_program_peers import archive
from predict_stitch_program import digest
from project_continued_roles import SPEC, candidate
from project_geometry_amounts import source
from score_stitch_program import reference
from seam_fragments import signature
from trace_paired_policy_disagreement import LOOK, study

CONT = "7ee901e8fa69ce249dc07142c81a2ff929d1c09915539704ba74181cec252b5d"


def grade(text, item, old, proj, other, target):
    status = proj["status"]
    if status not in ("rejected", "same", "different") or (status == "rejected") != (
        "invalid" in item
    ):
        raise ValueError("Different rejection")
    if status != "different":
        return {"reuse": status}
    result = proj["update"] or proj["before"]
    if (
        result["operations"] == candidate(item, other)["operations"]
        or result["operations"] != proj["before"]["operations"]
    ):
        raise ValueError("Invalid correction")
    equal = item["variants"]["equal"]
    variants = {"length": result, "equal": equal, "procedure": equal}
    scores, proof = assess(
        text, "geometry", {"coverage": item["coverage"], "variants": variants}, target
    )
    if (
        scores["equal"] != old["results"]["geometry_equal"]
        or proof["initial"] != old["proof"]["geometry"]["initial"]
    ):
        raise ValueError("Wrong independent map")
    rec = proof["post"].get("length")
    if rec and "owner" in rec:
        rec = proof["post"][rec["owner"]]
    return {"score": small(scores["length"]), "proof": rec}


def run(val, refs, draw, look, root, first):
    cases, texts, df = source(val, draw, root)
    cohort, _, check, lf = study(val, refs, draw, look)
    pred = root / "continued_roles"
    other = root / "geometry_control"
    meta, pf = inputs(pred, "all", "project_continued_roles")
    _, gf = inputs(other, "all", "project_geometry_amounts")
    if not (
        cases == cohort
        and df == check
        and digest(pred / "all/done.json") == CONT
        and digest(other / "all/done.json") == PRED
        and digest(SPEC) == meta["plan"]
    ):
        raise ValueError("Changed inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": meta["plan"],
        "sources": [CONT, PRED, LOOK],
        "refs": digest(refs),
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "grade_stitch_addresses",
                    "project_continued_roles",
                    "score_rule_recovery",
                    "trace_paired_policy_disagreement",
                    "rematch_coupled_images",
                    "paired_controls",
                )
            ),
        },
    }
    targets = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        d = checked(draw, df, i)
        old = checked(look, lf, i)
        proj = checked(pred, pf, i)
        g = checked(other, gf, i)
        if not (
            d["design"] == cases[i - 1]["design_id"]
            and proj["input"][:2] == [df[name], gf[name]]
            and old["input"] == g["input"] == df[name]
        ):
            raise ValueError("Wrong design")
        target = reference(targets[cases[i - 1]["garment_id"]])
        return {
            "input": [f[name] for f in (df, lf, gf, pf)],
            "direct": small(old["results"]["geometry_procedure"]),
            **grade(texts[i - 1], d["drawings"]["geometry"], old, proj, g, target),
        }

    out = root / "continued_check"
    archive(out, stamp, first, evaluate)
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("val", "refs", "draw", "look", "root"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--first", action="store_true")
    run(**vars(parser.parse_args()))
