"""Independently grade the original and three projected operation selectors."""

import argparse
from pathlib import Path

from bundle_neighbors import ARMS
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_neutral_joint import geometry, program
from grade_program_exchange import VERIFY
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from run_free_boundary import mapping_of
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from score_stitch_vertex import grade
from seam_fragments import signature
from verify_typed_transfer import CONTROL

from sewable.gen.stitch_program import compact, expand

SOURCES = {
    "bundle_projected": "project_bundle_neighbors",
    "bundle_neighbor_grade": "grade_bundle_neighbors",
    "typed_transfer": "transfer_typed_links",
    "typed_verify": "verify_typed_transfer",
    "neutral_grade": "grade_neutral_joint",
    "draw": "draw_conditional_links",
    "topology": "grade_conditional_links",
    "cross_generator": "cross_generator_coverage",
}
BLIND = "21d014fafcaecd05064448194e8efe6db39cb299cd623700aac1271556e28d97"
CROSS = "3374218b542a5ea34b3f2969b63bcb63eb150968e59809ea8de426b30fb0e828"


def validate(z, b):
    if (
        z["peak_um"] > 10000
        or z["joint"] != z["verified"] * z["self_pass"] * z["full_rule"]
    ):
        raise ValueError("Invalid joint or budget")
    if z["valid"] and (
        z["full_rule"] != b["program"]
        or z["hits"] != b["hits"]
        or z["matched"] != b["matched"]
    ):
        raise ValueError("Different initial labels")


def case(items, sig, ref):
    pred, blind, old, base, prior, b, top, cross = items
    if not (
        pred["input"]["draw"]
        == old["input"]["draw"]
        == base["input"]["draw"]
        == prior["input"]["draw"]
        == blind["input"]["draw"]
        == sig["draw"]
        and base["input"]["neutral_grade"]
        == sig["neutral_grade"]
        == blind["input"]["neutral_grade"]
        and sig["typed_transfer"]
        == pred["input"]["typed_transfer"]
        == base["input"]["typed_transfer"]
        and sig["topology"]
        == prior["input"]["topology"]
        == base["input"]["topology"]
        == cross["input"]["topology"]
        and pred["input"]["bundle_neighbors"] == blind["input"]["bundle_neighbors"]
        and pred["rules"]["typed"] == old["rules"]["typed"]
        and pred["solutions"]["typed"] == old["solutions"]["typed"]
        and top["input"][0] == b["input"]
    ):
        raise ValueError("Wrong program or drawing")
    d = b["drawings"][b["owners"]["joint"]]["free"]["drawing"]
    obj = d["geometry"]
    exact = top["results"]["joint"]["exact"]
    origin = prior["proof"]["initial"]
    trace = as_trace(origin)
    cache = {
        compact([codes, old["solutions"][k]]): base["scores"][k]
        for k, codes in old["rules"].items()
    }
    proof = {}
    scores = {}
    source = reference(ref)
    truth = expected(*source)
    setup = None
    for k in ARMS:
        codes = pred["rules"][k]
        sol = pred["solutions"][k]
        key = compact([codes, sol])
        if key in cache:
            z = cache[key]
            proof[k] = {"reused": True}
        else:
            if setup is None:
                start, raw, p = grade(d, *source, None)
                if compact(raw) != compact(origin):
                    raise ValueError("Assignment drift")
                setup = p, mapping_of(p, ref, trace), failures(p)
            p, ctx, issues = setup
            z, q, proof[k] = geometry(p, ctx, trace, start, issues, sol, exact)
            z = program(q, z, expand(obj, codes), truth, obj["stitches"], trace, exact)
            cache[key] = z
        validate(z, blind["scores"][k])
        scores[k] = z
    if scores["typed"] != base["scores"]["typed"]:
        raise ValueError("Changed Typed control")
    tags = ["all"] + [k for k in ("novel", "unseen") if cross[k]]
    return {
        "scores": scores,
        "proof": proof,
        "tags": tags,
        "group": base["exact"],
        "computed": pred["computed"],
    }


def run(root, paired, refs, first):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    projected = src["bundle_projected"][0]
    neutral = src["neutral_grade"][0]
    if not (
        h["bundle_neighbor_grade"] == BLIND
        and h["cross_generator"] == CROSS
        and h["typed_verify"] == VERIFY
        and h["neutral_grade"] == CONTROL
        and neutral["paired"] == digest(paired / "paired.json")
        and neutral["refs"] == digest(refs)
        and projected["plan"] == digest(Path("docs/bundle-projection.md"))
        and all(
            digest(root / k / "all/done.json") == v
            for k, v in projected["sources"].items()
        )
    ):
        raise ValueError("Changed sources")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": projected["plan"],
        "helpers": {
            **projected["helpers"],
            **src["typed_verify"][0]["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "grade_program_exchange",
                    "score_rule_recovery",
                    "grade_stitch_vertex",
                    "guard_cut_geometry",
                    "run_free_boundary",
                )
            ),
        },
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append({"rank": i, "input": sig, **case(items, sig, truth[i - 1])})
        if i % 25 == 0:
            print("verified", i, flush=True)
    seal(root / "bundle_execution", stamp, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
