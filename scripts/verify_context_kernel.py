"""Replay the per-position control and verify the two new whole-bundle policies."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_neutral_joint import geometry, program
from grade_program_exchange import VERIFY
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from project_context_kernel import ARMS, PLAN, SOURCES, requests
from run_free_boundary import mapping_of
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from score_stitch_vertex import grade
from seam_fragments import signature
from verify_bundle_neighbors import CONTROL, CROSS, validate

from sewable.gen.stitch_program import compact, expand

FILES = {
    **SOURCES,
    "context_projected": "project_context_kernel",
    "context_grade": "grade_context_kernel",
    "neutral_grade": "grade_neutral_joint",
    "topology": "grade_conditional_links",
    "typed_verify": "verify_typed_transfer",
    "number_grade": "grade_amount_selector",
    "cross_generator": "cross_generator_coverage",
}
BLIND = "e16526f98ef4d033fa1647fe83f4fd9d3c19e122dfc2bd49aa56f8fa5bff2679"
NUMBERS = "dce860903f04817f765b67d56ff65791e1df6c0644defbefb206679026e7e031"


def case(items, sig, ref):
    b, t, p, draw, pred, blind, prior, top, base, number, cross = items
    rules, old = requests(b, t, p)
    if not (
        all(pred["input"][k] == sig[k] for k in SOURCES)
        and all(
            number["input"][k] == sig[k]
            for k in (
                "typed_transfer",
                "number_projection",
                "typed_verify",
                "neutral_grade",
                "draw",
                "topology",
            )
        )
        and blind["input"]["draw"]
        == prior["input"]["draw"]
        == base["input"]["draw"]
        == sig["draw"]
        and blind["input"]["neutral_grade"]
        == base["input"]["neutral_grade"]
        == sig["neutral_grade"]
        and blind["input"]["context_kernel"] == sig["context_kernel"]
        and sig["topology"]
        == prior["input"]["topology"]
        == base["input"]["topology"]
        == cross["input"]["topology"]
        and top["input"][0] == draw["input"]
        and rules == pred["rules"]
        and pred["solutions"]["typed"] == t["solutions"]["typed"]
        and pred["solutions"]["position"] == p["solutions"]["frequency"]
        and number["scores"]["median"] == base["scores"]["typed"]
        and base["exact"] == number["group"]
    ):
        raise ValueError("Changed assignments or controls")
    d = draw["drawings"][draw["owners"]["joint"]]["free"]["drawing"]
    obj = d["geometry"]
    exact = top["results"]["joint"]["exact"]
    origin = prior["proof"]["initial"]
    trace = as_trace(origin)
    cache = {
        compact([codes, old["solutions"][k]]): (base if k in t["rules"] else number)[
            "scores"
        ][k]
        for k, codes in old["rules"].items()
    }
    proof = {}
    scores = {}
    source = reference(ref)
    truth = expected(*source)
    setup = None
    for k in ARMS:
        codes = rules[k]
        sol = pred["solutions"][k]
        key = compact([codes, sol])
        if key in cache:
            z = cache[key]
            proof[k] = {"reused": True}
        else:
            if setup is None:
                start, raw, patt = grade(d, *source, None)
                if compact(raw) != compact(origin):
                    raise ValueError("Assignment drift")
                setup = patt, mapping_of(patt, ref, trace), failures(patt)
            patt, ctx, issues = setup
            z, q, proof[k] = geometry(patt, ctx, trace, start, issues, sol, exact)
            z = program(q, z, expand(obj, codes), truth, obj["stitches"], trace, exact)
            cache[key] = z
        if k == "position":
            if z != number["scores"]["frequency"]:
                raise ValueError("Changed position control")
        else:
            validate(z, blind["scores"][k])
        if (
            z["peak_um"] > 10000
            or z["joint"] != z["verified"] * z["self_pass"] * z["full_rule"]
        ):
            raise ValueError("Invalid projection")
        scores[k] = z
    if scores["typed"] != base["scores"]["typed"]:
        raise ValueError("Changed Typed")
    return {
        "scores": scores,
        "proof": proof,
        "tags": ["all"] + [k for k in ("novel", "unseen") if cross[k]],
        "group": base["exact"],
        "computed": pred["computed"],
    }


def run(root, paired, refs, first):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    projected = src["context_projected"][0]
    neutral = src["neutral_grade"][0]
    if not (
        h["context_grade"] == BLIND
        and h["number_grade"] == NUMBERS
        and h["cross_generator"] == CROSS
        and h["typed_verify"] == VERIFY
        and h["neutral_grade"] == CONTROL
        and neutral["paired"] == digest(paired / "paired.json")
        and neutral["refs"] == digest(refs)
        and projected["plan"] == digest(PLAN)
        and projected["sources"] == {k: h[k] for k in SOURCES}
        and src["context_grade"][0]["sources"]["context_kernel"] == h["context_kernel"]
        and src["number_grade"][0]["sources"]["number_projection"]
        == h["number_projection"]
    ):
        raise ValueError("Wrong sources")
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
                    *FILES.values(),
                    "verify_bundle_neighbors",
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
    seal(root / "context_execution", stamp, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
