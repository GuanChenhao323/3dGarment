"""Score each distinct donor program after all blind projections are sealed."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from exchange_programs import ORIGINAL, RUNS
from grade_neutral_joint import geometry, program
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

VERIFY = "2dc58528c8d705a34d7d9f1cb400ecd6e2253fb92bda89ff0c83363a6afc9670"
SOURCES = {
    "program_exchange": "exchange_programs",
    "typed_verify": "verify_typed_transfer",
    "neutral_grade": "grade_neutral_joint",
    "draw": "draw_conditional_links",
    "topology": "grade_conditional_links",
}
METRICS = (
    "joint",
    "verified",
    "full_rule",
    "hits",
    "t2",
    "strict",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)


def score_all(items, sig, ref, i):
    pred, old, prior, b, top = items
    if not (
        pred["input"]["draw"]
        == old["input"]["draw"]
        == prior["input"]["draw"]
        == sig["draw"]
        and old["input"]["typed_transfer"] == pred["input"]["typed_transfer"]
        and prior["input"]["topology"] == sig["topology"]
        and old["input"]["neutral_grade"] == sig["neutral_grade"]
        and top["input"][0] == b["input"]
    ):
        raise ValueError("Different design")
    d = b["drawings"][b["owners"]["joint"]]["free"]["drawing"]
    exact = top["results"]["joint"]["exact"]
    pair = reference(ref)
    target = expected(*pair)
    base, tr, p = grade(d, *pair, None)
    if compact(tr) != compact(prior["proof"]["initial"]):
        raise ValueError("Changed starting correspondence")
    trace = as_trace(tr)
    obj = d["geometry"]
    ctx = mapping_of(p, ref, trace)
    issues = failures(p)
    scores = {}
    proof = {}
    for k, codes in pred["rules"].items():
        sol = pred["solutions"][k]
        z, q, proof[k] = geometry(p, ctx, trace, base, issues, sol, exact)
        s = program(q, z, expand(obj, codes), target, obj["stitches"], trace, exact)
        if (
            s["peak_um"] > 10000
            or s["joint"] > s["verified"]
            or s["joint"] > s["full_rule"]
        ):
            raise ValueError("Invalid motion or grade")
        if k == pred["donors"][str(i)][0] and s != old["scores"]["typed"]:
            raise ValueError("Changed original decision")
        scores[k] = {m: s[m] for m in METRICS}
    return {
        "rank": i,
        "input": sig,
        "donors": pred["donors"],
        "scores": scores,
        "proof": proof,
    }


def run(root, paired, refs, first):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    a, b, c = [v[0] for v in list(src.values())[:3]]
    if not (
        hashes["typed_verify"] == VERIFY
        and hashes["neutral_grade"] == CONTROL
        and a["runs"] == list(RUNS)
        and a["plan"] == digest(Path("docs/program-exchange.md"))
        and a["paired"] == c["paired"] == digest(paired / "paired.json")
        and c["refs"] == digest(refs)
        and a["sources"]["typed_transfer"] == b["sources"]["typed_transfer"] == ORIGINAL
        and all(
            digest(root / k / "all/done.json") == v
            for m in (a, b, c)
            for k, v in m["sources"].items()
        )
    ):
        raise ValueError("Unpaired archives")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **signature(tuple(SOURCES.values())),
        },
        "sources": hashes,
        "plan": a["plan"],
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append(score_all(items, sig, truth[i - 1], i))
        if i % 25 == 0:
            print("graded", i, flush=True)
    seal(root / "exchange_grade", meta, rows, first)
    print(
        "replayed", len(rows), "distinct programs", sum(len(r["scores"]) for r in rows)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
