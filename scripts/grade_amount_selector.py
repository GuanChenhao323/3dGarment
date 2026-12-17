"""Independently regrade projections for first-fit numerical interventions."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from exchange_programs import ORIGINAL
from grade_neutral_joint import geometry, program
from grade_program_exchange import VERIFY
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from run_free_boundary import mapping_of
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import reference
from score_stitch_vertex import grade
from seam_fragments import signature
from train_amount_selector import POLICIES
from verify_typed_transfer import CONTROL

from sewable.gen.stitch_program import compact, expand

SOURCES = {
    "number_projection": "apply_amount_selector",
    "typed_transfer": "transfer_typed_links",
    "typed_verify": "verify_typed_transfer",
    "neutral_grade": "grade_neutral_joint",
    "draw": "draw_conditional_links",
    "topology": "grade_conditional_links",
    "amount_resolution": "amount_resolution",
}
RESOLUTION = "69c8712de7aa0d4f9908e48d07f73b926a03a4b482e392ecba22519ac1edb60a"
METHODS = ("median", *POLICIES)


def load(root, paired, refs):
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    m = src["number_projection"][0]
    old = src["neutral_grade"][0]
    if not (
        m["plan"] == digest(Path("docs/amount-selection.md"))
        and m["paired"] == old["paired"] == digest(paired / "paired.json")
        and old["refs"] == digest(refs)
        and m["fit"] == digest(root / "number_fit/all/done.json")
        and hashes["typed_transfer"] == ORIGINAL
        and hashes["typed_verify"] == VERIFY
        and hashes["neutral_grade"] == CONTROL
        and hashes["amount_resolution"] == RESOLUTION
        and all(
            digest(root / k / "all/done.json") == h for k, h in m["sources"].items()
        )
    ):
        raise ValueError("Different predictions or grading set")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **src["typed_verify"][0]["helpers"],
            **signature(
                (*SOURCES.values(), "score_rule_recovery", "train_amount_selector")
            ),
        },
        "plan": m["plan"],
        "sources": hashes,
    }
    return meta, src


def source_row(src, root, i):
    sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
    items = [checked(root / k, f, i) for k, (_, f) in src.items()]
    pred, old, base, prior, b, top, cap = items
    if not (
        pred["input"]["draw"]
        == old["input"]["draw"]
        == prior["input"]["draw"]
        == base["input"]["draw"]
        == sig["draw"]
        and base["input"]["neutral_grade"] == sig["neutral_grade"]
        and base["input"]["typed_transfer"]
        == pred["input"]["typed_transfer"]
        == sig["typed_transfer"]
        and base["input"]["topology"] == prior["input"]["topology"] == sig["topology"]
        and b["input"] == top["input"][0]
        and all(
            cap["input"][k] == sig[k]
            for k in ("typed_verify", "typed_transfer", "neutral_grade", "draw")
        )
    ):
        raise ValueError("Changed rank")
    return sig, items


def evaluate(items, ref):
    pred, old, base, prior, b, top, cap = items
    d = b["drawings"][b["owners"]["joint"]]["free"]["drawing"]
    exact = top["results"]["joint"]["exact"]
    median = old["rules"]["typed"]
    scores = {"median": base["scores"]["typed"]}
    cache = {compact([v, old["solutions"][k]]): k for k, v in old["rules"].items()}
    proof = {}
    pair = reference(ref)
    truth = expected(*pair)
    obj = d["geometry"]
    tr = prior["proof"]["initial"]
    trace = as_trace(tr)
    setup = None
    for k in POLICIES:
        codes = pred["rules"][k]
        sol = pred["solutions"][k]
        for j, (u, v) in enumerate(zip(median, codes, strict=True)):
            if u != v and (
                str(j) not in pred["detail"] or not u or not v or u[:2] != v[:2]
            ):
                raise ValueError("Changed discrete rule")
        key = compact([codes, sol])
        if key in cache:
            owner = cache[key]
            scores[k] = scores[owner] if owner in scores else base["scores"][owner]
            proof[k] = {"owner": owner}
        else:
            if setup is None:
                start, raw, p = grade(d, *pair, None)
                if compact(raw) != compact(tr):
                    raise ValueError("Different initial match")
                setup = p, mapping_of(p, ref, trace), failures(p)
            p, ctx, issues = setup
            z, q, proof[k] = geometry(p, ctx, trace, start, issues, sol, exact)
            scores[k] = program(
                q, z, expand(obj, codes), truth, obj["stitches"], trace, exact
            )
            cache[key] = k
    roles = {}
    for k, s in scores.items():
        codes = median if k == "median" else pred["rules"][k]
        labels = score(
            truth, obj["stitches"], expand(obj, codes), trace["correspondence"]
        )
        roles[k] = {t: labels[t]["side"] for t in ("ease", "gather")}
        if not (
            s["joint"] <= s["verified"]
            and s["joint"] <= s["full_rule"] <= cap["wins"]["typed"][3]
            and s["peak_um"] <= 10000
            and s["full_rule"] == labels["all"]["full_rule"]
            and s["hits"] == labels["all"]["three"]
            and roles[k] == roles["median"]
        ):
            raise ValueError("Changed role, support or displacement")
    return {
        "proof": proof,
        "scores": scores,
        "roles": roles["median"],
        "group": base["exact"],
        "tags": base["tags"],
        "blocked": cap["blocked"],
        "available": cap["wins"]["typed"][3],
        "complete": cap["complete"],
    }


def run(root, paired, refs, first):
    private(root)
    meta, src = load(root, paired, refs)
    out = root / "number_grade"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    truth = cohort(paired, refs)
    files = {}
    for i in PILOT if first else range(1, 501):
        sig, items = source_row(src, root, i)
        name = f"case_{i:03d}.json"
        r = json.loads(
            compact(
                {"rank": i, "source": h, "input": sig, **evaluate(items, truth[i - 1])}
            )
        )
        if pilot and i in PILOT and checked(out, pilot, i) != r:
            raise ValueError("Pilot changed")
        record_json(out / name, r)
        files[name] = digest(out / name)
        if i % 25 == 0:
            print("graded", i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
