"""Grade the sealed construction treatments on independent geometry and declarations."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_typed_construction import ARMS, CONE, TIMING, TYPED
from grade_cone import (
    EXTRA,
    FIELDS,
    as_trace,
    cohort,
    contour_key,
    displacement,
    expected,
    failures,
    geometry,
    initial,
    mapping_of,
    parse_output,
    program,
    reference,
    structure,
)
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

SOURCES = {
    "typed_construction": "draw_typed_construction",
    "cone_draw": "draw_cone",
    "cone_grade": "grade_cone",
    "draw": "draw_conditional_links",
    "topology": "grade_conditional_links",
    "typed_transfer": "transfer_typed_links",
}
OLD = "21b724b4d3ee10c70b6b48fd702548813bcba5dd2780dd673f08ae41f2bccdee"


def validate(p, old, t):
    arms = {k: p["entries"][p["owners"][k]] for k in ARMS}
    if any(arms[k] != old["entries"][old["owners"][k]] for k in ("equal", "separate")):
        raise ValueError("Changed comparator")
    if (
        any(arms[k]["rules"] != t["rules"]["typed"] for k in TIMING)
        or arms["mode"]["rules"] != t["rules"]["mode"]
    ):
        raise ValueError("Different final rules")
    for k in ("equal", "separate"):
        if any(arms[k + "_start"][s] != arms[k][s] for s in ("drawing", "goal")):
            raise ValueError("Changed control geometry")
    return arms


def evaluate(pred, b, old, top, ref):
    exact = top["results"]["joint"]["exact"]
    graph = structure(json.loads(ref["geometry_text"]))
    target = contour_key(*graph)
    block = b["drawings"][b["owners"]["joint"]]
    free = parse_output(compact(block["free"]["drawing"]["geometry"]), "geometry")[0]
    truth = reference(ref)
    wanted = expected(*truth)
    scores = {}
    proof = {}
    cache = {}
    for m in ARMS:
        owner = pred["owners"][m]
        if owner != m:
            scores[m] = scores[owner]
            proof[m] = proof[owner]
            continue
        item = pred["entries"][m]
        d = item["drawing"]
        if d["status"] != "ok":
            if item["solution"]["status"] != "generation_rejected":
                raise ValueError("Uncounted rejection")
            z = dict.fromkeys((*FIELDS, *EXTRA, "pre_um", "end_um"), 0)
            z["generation_rejected"] = 1
            scores[m] = z
            proof[m] = {"initial": None, "final": None}
            continue
        obj = d["geometry"]
        if int(contour_key(*structure(obj)) == target) != exact:
            raise ValueError("Changed topology")
        key = compact(d)
        if key not in cache:
            base, tr, p = initial(d, *truth, None)
            trace = as_trace(tr)
            ctx = mapping_of(p, ref, trace)
            cache[key] = (base, tr, p, trace, ctx, failures(p), {})
        base, tr, p, trace, ctx, issues, known = cache[key]
        solution = item["solution"]
        sig = compact(solution)
        if sig not in known:
            known[sig] = geometry(p, ctx, trace, base, issues, solution, exact)
        z, q, detail = known[sig]
        ops = expand(obj, item["rules"])
        score = program(q, z, ops, wanted, obj["stitches"], trace, exact)
        score["pre_um"] = round(1000 * displacement(free, p))
        score["end_um"] = round(1000 * displacement(free, q)) if q is not None else 0
        scores[m] = score
        proof[m] = {"initial": tr, "final": detail}

    for k, z in scores.items():
        if (
            z["peak_um"] > 10000
            or z["joint"] != z["verified"] * z["self_pass"] * z["full_rule"]
        ):
            raise ValueError("Invalid execution")
    for k in ("equal", "separate"):
        if scores[k] != old["scores"][k] or compact(proof[k]) != compact(
            old["proof"][k]
        ):
            raise ValueError("Changed baseline")
    return scores, proof


def run(root, paired, refs, first):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    a = src["typed_construction"][0]
    if not (
        hashes["cone_grade"] == OLD
        and hashes["cone_draw"] == CONE
        and hashes["typed_transfer"] == TYPED
        and a["plan"] == digest(Path("docs/typed-construction.md"))
        and a["paired"] == digest(paired / "paired.json")
        and src["topology"][0]["refs"] == digest(refs)
        and all(hashes[k] == v for k, v in a["sources"].items() if k != "plans")
        and a["sources"]["plans"] == digest(root / "plans/all/done.json")
    ):
        raise ValueError("Changed grade source")
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {
            **a["helpers"],
            **src["cone_grade"][0]["helpers"],
            **signature(tuple(SOURCES.values())),
        },
        "sources": hashes,
        "plan": a["plan"],
    }
    out = root / "typed_construction_grade"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    truth = cohort(paired, refs)
    files = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        p, c, old, b, top, t = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            all(
                p["input"][k] == sig[k] for k in ("draw", "typed_transfer", "cone_draw")
            )
            and all(
                old["input"][k] == sig[k] for k in ("draw", "cone_draw", "topology")
            )
            and p["input"]["plans"] == top["input"][0] == b["input"]
        ):
            raise ValueError("Wrong design")
        validate(p, c, t)
        scores, proof = evaluate(p, b, old, top, truth[i - 1])
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "input": sig,
                    "source": h,
                    "scores": scores,
                    "proof": proof,
                    "tags": old["tags"],
                    "exact": old["exact"],
                    "runs": old["runs"],
                }
            )
        )
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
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
