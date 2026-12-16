"""Supply reference amounts and roles on complete archived mappings, then rematch."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_shortening_decision import generate
from grade_port_stream import RULES, evaluate
from grade_simultaneous import FIELDS, self_check
from intervene_open_gathers import POLICIES, interventions
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact

WHY = ("invalid", "incomplete", "mismatch", "cut", "tester", "unstable", "pass")
COUNTS = FIELDS + (
    "directed",
    "stable_cut",
    "pinned",
    "pinned_over",
    "self_pass",
    "shift_um",
    "all_pinned",
    "assignment_changed",
)


def cause(z):
    if not z["valid"]:
        return "invalid"
    if not z["complete"]:
        return "incomplete"
    if not z["directed"]:
        return "mismatch"
    if z["t1_fail"]:
        return "cut"
    if not z["t2"]:
        return "tester"
    return "pass" if z["verified"] else "unstable"


def intervention(ref, v, d, b):
    old = d["entries"][d["owners"]["separate"]]
    anchor = b["proof"]["late"]["initial"]
    ops = anchor["ops"]
    rules = interventions(old["drawing"]["geometry"]["stitches"], old["rules"], ops)
    free = v["drafts"]["free"]
    changes = {"median": rules["original"], **rules}
    result = generate(free, old, changes)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    truth = reference(ref)
    scores = {}
    traces = {}
    for k, e in result["entries"].items():
        drawing = e["drawing"]
        exact = int(
            drawing["status"] == "ok"
            and contour_key(*structure(drawing["geometry"])) == target
        )
        ev, trace = evaluate(
            ref,
            target,
            truth,
            {"drawing": drawing, "solutions": dict.fromkeys(RULES, e["solution"])},
            exact,
        )
        z = self_check(e, free, anchor)
        z.update(ev["program"])
        z["all_pinned"] = int(
            z["valid"] and z["pinned"] == len(ops) and not z["pinned_over"]
        )
        z["assignment_changed"] = int(
            trace["initial"] is None
            or trace["initial"]["correspondence"] != anchor["correspondence"]
        )
        z["cause"] = cause(z)
        if int(z["cause"] == "pass") != z["verified"]:
            raise ValueError("Inconsistent verification")
        scores[k] = z
        traces[k] = trace
    return dict(
        other=any(o[0] == "gather" and abs(o[3] - 1.1) > 1e-6 for o in ops),
        roles=rules["original"] == rules["role"],
        proof=traces,
        scores=scores,
        **result,
    )


def tables(rows):
    eligible = [r for r in rows if r["eligible"]]
    other = [r for r in eligible if r["other"]]
    clean = [r for r in other if r["roles"]]
    scores = []
    pairs = []
    for tag, g in (("complete", eligible), ("nonmodal", other), ("directed", clean)):
        if not g:
            continue
        methods = {k: [r["scores"][r["owners"][k]] for r in g] for k in POLICIES}
        for k, z in methods.items():
            c = {f: sum(item[f] for item in z) for f in COUNTS}
            for f in ("iou_ppm", "f1_ppm", "shift_um"):
                c[f] = round(c[f] / len(z))
            reasons = {
                "fail_" + v: sum(item["cause"] == v for item in z) for v in WHY[:-1]
            }
            scores.append(dict(support=tag, method=k, n=len(g), **c, **reasons))
        for k, j in (
            ("amount", "original"),
            ("role", "original"),
            ("both", "original"),
            ("both", "amount"),
            ("both", "role"),
        ):
            for f in ("all_pinned", "complete", "t2", "verified", "exact_verified"):
                v = [a[f] - b[f] for a, b in zip(methods[k], methods[j], strict=True)]
                pairs.append(
                    {
                        "support": tag,
                        "method": k,
                        "control": j,
                        "metric": f,
                        "n": len(g),
                        "higher": v.count(1),
                        "lower": v.count(-1),
                        "same": v.count(0),
                    }
                )
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, vec, base, root, first):
    out = root / "supply"
    sources = (vec, base, root / "draw")
    names = ("draw_panel_vectors", "grade_panel_vectors", "draw_simultaneous")
    meta, ff = zip(
        *(inputs(p, "all", s) for p, s in zip(sources, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in sources]
    if (
        meta[2]["inputs"][0] != hashes[0]
        or meta[1]["refs"] != digest(refs)
        or not root.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Unexpected sources")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": hashes,
            "plan": digest(Path("docs/supplied-requests.md")),
            "refs": digest(refs),
            "paired": digest(paired / "paired.json"),
            "helpers": {
                **meta[2]["helpers"],
                **signature(
                    (
                        *names,
                        "compare_vertex_transfer",
                        "draw_port_stream",
                        "draw_shortening_decision",
                        "grade_port_stream",
                        "grade_simultaneous",
                        "intervene_open_gathers",
                        "score_coupled_images",
                        "stitch_topology",
                        "run_free_boundary",
                        "solve_local_seam_graph",
                        "guard_cut_geometry",
                        "score_stitch_vertex",
                    )
                ),
            },
            "modules": {
                **meta[2]["modules"],
                "eval/metrics": digest(Path("sewable/eval/metrics.py")),
            },
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "supply_simultaneous")[1]
    rows = []
    saved = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        name = f"case_{i:03d}.json"
        sig = [f[name] for f in ff]
        v, b, d = [checked(p, f, i) for p, f in zip(sources, ff, strict=True)]
        if b["input"] != sig[0] or d["input"][0] != sig[0]:
            raise ValueError("Different predictions")
        ok = b["scores"]["late"]["raw_complete"]
        record = intervention(ref, v, d, b) if ok else {}
        raw = json.loads(
            compact(dict(rank=i, source=h, input=sig, eligible=ok, **record))
        )
        if old and i <= 8 and checked(out, old, i) != raw:
            raise ValueError("Pilot drift")
        record_json(out / name, raw)
        saved[name] = digest(out / name)
        rows.append(raw)
        if i % 25 == 0:
            print("supply", i, flush=True)
    if not first and sum(r["eligible"] for r in rows) != 181:
        raise ValueError("Unexpected matching cohort")
    finish(out, "first" if first else "all", saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "vec", "base", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
