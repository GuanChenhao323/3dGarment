"""Select whole operation vectors on original Free drafts, without reference access."""

import argparse
from collections import defaultdict
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_forest_programs import batch
from draw_interval_programs import SEALED
from draw_port_stream import checked
from plan_conditional_links import private
from predict_receiver import solve
from predict_stitch_program import digest
from repeat_typed_grade import ALL
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand

READERS = ("length", "always", "complement")
SPEC = Path("docs/permission-vote.md")


def choose(slots, original, alt, costs):
    groups = defaultdict(list)
    for i, ((h, _, _), x, y) in enumerate(zip(slots, original, alt, strict=True)):
        groups[h].append(i)
    out = {k: list(original) for k in READERS}
    votes = []
    for ix in groups.values():
        if any(bool(original[i]) != bool(alt[i]) for i in ix):
            continue
        if not any(original[i] and original[i][0] != alt[i][0] for i in ix):
            continue
        a, b = [sum(max(0, row[i] - 3) for i in ix) for row in costs]
        take = a - b > 3
        votes.append({"indices": ix, "before": a, "after": b, "take": take})
        for k in ("always", "length" if take else "complement"):
            for i in ix:
                out[k][i] = alt[i]
    return out, votes


def predict(d, slot_row, candidates):
    a, b = candidates["original"], candidates["joint"]
    if a != slot_row["codes"]["median"]:
        raise ValueError("Different addresses")
    if d["status"] != "ok":
        return dict.fromkeys(READERS, a), []
    obj = d["geometry"]
    q = parse_output(compact(obj), "geometry")[0]
    costs = [[residual(q, op) for op in expand(obj, z)] for z in (a, b)]
    return choose(slot_row["slots"], a, b, costs)


def project(old, blind, axis):
    cache = {(e["draft"], compact(e["rules"])): i for i, e in enumerate(old["entries"])}
    fresh = []
    evidence = {}
    runs = {}
    for s in ALL:
        base = old["entries"][old["runs"][s]["original"]]
        u = base["draft"]
        d = old["drawings"][u]
        codes = blind["runs"]["typed_" + s]
        if (
            base["rules"] != codes["original"]
            or old["entries"][old["runs"][s]["mode"]]["rules"] != codes["mode"]
        ):
            raise ValueError("Wrong addresses")
        codes, evidence[s] = predict(d, axis["runs"][s], codes)
        runs[s] = {}
        for k in READERS:
            rules = codes[k]
            key = u, compact(rules)
            if key not in cache:
                sol = (
                    solve(d, {"independent": rules})["independent"]
                    if d["status"] == "ok"
                    else {"status": "generation_rejected"}
                )
                cache[key] = len(old["entries"]) + len(fresh)
                fresh.append({"draft": u, "rules": rules, "solution": sol})
            runs[s][k] = cache[key]
    return {"evidence": evidence, "runs": runs, "fresh": fresh}


def run(root, first, replay):
    private(root)
    prior = root / "forest_patterns"
    blind = root / "interval_predictions"
    m, f = inputs(prior, "all", "draw_forest_programs")
    n, g = inputs(blind, "all", "predict_interval_neighbors")
    axis = root / "axis_numbers"
    _, h = inputs(axis, "all", "predict_bundle_axis")
    if digest(axis / "all/done.json") != n["origin"]["axis_numbers"]:
        raise ValueError("Changed slots")
    shared = ("typed_draw", "typed_repeat_draw")
    if (
        digest(blind / "all/done.json") != SEALED
        or any(m["origin"][k] != n["origin"][k] for k in shared)
        or m["paired"] != n["paired"]
    ):
        raise ValueError("Different training cohort")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": n["paired"],
        "predictions": SEALED,
        "axis": n["origin"]["axis_numbers"],
        "drafts": digest(prior / "all/done.json"),
        "helpers": signature(
            (
                "draw_forest_programs",
                "predict_bundle_axis",
                "repair_rectangular_panels",
                "draw_interval_programs",
                "predict_interval_neighbors",
                "free_pair_readout",
                "predict_receiver",
                "run_free_boundary",
                "direct_gather_mode",
                "repeat_typed_grade",
            )
        ),
    }

    def one(i):
        name = f"case_{i:03d}.json"
        a = checked(prior, f, i)
        b = checked(blind, g, i)
        if any(a["input"][k] != b["input"][k] for k in shared):
            raise ValueError("Different designs")
        if b["input"]["axis_numbers"] != h[name]:
            raise ValueError("Different plans")
        return {
            "input": [f[name], g[name], h[name]],
            **project(a, b, checked(axis, h, i)),
        }

    batch(root / "permission_drawings", meta, first, one, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
